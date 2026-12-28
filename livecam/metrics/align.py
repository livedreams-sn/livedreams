"""Forced letter alignment for bilabial lip-closure verification (`p/b/m` vs vowels).

Reads pre-computed `letters.json` next to a tape (`tape_dir / "letters.json"`) or aligns `companion_audio.wav`
against `companion_alignment` word events in `timeline.jsonl` using `torchaudio.pipelines.MMS_FA` (optional
dependency, run once per tape during tape generation or analysis).
"""

from __future__ import annotations

import json
import os
import re
import threading
import wave
from collections.abc import Sequence
from pathlib import Path
from typing import Any

LETTERS_FILENAME = "letters.json"
LetterSpan = tuple[str, float, float, float]  # (char, start_s, end_s, confidence)

_MMS_LOCK = threading.Lock()
_MMS_CACHE: tuple[Any, Any] | None = None


def _get_mms_bundle_and_model() -> tuple[Any, Any]:
    """Load `torchaudio.pipelines.MMS_FA` once per process (thread-safe; ~1.2 GB weights)."""
    global _MMS_CACHE
    if _MMS_CACHE is not None:
        return _MMS_CACHE
    with _MMS_LOCK:
        if _MMS_CACHE is None:
            import torchaudio

            from livecam.metrics.assets import resolve_cv_assets

            bundle = torchaudio.pipelines.MMS_FA
            # the pinned file of scripts/fetch-cv-assets.sh; downloaded there when it is not (dev machines)
            pinned = resolve_cv_assets().path("mms_fa")
            model = bundle.get_model(
                with_star=False, dl_kwargs={"model_dir": str(pinned.parent), "file_name": pinned.name}
            )
            _MMS_CACHE = (bundle, model)
        return _MMS_CACHE


def parse_letters(raw: Sequence[Sequence[Any]]) -> list[LetterSpan]:
    """Normalise JSON letter entries `[char, start_s, end_s, confidence]` into typed tuples."""
    out: list[LetterSpan] = []
    for item in raw:
        if len(item) < 4:
            continue
        ch = str(item[0]).strip().lower()
        if not ch:
            continue
        a, b, conf = float(item[1]), float(item[2]), float(item[3])
        if b >= a:
            out.append((ch, a, b, conf))
    return out


def filter_letters(
    letters: Sequence[Sequence[Any]],
    exclude_intervals: Sequence[tuple[float, float]] = (),
) -> list[LetterSpan]:
    """Drop letters whose time span overlaps any excluded (nonverbal) interval `[a, b)`."""
    parsed = parse_letters(letters)
    if not exclude_intervals:
        return parsed
    valid_ex = [(float(a), float(b)) for a, b in exclude_intervals if b > a]
    if not valid_ex:
        return parsed
    return [
        span
        for span in parsed
        if not any(span[1] < eb and span[2] > ea for ea, eb in valid_ex)
    ]


def load_tape_letters(tape_dir: Path | None, *, tape_key: str | None = None) -> list[LetterSpan]:
    """Load `letters.json` from `tape_dir` if present (list or dict keyed by tape directory name)."""
    if tape_dir is None:
        return []
    path = tape_dir / LETTERS_FILENAME
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return parse_letters(data)
    if isinstance(data, dict):
        key = tape_key or tape_dir.name
        if key in data and isinstance(data[key], list):
            return parse_letters(data[key])
        if len(data) == 1:
            only = next(iter(data.values()))
            if isinstance(only, list):
                return parse_letters(only)
    return []


def save_tape_letters(tape_dir: Path, letters: Sequence[Sequence[Any]]) -> Path:
    """Persist aligned letter spans to `tape_dir / letters.json`."""
    out = tape_dir / LETTERS_FILENAME
    payload = [
        [str(c), round(float(a), 3), round(float(b), 3), round(float(conf), 3)]
        for c, a, b, conf in letters
    ]
    tmp = out.with_name(f".{out.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    tmp.replace(out)
    return out


def align_tape_letters(
    tape_dir: Path,
    *,
    bundle: Any = None,
    model: Any = None,
) -> list[LetterSpan]:
    """Run `torchaudio.pipelines.MMS_FA` forced alignment over `companion_audio.wav` + `timeline.jsonl`."""
    wav_path = tape_dir / "companion_audio.wav"
    timeline_path = tape_dir / "timeline.jsonl"
    if not wav_path.is_file() or not timeline_path.is_file():
        return []

    # Parse alignment events first so tapes without `companion_alignment` never pay the model load cost.
    segments: list[tuple[list[str], float, float]] = []
    for line in timeline_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        ev = json.loads(line)
        if ev.get("type") != "companion_alignment":
            continue
        raw_words = ev.get("words") or []
        words = [
            w
            for q in raw_words
            if (w := re.sub(r"[^a-z']", "", str(q.get("word", "")).lower())).strip("'")
        ]
        if not words:
            continue
        t0 = max(0.0, float(raw_words[0]["start_ms"]) / 1000.0 - 0.05)
        t1 = float(raw_words[-1]["end_ms"]) / 1000.0 + 0.15
        segments.append((words, t0, t1))
    if not segments:
        return []

    import numpy as np
    import torch
    import torchaudio

    if bundle is None or model is None:
        cached_bundle, cached_model = _get_mms_bundle_and_model()
        if bundle is None:
            bundle = cached_bundle
        if model is None:
            model = cached_model

    with wave.open(str(wav_path)) as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
        if ch > 1:
            pcm = pcm.reshape(-1, ch).mean(axis=1)
    audio = torch.from_numpy(pcm)[None]
    aligner = bundle.get_aligner()
    tokenizer = bundle.get_tokenizer()

    out: list[LetterSpan] = []
    for words, t0, t1 in segments:
        s0, s1 = int(t0 * sr), min(audio.shape[1], int(t1 * sr))
        if s1 <= s0 + 160:
            continue
        seg = torchaudio.functional.resample(audio[:, s0:s1], sr, bundle.sample_rate)
        tokens = tokenizer(words)
        with torch.inference_mode():
            emission, _ = model(seg)
            try:
                spans = aligner(emission[0], tokens)
            except RuntimeError:
                # Short / clipped utterances can have more target chars than CTC frames; skip that line
                # rather than crashing the recording analysis.
                continue
        ratio = seg.shape[1] / max(1, emission.shape[1]) / bundle.sample_rate
        for word, sp in zip(words, spans, strict=True):
            for ch_tok, tok_span in zip(word, sp, strict=True):
                out.append(
                    (
                        ch_tok,
                        round(t0 + tok_span.start * ratio, 3),
                        round(t0 + tok_span.end * ratio, 3),
                        round(float(tok_span.score), 3),
                    )
                )
    return out


def ensure_tape_letters(tape_dir: Path | None) -> list[LetterSpan]:
    """Return cached `letters.json`, or try `MMS_FA` alignment if `torchaudio` is installed."""
    if tape_dir is None:
        return []
    cached = load_tape_letters(tape_dir)
    if cached:
        return cached
    try:
        aligned = align_tape_letters(tape_dir)
    except ImportError:
        return []
    if aligned:
        save_tape_letters(tape_dir, aligned)
    return aligned
