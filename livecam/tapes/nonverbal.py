"""Nonverbal sounds in companion speech: tag parsing, clip sources and exact splicing.

Dialogue lines carry LiveDreams production audio tags (``[moans softly]``, ``[sighs]``, ``[gasps]``,
``[breathes heavily]``, ``[whispers]``). TTS engines either read such tags aloud or ignore them, so the
factory never sends them to a speech model as text. Instead each companion line is cut at its tags:

- a *sound* tag (moan, sigh, gasp, breath, ...) becomes a clip from a :class:`NonverbalSource` spliced at that
  position, with short gaps around it;
- a *style* tag (whisper) colours the words that follow it: backends that declare the style in ``styles``
  get the tag with the words, otherwise the synthesised words are whisperised by DSP (LPC envelope over
  noise).

Every splice yields an exact :class:`~livecam.common.schemas.NonverbalLabel` (start/end in the companion
track). Audio is s16le mono PCM throughout; library clips must already be at the companion rate (24 kHz).
"""

from __future__ import annotations

import array
import hashlib
import io
import json
import math
import random
import re
import wave
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

from livecam.tapes.profiles import NonverbalSpec

TAG_RE = re.compile(r"\[([^\[\]]{1,40})\]")

# Loudness of a spliced sound relative to the RMS of the line's speech.
_KIND_GAIN: dict[str, float] = {
    "moan": 0.9,
    "sigh": 0.6,
    "gasp": 0.8,
    "breath": 0.55,
    "giggle": 0.8,
    "laugh": 0.8,
}
_DEFAULT_SPEECH_RMS = 2500.0
GAP_MS = 120


def word_count(text: str) -> int:
    """Spoken words of a text (tags removed)."""
    return len(re.findall(r"[A-Za-z0-9']+", strip_tags(text)))


def strip_tags(text: str) -> str:
    """Remove bracket audio tags; keep the spoken words."""
    return re.sub(r"\s+", " ", TAG_RE.sub(" ", text)).strip()


@dataclass(frozen=True)
class LineSegment:
    kind: Literal["speech", "sound"]
    text: str = ""  # speech: the words (tags removed)
    style: str | None = None  # speech: e.g. "whisper"
    nonverbal: str | None = None  # sound: e.g. "moan"
    tag: str = ""  # the production tag behind a sound / style


def parse_tagged_line(text: str, spec: NonverbalSpec) -> list[LineSegment]:
    """Split a tagged line into speech and sound segments. Unknown tags are dropped (never spoken).

    A style tag applies to every word after it up to the end of the line.
    """
    segs: list[LineSegment] = []
    style: str | None = None
    style_tag = ""
    buf: list[str] = []

    def flush() -> None:
        w = re.sub(r"\s+", " ", " ".join(buf)).strip()
        buf.clear()
        if w and re.search(r"[A-Za-z0-9]", w):
            segs.append(LineSegment(kind="speech", text=w, style=style, tag=style_tag if style else ""))

    pos = 0
    for m in TAG_RE.finditer(text):
        buf.append(text[pos : m.start()])
        pos = m.end()
        tag = m.group(1).strip().lower()
        kind = spec.kind_of(tag)
        if kind is None:
            continue  # unknown tag: dropped, the words around it stay one segment
        flush()
        if kind in spec.style_kinds:
            style, style_tag = kind, tag
        else:
            segs.append(LineSegment(kind="sound", nonverbal=kind, tag=tag))
    buf.append(text[pos:])
    flush()
    return segs


def count_tags(text: str, spec: NonverbalSpec) -> int:
    return sum(1 for m in TAG_RE.finditer(text) if spec.kind_of(m.group(1)) is not None)


# ----------------------------------------------------------------------------------------------------------
# Clip sources
# ----------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class NonverbalClip:
    kind: str
    pcm: bytes  # s16le mono
    sample_rate: int
    source: str  # e.g. "library:irodori-v5", "synthetic"
    clip_id: str = ""
    confidence: float | None = None  # quality gate: P(the clip is a `kind` sound), None if unchecked


class NonverbalSource(Protocol):
    """Returns a nonverbal sound of `kind` for the persona voice `voice_seed` (None if it has none)."""

    def clip(self, *, kind: str, voice_seed: str, seed: str, sample_rate: int) -> NonverbalClip | None: ...


def _h(*parts: str) -> int:
    return int(hashlib.sha256(":".join(parts).encode()).hexdigest()[:12], 16)


def read_wav_pcm(data: bytes) -> tuple[bytes, int]:
    with wave.open(io.BytesIO(data)) as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ValueError("expected mono s16le WAV")
        return w.readframes(w.getnframes()), w.getframerate()


def wav_bytes(pcm: bytes, sample_rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm)
    return buf.getvalue()


@dataclass
class NonverbalLibrary:
    """A directory of pre-rendered nonverbal clips: ``<root>/manifest.json`` + WAV files (mono s16le).

    manifest: {"version": 1, "engine": "...", "sample_rate": 24000,
               "clips": [{"file": "moan/m_000.wav", "kind": "moan", "voice": "<voice key or ''>", "sha256":
    "..."}]} A clip whose ``voice`` equals the persona's voice key is preferred; ``voice: ""`` clips fit any
    persona. ``voice_key`` maps the tape's voice seed to that key (default: no per-voice clips).
    """

    root: Path
    voice_key: Callable[[str], str] | None = None
    _manifest: dict[str, Any] = field(default_factory=dict, init=False, repr=False)
    _cache: dict[str, bytes] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        self._manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))

    @property
    def engine(self) -> str:
        return str(self._manifest.get("engine", "library"))

    def kinds(self) -> frozenset[str]:
        return frozenset(str(c["kind"]) for c in self._manifest.get("clips", []))

    def clip(self, *, kind: str, voice_seed: str, seed: str, sample_rate: int) -> NonverbalClip | None:
        clips = [c for c in self._manifest.get("clips", []) if c["kind"] == kind]
        if not clips:
            return None
        key = self.voice_key(voice_seed) if self.voice_key else ""
        own = [c for c in clips if key and c.get("voice") == key]
        pool = own or [c for c in clips if not c.get("voice")] or clips
        pool = sorted(pool, key=lambda c: str(c["file"]))
        c = pool[_h(seed, kind) % len(pool)]
        f = str(c["file"])
        if f not in self._cache:
            data = (self.root / f).read_bytes()
            want = c.get("sha256")
            if want and hashlib.sha256(data).hexdigest() != want:
                raise ValueError(f"nonverbal library clip {f}: sha256 mismatch")
            self._cache[f] = data
        pcm, sr = read_wav_pcm(self._cache[f])
        if sr != sample_rate:
            from livecam.tapes.tts_local import resample_pcm

            pcm = resample_pcm(pcm, sr, sample_rate)
        return NonverbalClip(
            kind=kind, pcm=pcm, sample_rate=sample_rate, source=f"library:{self.engine}", clip_id=f
        )


class SyntheticNonverbalSource:
    """Deterministic stand-ins (tests, dry runs): a voiced glide for moans, shaped noise otherwise."""

    KINDS = frozenset({"moan", "sigh", "gasp", "breath", "giggle", "laugh"})

    def clip(self, *, kind: str, voice_seed: str, seed: str, sample_rate: int) -> NonverbalClip | None:
        if kind not in self.KINDS:
            return None
        rng = random.Random(_h(seed, kind, voice_seed))
        sr = sample_rate
        out = array.array("h")
        if kind == "moan":
            dur, f0a, f0b = rng.uniform(1.1, 1.7), rng.uniform(200, 240), rng.uniform(160, 190)
            n = int(dur * sr)
            ph = 0.0
            for i in range(n):
                t = i / n
                f0 = f0a + (f0b - f0a) * t
                ph += 2 * math.pi * f0 / sr
                env = math.sin(math.pi * t) ** 0.7
                v = (
                    0.6 * math.sin(ph)
                    + 0.25 * math.sin(2 * ph)
                    + 0.1 * math.sin(3 * ph)
                    + 0.05 * rng.uniform(-1, 1)
                )
                out.append(int(9000 * env * v))
        elif kind in {"giggle", "laugh"}:
            bursts = rng.randint(3, 5)
            for _ in range(bursts):
                n = int(rng.uniform(0.08, 0.12) * sr)
                f0 = rng.uniform(280, 340)
                for i in range(n):
                    env = math.sin(math.pi * i / n)
                    out.append(int(8000 * env * math.sin(2 * math.pi * f0 * i / sr)))
                out.extend([0] * int(0.06 * sr))
        else:
            dur = {"sigh": rng.uniform(0.8, 1.2), "gasp": rng.uniform(0.25, 0.4), "breath": 1.5}[kind]
            n = int(dur * sr)
            prev = 0.0
            for i in range(n):
                t = i / n
                if kind == "breath":
                    env = max(0.0, math.sin(3 * math.pi * t)) ** 1.5
                elif kind == "gasp":
                    env = min(1.0, 6 * t) * (1 - t) ** 2
                else:
                    env = min(1.0, 4 * t) * (1 - t)
                prev = 0.7 * prev + 0.3 * rng.uniform(-1, 1)  # low-passed noise
                out.append(int(12000 * env * prev))
        return NonverbalClip(kind=kind, pcm=out.tobytes(), sample_rate=sr, source="synthetic", clip_id=kind)


# ----------------------------------------------------------------------------------------------------------
# PCM helpers
# ----------------------------------------------------------------------------------------------------------


def pcm_rms(pcm: bytes) -> float:
    a = array.array("h", pcm[: len(pcm) - len(pcm) % 2])
    if not a:
        return 0.0
    loud = [x for x in a if abs(x) > 200] or list(a)
    return math.sqrt(sum(x * x for x in loud) / len(loud))


def scale_pcm(pcm: bytes, gain: float) -> bytes:
    a = array.array("h", pcm[: len(pcm) - len(pcm) % 2])
    return array.array("h", (max(-32768, min(32767, int(x * gain))) for x in a)).tobytes()


def fade(pcm: bytes, sample_rate: int, ms: int = 15) -> bytes:
    a = array.array("h", pcm[: len(pcm) - len(pcm) % 2])
    n = min(len(a) // 2, int(sample_rate * ms / 1000))
    for i in range(n):
        g = i / max(1, n)
        a[i] = int(a[i] * g)
        a[-1 - i] = int(a[-1 - i] * g)
    return a.tobytes()


def whisperize(pcm: bytes, sample_rate: int, seed: str) -> bytes | None:
    """Turn voiced speech into whispered speech: per 20 ms frame keep the LPC spectral envelope, replace the
    excitation with white noise of the residual's energy. Returns None without numpy."""
    try:
        import numpy as np
    except ImportError:  # pragma: no cover - numpy ships with the metrics extra
        return None
    x = np.frombuffer(pcm[: len(pcm) - len(pcm) % 2], dtype="<i2").astype(np.float64) / 32768.0
    if x.size < 512:
        return pcm
    order, hop = 18, int(sample_rate * 0.01)
    win = 2 * hop
    window = np.hanning(win)
    rng = np.random.default_rng(_h(seed, "whisper") % (2**32))
    y = np.zeros(x.size + win)
    for start in range(0, x.size - win, hop):
        frame = x[start : start + win] * window
        r = np.fft.irfft(np.abs(np.fft.rfft(frame, n=2 * win)) ** 2)[: order + 1]
        if r[0] < 1e-9:
            continue
        a = _levinson(r, order)
        resid_energy = max(float(np.dot(a, r[: order + 1])), 1e-12)
        noise = rng.standard_normal(win) * math.sqrt(resid_energy / win)
        # noise through the all-pole envelope 1/A(z), done in the frequency domain (frames are windowed
        # anyway)
        out = np.fft.irfft(np.fft.rfft(noise) / np.fft.rfft(a, n=win), n=win)
        y[start : start + win] += out * window
    y = y[: x.size]
    peak_in, peak_out = float(np.abs(x).max()), float(np.abs(y).max()) or 1.0
    y *= 0.8 * peak_in / peak_out
    return (np.clip(y, -1, 1) * 32767).astype("<i2").tobytes()


def _levinson(r: Any, order: int) -> Any:
    import numpy as np

    a = np.zeros(order + 1)
    a[0] = 1.0
    e = float(r[0])
    for i in range(1, order + 1):
        acc = float(r[i]) + float(np.dot(a[1:i], r[i - 1 : 0 : -1]))
        k = -acc / e
        a[1 : i + 1] = a[1 : i + 1] + k * a[i - 1 :: -1][:i]
        e *= 1 - k * k
        if e <= 1e-12:
            break
    return a


# ----------------------------------------------------------------------------------------------------------
# Rendering one companion line
# ----------------------------------------------------------------------------------------------------------


class _Speaker(Protocol):
    def synthesize_pcm(
        self,
        *,
        text: str,
        speaker: Literal["companion", "user"],
        sample_rate: int,
        seed: str,
        target_duration_s: float,
    ) -> bytes: ...


@dataclass(frozen=True)
class SplicedLabel:
    kind: str
    start_ms: int  # relative to the line start
    end_ms: int
    tag: str
    source: str
    confidence: float | None = None


@dataclass(frozen=True)
class RenderedLine:
    pcm: bytes
    spoken_text: str
    speech_spans: tuple[tuple[str, int, int], ...]  # (words, start_ms, end_ms) relative to the line start
    labels: tuple[SplicedLabel, ...]


def render_companion_line(
    text: str,
    *,
    spec: NonverbalSpec,
    tts: _Speaker,
    nonverbals: NonverbalSource | None,
    sample_rate: int,
    voice_seed: str,
    turn: str,
    target_duration_s: float,
    gap_ms: int = GAP_MS,
    ref_rms: float | None = None,
) -> RenderedLine:
    """Synthesise a tagged companion line: speech per segment + spliced nonverbal clips, exact labels.

    Sounds are levelled against the line's own speech, or against `ref_rms` (e.g. the tape's mean speech
    level) when given — a line that is a single sound tag has no speech of its own."""
    segs = parse_tagged_line(text, spec)
    styles: frozenset[str] = frozenset(getattr(tts, "styles", frozenset()))
    n_speech = max(1, sum(1 for s in segs if s.kind == "speech"))
    words_total = sum(word_count(s.text) for s in segs if s.kind == "speech")
    rendered: list[tuple[LineSegment, bytes, str]] = []
    conf: dict[int, float | None] = {}
    for i, seg in enumerate(segs):
        if seg.kind == "speech":
            styled = seg.style is not None and seg.style in styles
            words = f"[{seg.tag}] {seg.text}" if styled else seg.text
            share = word_count(seg.text) / words_total if words_total else 1.0 / n_speech
            pcm = tts.synthesize_pcm(
                text=words,
                speaker="companion",
                sample_rate=sample_rate,
                seed=f"{voice_seed}:{turn}s{i}",
                target_duration_s=target_duration_s * share,  # engines with natural timing ignore it
            )
            src = ""
            if seg.style == "whisper" and not styled:
                w = whisperize(pcm, sample_rate, f"{voice_seed}:{turn}s{i}")
                if w is not None:
                    pcm, src = w, "dsp:whisper"
            elif styled:
                src = f"style:{seg.style}"
            rendered.append((seg, pcm, src))
        else:
            clip = (
                nonverbals.clip(
                    kind=seg.nonverbal or "",
                    voice_seed=voice_seed,
                    seed=f"{voice_seed}:{turn}n{i}",
                    sample_rate=sample_rate,
                )
                if nonverbals is not None
                else None
            )
            if clip is not None and clip.pcm:
                pcm = clip.pcm
                if spec.max_clip_s is not None:  # short nonverbal-only gaps keep lip-sync measurable
                    limit = int(spec.max_clip_s * sample_rate) * 2
                    if len(pcm) > limit:
                        pcm = fade(pcm[:limit], sample_rate, ms=60)
                conf[len(rendered)] = clip.confidence
                rendered.append((seg, pcm, clip.source))

    speech_rms = [pcm_rms(p) for s, p, _ in rendered if s.kind == "speech"]
    if ref_rms is None:
        ref_rms = sum(speech_rms) / len(speech_rms) if speech_rms else _DEFAULT_SPEECH_RMS
    gap = b"\x00\x00" * int(sample_rate * gap_ms / 1000)
    out = bytearray()
    spans: list[tuple[str, int, int]] = []
    labels: list[SplicedLabel] = []

    def now_ms() -> int:
        return int(round(len(out) / 2 / sample_rate * 1000))

    for idx, (seg, pcm, src) in enumerate(rendered):
        if seg.kind == "sound":
            rms = pcm_rms(pcm) or 1.0
            pcm = fade(scale_pcm(pcm, ref_rms * _KIND_GAIN.get(seg.nonverbal or "", 0.7) / rms), sample_rate)
            if out:
                out += gap
            start = now_ms()
            out += pcm
            labels.append(SplicedLabel(seg.nonverbal or "", start, now_ms(), seg.tag, src, conf.get(idx)))
            if idx + 1 < len(rendered):
                out += gap
        else:
            start = now_ms()
            out += pcm
            spans.append((seg.text, start, now_ms()))
            if seg.style and src:
                labels.append(SplicedLabel(seg.style, start, now_ms(), seg.tag, src))
    spoken = " ".join(s.text for s in segs if s.kind == "speech")
    return RenderedLine(pcm=bytes(out), spoken_text=spoken, speech_spans=tuple(spans), labels=tuple(labels))


def ensure_min_tags(
    lines: Sequence[str],
    spec: NonverbalSpec,
    rng: random.Random,
    *,
    available: frozenset[str] | None = None,
) -> list[str]:
    """Insert fill tags at the start of companion lines until the tape has `spec.min_per_tape` usable tags.

    `available` limits sound kinds to those the clip source can render (style kinds are always usable).
    """

    def usable(tag: str) -> bool:
        kind = spec.kind_of(tag)
        return kind is not None and (kind in spec.style_kinds or available is None or kind in available)

    out = [_drop_unusable(line, usable) for line in lines]
    if spec.max_per_tape is not None:
        out = _keep_first_tags(out, spec.max_per_tape)
    have = sum(1 for line in out for m in TAG_RE.finditer(line) if usable(m.group(1)))
    fill = [t for t in spec.fill_tags if usable(t)]
    present = {spec.kind_of(m.group(1)) for line in out for m in TAG_RE.finditer(line)}
    rng.shuffle(fill)
    rank = {t: i for i, t in enumerate(fill)}
    fill.sort(key=lambda t: (spec.kind_of(t) in present, rank[t]))  # kinds the tape lacks first
    order = list(range(len(out)))
    rng.shuffle(order)
    i = 0
    target = spec.min_per_tape
    if spec.max_per_tape is not None:
        target = min(target, spec.max_per_tape)
    while have < target and fill and out:
        tag = fill[i % len(fill)]
        li = order[i % len(order)]
        out[li] = f"[{tag}] {out[li]}"
        have += 1
        i += 1
    return out


def _keep_first_tags(lines: Sequence[str], limit: int) -> list[str]:
    """Drop every tag after the first `limit` ones (in line order)."""
    kept = 0
    out: list[str] = []
    for line in lines:

        def _sub(m: re.Match[str]) -> str:
            nonlocal kept
            kept += 1
            return m.group(0) if kept <= limit else " "

        out.append(re.sub(r"\s+", " ", TAG_RE.sub(_sub, line)).strip())
    return out


def _drop_unusable(line: str, usable: Callable[[str], bool]) -> str:
    return re.sub(r"\s+", " ", TAG_RE.sub(lambda m: m.group(0) if usable(m.group(1)) else " ", line)).strip()
