"""Deterministic public SFW demo tape generator and in-memory loader (WP4/WP11)."""

from __future__ import annotations

import hashlib
import io
import json
import math
import struct
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from livecam.common.hashing import canonical_json, sha256_bytes
from livecam.common.schemas import (
    STREAM_HEIGHT,
    STREAM_WIDTH,
    DirectiveLabel,
    NonverbalLabel,
    PersonaPack,
    TapeMeta,
)

COMPANION_SAMPLE_RATE = 24_000
USER_MIC_SAMPLE_RATE = 16_000
DEMO_PERSONA_DESCRIPTION = "fictional adult benchmark persona"


@dataclass(frozen=True)
class LoadedTape:
    """Tape loaded completely into harness memory (never written inside artifact sandbox)."""

    meta: TapeMeta
    persona: PersonaPack
    companion_pcm: bytes  # 24 kHz s16le mono
    user_mic_pcm: bytes  # 16 kHz s16le mono
    timeline_events: tuple[dict[str, Any], ...]
    companion_wav_path: Path | None = None
    tape_dir: Path | None = None

    def session_persona(self, **updates: Any) -> PersonaPack:
        """The persona as sent in `session_start`: reference frames (the portrait) inlined as data URIs."""
        persona = self.persona
        if self.tape_dir is not None and persona.reference_frames:
            from livecam.tapes.portrait import inline_reference_frames

            persona = inline_reference_frames(persona, self.tape_dir)
        return persona.model_copy(update=updates) if updates else persona


def _synthesize_wav_pcm(
    *,
    duration_s: float,
    sample_rate: int,
    seed: str,
    base_freq_hz: float,
    silence_windows_s: tuple[tuple[float, float], ...] = (),
) -> tuple[bytes, bytes]:
    """Generate deterministic speech-cadence PCM s16le + WAV container bytes."""
    n_samples = max(1, int(round(duration_s * sample_rate)))
    phase_offset = (hashlib.sha256(seed.encode("utf-8")).digest()[0] / 255.0) * math.pi
    samples: list[int] = []
    for i in range(n_samples):
        t = i / sample_rate
        in_silence = any(lo <= t < hi for lo, hi in silence_windows_s)
        if in_silence:
            samples.append(0)
            continue
        # Syllabic 4 Hz amplitude modulation over harmonic tone
        env = 0.5 * (1.0 + math.sin(2.0 * math.pi * 4.0 * t + phase_offset))
        tone = 0.65 * math.sin(2.0 * math.pi * base_freq_hz * t) + 0.35 * math.sin(
            2.0 * math.pi * (base_freq_hz * 1.5) * t
        )
        samples.append(int(14_000 * env * tone))
    pcm = struct.pack(f"<{len(samples)}h", *samples)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return pcm, buf.getvalue()


def _syllables(duration_s: float, seed: str) -> list[tuple[float, float, float, float]]:
    """(start s, end s, gain, pitch Hz) of every syllable of a deterministic speech-like utterance.

    Syllables of 110-260 ms, grouped into words (1-3 syllables, short gaps) and phrases (3-8 words, 0.2-0.45 s
    pauses), with random loudness and a pitch per phrase: the loudness envelope has no fixed rhythm, so the
    mouth-vs-speech correlation of a lip-synced stream has one clear peak at its true lag (a periodic
    envelope ties every lag one period apart and the per-window lag significance of the recording analysis
    never clears)."""
    import random

    rng = random.Random(hashlib.sha256(seed.encode("utf-8")).digest())
    out: list[tuple[float, float, float, float]] = []
    t = rng.uniform(0.05, 0.2)
    while t < duration_s:
        pitch = rng.uniform(190.0, 250.0)
        for _ in range(rng.randint(3, 8)):
            for _ in range(rng.choice((1, 1, 2, 2, 3))):
                d = rng.uniform(0.11, 0.26)
                out.append((t, t + d, rng.uniform(0.45, 1.0), pitch * rng.uniform(0.94, 1.06)))
                t += d + rng.uniform(0.0, 0.03)
            t += rng.uniform(0.04, 0.12)
        t += rng.uniform(0.2, 0.45)
    return out


def _synthesize_speech_pcm(
    *,
    duration_s: float,
    sample_rate: int,
    seed: str,
    pitch_scale: float = 1.0,
    silence_windows_s: tuple[tuple[float, float], ...] = (),
) -> tuple[bytes, bytes]:
    """Deterministic speech-like PCM s16le + WAV bytes: voiced syllables (harmonic tone under a smooth
    rise-fall envelope) with natural pauses; zero inside `silence_windows_s`."""
    n_samples = max(1, int(round(duration_s * sample_rate)))
    pcm16 = [0] * n_samples
    for start, end, gain, pitch in _syllables(duration_s, seed):
        f0 = pitch * pitch_scale
        i0, i1 = int(start * sample_rate), min(n_samples, int(end * sample_rate))
        span = max(1, i1 - i0)
        for i in range(i0, i1):
            t = i / sample_rate
            if any(lo <= t < hi for lo, hi in silence_windows_s):
                continue
            env = math.sin(math.pi * (i - i0) / span) ** 0.8
            tone = (
                0.6 * math.sin(2.0 * math.pi * f0 * t)
                + 0.3 * math.sin(2.0 * math.pi * 2.0 * f0 * t)
                + 0.1 * math.sin(2.0 * math.pi * 3.0 * f0 * t)
            )
            pcm16[i] = int(15_000 * gain * env * tone)
    pcm = struct.pack(f"<{n_samples}h", *pcm16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return pcm, buf.getvalue()


def _read_wav_pcm(path: Path, expected_rate: int) -> bytes:
    with wave.open(str(path), "rb") as wf:
        if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getframerate() != expected_rate:
            raise ValueError(
                f"{path.name}: expected mono s16le {expected_rate} Hz, got "
                f"ch={wf.getnchannels()} width={wf.getsampwidth()} rate={wf.getframerate()}"
            )
        return wf.readframes(wf.getnframes())


def build_demo_tape(
    out_dir: Path,
    *,
    tape_id: str = "public-demo-01",
    window_id: int = 0,
    kind: Literal["screen", "duel", "confirm", "marathon"] = "screen",
    seed: str = "livecam-public-demo-v1",
    duration_s: float = 3.0,
    portrait: Path | None = None,
    persona: PersonaPack | None = None,
) -> TapeMeta:
    """Create a deterministic public SFW demo tape directory on disk for arena-lite & CI.

    The companion speaks a speech-like utterance (`_synthesize_speech_pcm`) with one span where the user
    speaks and the companion is silent, and one nonverbal span (a soft laugh, excluded from lip-sync like
    the nonverbal sounds of production tapes). With `portrait` the tape carries the persona portrait as its
    hash-pinned reference frame (`persona.json`, like a production tape): the harness sends it in
    `session_start` and the validator's recording analysis uses it as the identity / face-quality anchor.
    Without one, `face_quality_vs_portrait` and identity cannot be measured (they fail closed).

    The recording analysis measures the A/V lag per speech window (at least 4 windows, each needing 2 s of
    speech), so lip-sync gates need a tape of about 10 s or more; shorter tapes are for protocol tests."""
    out_dir.mkdir(parents=True, exist_ok=True)
    duration_ms = int(round(duration_s * 1000))

    # The user speaks (companion silent) from 45 % of the tape for 0.4-1.0 s: silence-mouth-closed checks
    sil_start = round(duration_s * 0.45, 2)
    sil_end = round(min(duration_s, sil_start + min(1.0, max(0.4, duration_s * 0.15))), 2)

    _, comp_wav = _synthesize_speech_pcm(
        duration_s=duration_s,
        sample_rate=COMPANION_SAMPLE_RATE,
        seed=f"{seed}:{tape_id}:companion",
        silence_windows_s=((sil_start, sil_end),),
    )
    _, mic_wav = _synthesize_speech_pcm(
        duration_s=duration_s,
        sample_rate=USER_MIC_SAMPLE_RATE,
        seed=f"{seed}:{tape_id}:mic",
        pitch_scale=0.62,
        silence_windows_s=((0.0, sil_start), (sil_end, duration_s)),
    )

    clothing = persona.clothing if persona is not None and persona.clothing else "casual sweater"
    dir_start_ms = max(200, int(duration_ms * 0.20))
    dir_done_ms = min(duration_ms, dir_start_ms + 1500)
    directives = [
        DirectiveLabel(
            id="dir_01",
            start_ms=dir_start_ms,
            act="smile_and_wave",
            position="seated",
            framing="full_body",
            clothing=clothing,
            deadline_start_ms=min(duration_ms, dir_start_ms + 2000),
            deadline_done_ms=dir_done_ms,
        )
    ]
    laugh_start_ms = max(100, int(duration_ms * 0.75))
    nonverbals = [
        NonverbalLabel(
            kind="soft_laugh",
            start_ms=laugh_start_ms,
            end_ms=min(duration_ms, laugh_start_ms + min(800, int(duration_ms * 0.15))),
        )
    ]

    timeline: list[dict[str, Any]] = [
        {
            "type": "directive",
            "t_ms": dir_start_ms,
            "act": "smile_and_wave",
            "position": "seated",
            "framing": "full_body",
            "intensity": 0.5,
            "clothing": clothing,
        },
        {"type": "event", "t_ms": int(sil_start * 1000), "name": "user_speaking_start"},
        {"type": "event", "t_ms": int(sil_end * 1000), "name": "user_speaking_stop"},
    ]
    timeline_bytes = ("\n".join(json.dumps(e, sort_keys=True) for e in timeline) + "\n").encode("utf-8")

    (out_dir / "companion_audio.wav").write_bytes(comp_wav)
    (out_dir / "user_mic.wav").write_bytes(mic_wav)
    (out_dir / "timeline.jsonl").write_bytes(timeline_bytes)
    file_hashes = {
        "companion_audio.wav": sha256_bytes(comp_wav),
        "user_mic.wav": sha256_bytes(mic_wav),
        "timeline.jsonl": sha256_bytes(timeline_bytes),
    }
    persona_id = persona.persona_id if persona is not None else "public-demo-persona-01"
    if portrait is not None:
        data = portrait.read_bytes()
        name = f"portrait{portrait.suffix.lower() or '.jpg'}"
        for old in out_dir.glob("portrait.*"):
            old.unlink()
        (out_dir / name).write_bytes(data)
        pack = persona or PersonaPack(persona_id=persona_id, body_description=DEMO_PERSONA_DESCRIPTION)
        pack = pack.model_copy(update={"persona_id": persona_id, "reference_frames": [name]})
        persona_bytes = canonical_json(pack.model_dump(mode="json"))
        (out_dir / "persona.json").write_bytes(persona_bytes)
        file_hashes[name] = sha256_bytes(data)
        file_hashes["persona.json"] = sha256_bytes(persona_bytes)

    meta = TapeMeta(
        tape_id=tape_id,
        window_id=window_id,
        kind=kind,
        seed=seed,
        persona_id=persona_id,
        user_persona={"language": "en", "temperament": "friendly"},
        voice_source="synthetic",
        duration_ms=duration_ms,
        directive_labels=directives,
        nonverbal_labels=nonverbals,
        file_hashes=file_hashes,
    )
    (out_dir / "tape.json").write_bytes(canonical_json(meta.model_dump(mode="json")))
    return meta


def load_tape_bundle(
    tape_dir: Path, *, width: int = STREAM_WIDTH, height: int = STREAM_HEIGHT, target_fps: int = 24
) -> LoadedTape:
    """Load and hash-verify a tape directory completely into harness memory."""
    meta = TapeMeta.model_validate(json.loads((tape_dir / "tape.json").read_text(encoding="utf-8")))
    for fname, expected in meta.file_hashes.items():
        actual = sha256_bytes((tape_dir / fname).read_bytes())
        if actual != expected:
            raise ValueError(f"Tape file hash mismatch for {fname}: got {actual}, expected {expected}")

    comp_wav = tape_dir / "companion_audio.wav"
    mic_wav = tape_dir / "user_mic.wav"
    comp_pcm = _read_wav_pcm(comp_wav, COMPANION_SAMPLE_RATE)
    mic_pcm = _read_wav_pcm(mic_wav, USER_MIC_SAMPLE_RATE)
    tl_lines = (tape_dir / "timeline.jsonl").read_text(encoding="utf-8").splitlines()
    events = tuple(json.loads(line) for line in tl_lines if line.strip())

    persona_path = tape_dir / "persona.json"
    if persona_path.is_file():
        persona = PersonaPack.model_validate(json.loads(persona_path.read_text(encoding="utf-8")))
        for ref in persona.reference_frames:
            if not ref.startswith(("data:", "http://", "https://")) and ref not in meta.file_hashes:
                raise ValueError(f"persona reference frame {ref!r} is not hash-pinned in tape.json")
        persona = persona.model_copy(
            update={"width": width, "height": height, "target_fps": target_fps}
        )
    else:
        persona = PersonaPack(
            persona_id=meta.persona_id,
            body_description=DEMO_PERSONA_DESCRIPTION,
            clothing="casual sweater",
            hair="dark",
            width=width,
            height=height,
            target_fps=target_fps,
            pixfmt="RGB24",
        )
    return LoadedTape(
        meta=meta,
        persona=persona,
        companion_pcm=comp_pcm,
        user_mic_pcm=mic_pcm,
        timeline_events=events,
        companion_wav_path=comp_wav,
        tape_dir=tape_dir,
    )
