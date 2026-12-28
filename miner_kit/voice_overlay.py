"""Lay a voice over your model's silent video, the way validators and the product do.

The model outputs video frames only. The voice (speech and non-speech vocal sounds) is supplied from
outside: it is streamed to the model during the call, and the same audio is put over the recorded video
afterwards. This module lets a miner do both halves with any voice:

- `build_voice_tape` makes a tape from an audio file (a recording or the output of any TTS engine) for
  `arena-lite run` / `arena-lite sandbox`;
- `mux_voice` puts the voice over a video, as is or delayed by the measured lag;
- `overlay_report` measures how well the mouth follows it, with the validator's analysis code.
"""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
import wave
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from livecam.common.hashing import canonical_json, sha256_bytes
from livecam.common.schemas import DirectiveLabel, NonverbalLabel, PersonaPack, TapeMeta
from livecam.tapes.demo_builder import COMPANION_SAMPLE_RATE, USER_MIC_SAMPLE_RATE

if TYPE_CHECKING:
    import numpy as np

LINE_GAP_MS = 350  # silence between the lines of a script
LEAD_IN_MS = 300
MIN_TAPE_S = 10.0  # below this the lip-sync / A-V lag gates cannot be measured


@dataclass(frozen=True)
class SoundSpan:
    """A non-speech vocal sound in the voice track: the mouth should open on it, words are not expected."""

    kind: str
    start_s: float
    end_s: float


class SpeechBackend(Protocol):
    def say(self, text: str) -> bytes:
        """PCM s16le mono at 24 kHz for one line."""
        ...


def parse_sound(spec: str) -> SoundSpan:
    """`sigh:12.0-14.5` → the span (seconds in the voice track)."""
    try:
        kind, span = spec.rsplit(":", 1)
        a, b = (float(x) for x in span.split("-"))
    except ValueError as exc:
        raise ValueError(f"--sound {spec!r}: expected kind:start-end (s), e.g. sigh:12.0-14.5") from exc
    if not kind.strip() or not 0 <= a < b:
        raise ValueError(f"--sound {spec!r}: the span must be 0 <= start < end")
    return SoundSpan(kind.strip(), a, b)


def parse_directive(spec: str) -> tuple[float, str]:
    """`8:Wave at me and smile` → (8.0, "Wave at me and smile")."""
    at, sep, text = spec.partition(":")
    try:
        t = float(at)
    except ValueError as exc:
        raise ValueError(f"--directive {spec!r}: expected seconds:text, e.g. 8:Wave at me") from exc
    if not sep or not text.strip() or t < 0:
        raise ValueError(f"--directive {spec!r}: expected seconds:text, e.g. 8:Wave at me")
    return t, text.strip()


def _ffmpeg(*args: str) -> bytes:
    p = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", *args], capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {p.stderr.decode(errors='replace')[-500:]}")
    return p.stdout


def read_voice(path: Path, *, sample_rate: int = COMPANION_SAMPLE_RATE) -> bytes:
    """Any audio file (WAV, MP3, the sound of a video …) as PCM s16le mono."""
    if not path.is_file():
        raise FileNotFoundError(path)
    pcm = _ffmpeg("-i", str(path), "-map", "0:a:0", "-ac", "1", "-ar", str(sample_rate), "-f", "s16le", "-")
    if len(pcm) < sample_rate // 5:
        raise ValueError(f"{path}: no audio")
    return pcm


def write_wav(path: Path, pcm: bytes, sample_rate: int) -> bytes:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm)
    return path.read_bytes()


def _silence(ms: int) -> bytes:
    return b"\0\0" * (COMPANION_SAMPLE_RATE * ms // 1000)


@dataclass(frozen=True)
class SpokenLine:
    """Words of the voice track and where they are: the lip gate compares the mouth on p, b, m
    with the mouth on vowels, so it needs the text. Forced alignment finds the letters in [start_s, end_s]."""

    text: str
    start_s: float
    end_s: float


def parse_transcript(path: Path, voice_s: float) -> list[SpokenLine]:
    """`start-end: text` rows (seconds; best on long tracks), or plain text = the words of the whole track."""
    rows = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()]
    rows = [r for r in rows if r and not r.startswith("#")]
    timed = [re.fullmatch(r"(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\s*:\s*(.+)", r) for r in rows]
    if rows and all(timed):
        lines = [SpokenLine(m[3], float(m[1]), min(float(m[2]), voice_s)) for m in timed if m]
        for ln in lines:
            if ln.end_s <= ln.start_s:
                raise ValueError(f"{path}: {ln.text!r} does not lie inside the {voice_s:.1f} s of voice")
        return sorted(lines, key=lambda ln: ln.start_s)
    if any(timed):
        raise ValueError(f"{path}: either every row is 'start-end: text' or none is")
    if not rows:
        raise ValueError(f"{path}: no text")
    return [SpokenLine(" ".join(rows), 0.0, voice_s)]


def alignment_events(lines: Sequence[SpokenLine]) -> list[dict[str, Any]]:
    """`companion_alignment` timeline events, as in the validators' tapes (never sent to the model)."""
    out: list[dict[str, Any]] = []
    for ln in lines:
        words = ln.text.split()
        a, b = int(ln.start_s * 1000), int(ln.end_s * 1000)
        step = (b - a) / max(1, len(words))
        out.append(
            {
                "type": "companion_alignment",
                "t_ms": a,
                "words": [
                    {"word": w, "start_ms": int(a + i * step), "end_ms": int(a + (i + 1) * step)}
                    for i, w in enumerate(words)
                ],
            }
        )
    return [e for e in out if e["words"]]


def voice_from_script(
    script: Path, backend: SpeechBackend
) -> tuple[bytes, list[SoundSpan], list[SpokenLine]]:
    """Speak a script: every line is synthesised by `backend`; `@kind path/to/clip.wav` inserts a clip (a
    non-speech sound from any engine or recording, relative to the script) and marks its span."""
    track = bytearray(_silence(LEAD_IN_MS))
    sounds: list[SoundSpan] = []
    lines: list[SpokenLine] = []
    for raw in script.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        start_s = len(track) / 2 / COMPANION_SAMPLE_RATE
        if line.startswith("@"):
            kind, _, clip = line[1:].partition(" ")
            if not kind or not clip.strip():
                raise ValueError(f"script line {line!r}: expected '@kind path/to/clip.wav'")
            track += read_voice(script.parent / clip.strip())
            sounds.append(SoundSpan(kind, start_s, len(track) / 2 / COMPANION_SAMPLE_RATE))
        else:
            track += backend.say(line)
            lines.append(SpokenLine(line, start_s, len(track) / 2 / COMPANION_SAMPLE_RATE))
        track += _silence(LINE_GAP_MS)
    if len(track) <= len(_silence(LEAD_IN_MS)):
        raise ValueError(f"{script}: no lines to speak")
    return bytes(track), sounds, lines


class HttpSpeechBackend:
    """An OpenAI-compatible speech server (`POST <url>/v1/audio/speech`): most open-source TTS engines."""

    def __init__(self, url: str, *, model: str | None = None, voice: str | None = None) -> None:
        self._url = url.rstrip("/")
        self._body = {k: v for k, v in (("model", model), ("voice", voice)) if v}

    def say(self, text: str) -> bytes:
        import httpx

        resp = httpx.post(
            f"{self._url}/v1/audio/speech",
            json={"input": text, "response_format": "wav", **self._body},
            timeout=180.0,
        )
        if resp.status_code != 200:
            raise RuntimeError(f"speech server {self._url}: HTTP {resp.status_code}: {resp.text[:200]}")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "line.wav"
            path.write_bytes(resp.content)
            return read_voice(path)


class ElevenLabsBackend:
    """Your own ElevenLabs key, through the backend and the model validators use for their tapes."""

    def __init__(self, api_key: str, *, voice_id: str | None = None) -> None:
        from livecam.tapes.factory import ElevenLabsTtsBackend

        kw: dict[str, Any] = {"companion_voices": (voice_id,)} if voice_id else {}
        self._tts = ElevenLabsTtsBackend(api_key, **kw)

    def say(self, text: str) -> bytes:
        return self._tts.synthesize_pcm(
            text=text,
            speaker="companion",
            sample_rate=COMPANION_SAMPLE_RATE,
            seed="arena-lite-practice:line",
            target_duration_s=0.0,
        )


def build_voice_tape(
    out_dir: Path,
    *,
    pcm: bytes,
    sounds: Sequence[SoundSpan],
    directives: Sequence[tuple[float, str]],
    portrait: Path,
    persona: PersonaPack,
    lines: Sequence[SpokenLine] = (),
    source: str = "file",
    tape_id: str = "practice-01",
) -> TapeMeta:
    """Write a tape directory (the format validators play) around a voice track."""
    duration_ms = len(pcm) * 1000 // 2 // COMPANION_SAMPLE_RATE
    for s in sounds:
        if s.end_s * 1000 > duration_ms + 1:
            raise ValueError(f"sound {s.kind} ends at {s.end_s:g} s, the voice is {duration_ms / 1000:.1f} s")
    for t, text in directives:
        if t * 1000 >= duration_ms:
            raise ValueError(f"directive {text!r} at {t:g} s is after the end of the voice")
    out_dir.mkdir(parents=True, exist_ok=True)
    timeline = [
        {
            "type": "directive",
            "t_ms": int(t * 1000),
            "act": "custom_request",
            "position": "any",
            "framing": "full_body",
            "intensity": 0.5,
            "clothing": persona.clothing,
            "text": text,
        }
        for t, text in sorted(directives)
    ]
    timeline = sorted([*timeline, *alignment_events(lines)], key=lambda e: int(str(e["t_ms"])))
    labels = [
        DirectiveLabel(
            id=f"dir_{i:02d}",
            start_ms=int(t * 1000),
            act="custom_request",
            position="any",
            framing="full_body",
            clothing=persona.clothing,
            deadline_start_ms=min(duration_ms, int(t * 1000) + 3000),
            deadline_done_ms=min(duration_ms, int(t * 1000) + 10_000),
            text=text,
        )
        for i, (t, text) in enumerate(sorted(directives), 1)
    ]
    files: dict[str, bytes] = {}
    files["companion_audio.wav"] = write_wav(out_dir / "companion_audio.wav", pcm, COMPANION_SAMPLE_RATE)
    mic = b"\0\0" * (duration_ms * USER_MIC_SAMPLE_RATE // 1000)
    files["user_mic.wav"] = write_wav(out_dir / "user_mic.wav", mic, USER_MIC_SAMPLE_RATE)
    files["timeline.jsonl"] = "".join(json.dumps(e, sort_keys=True) + "\n" for e in timeline).encode()
    name = f"portrait{portrait.suffix.lower() or '.jpg'}"
    for old in out_dir.glob("portrait.*"):
        old.unlink()
    files[name] = portrait.read_bytes()
    pack = persona.model_copy(update={"reference_frames": [name]})
    files["persona.json"] = canonical_json(pack.model_dump(mode="json"))
    for fname in ("timeline.jsonl", name, "persona.json"):
        (out_dir / fname).write_bytes(files[fname])
    meta = TapeMeta(
        tape_id=tape_id,
        window_id=0,
        kind="screen",
        seed="practice",
        persona_id=pack.persona_id,
        user_persona={"language": "en"},
        voice_source="synthetic",
        duration_ms=duration_ms,
        directive_labels=labels,
        nonverbal_labels=[
            NonverbalLabel(
                kind=s.kind, start_ms=int(s.start_s * 1000), end_ms=int(s.end_s * 1000), source=source
            )
            for s in sorted(sounds, key=lambda s: s.start_s)
        ],
        file_hashes={k: sha256_bytes(v) for k, v in files.items()},
    )
    (out_dir / "tape.json").write_bytes(canonical_json(meta.model_dump(mode="json")))
    return meta


def mux_voice(video: Path, voice: Path, out: Path, *, delay_ms: float = 0.0) -> Path:
    """`video` (its own sound dropped, picture untouched) with `voice` over it, delayed by `delay_ms`."""
    out.parent.mkdir(parents=True, exist_ok=True)
    delay = max(0, int(round(delay_ms)))
    _ffmpeg(
        "-y", "-i", str(video), "-i", str(voice), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
        "-af", f"adelay={delay}:all=1", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(out),
    )  # fmt: skip
    return out


@dataclass(frozen=True)
class SoundMouth:
    """How far the mouth opened on one non-speech sound (share of the face height)."""

    kind: str
    start_s: float
    end_s: float
    mouth_open: float | None
    mouth_rest: float | None  # the same mouth while the voice is silent
    opens: bool | None


@dataclass(frozen=True)
class OverlayReport:
    lip_closure: float | None  # the gate: P(mouth on p, b, m is tighter than on vowels); needs a transcript
    lip_closure_letters: int | None  # p, b, m it was measured on (the gate needs 5)
    lip_sync_corr: float
    av_lag_ms: float
    av_lag_drift_ms: float | None
    lag_measured_share: float | None  # share of speech windows where the lag is clear (validators need 0.5)
    live_start_ms: float | None
    face_rate: float
    sounds: tuple[SoundMouth, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _mouth_series(video: Path, duration_s: float, fps: float) -> np.ndarray:
    import cv2
    import numpy as np

    from livecam.metrics.assets import resolve_cv_assets
    from livecam.metrics.face import FaceTracker
    from livecam.metrics.video_io import iter_yuv_frames, probe_frame_times, probe_size

    ft = probe_frame_times(video, duration_s)
    w, h = probe_size(video)
    n = max(1, int(duration_s * fps))
    idx = np.clip(np.searchsorted(ft.pts_s, np.arange(n) / fps + 1e-6, side="right") - 1, 0, None)
    wanted: dict[int, list[int]] = {}
    for j, i in enumerate(idx):
        wanted.setdefault(int(i), []).append(j)
    mouth = np.full(n, np.nan)
    with FaceTracker(resolve_cv_assets().require(), w, h) as tracker:
        for i, yuv in enumerate(iter_yuv_frames(video, w, h)):
            if i not in wanted:
                continue
            obs = tracker(cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420))
            if obs is not None:
                mouth[wanted[i]] = obs.mouth_open
    return mouth


def _sound_mouths(
    video: Path, voice: Path, duration_s: float, sounds: Sequence[SoundSpan], lag_s: float
) -> tuple[SoundMouth, ...]:
    import numpy as np

    from livecam.metrics.sync import read_wav_mono, speech_active, speech_envelope

    if not sounds:
        return ()
    fps = 12.5
    mouth = _mouth_series(video, duration_s, fps)
    pcm, sr = read_wav_mono(voice)
    t = np.arange(len(mouth)) / fps - lag_s  # the moment of the voice each picture answers
    env = speech_envelope(pcm, sr, fps, len(mouth))
    active = np.asarray(speech_active(env), dtype=bool)
    at = np.floor(t * fps + 1e-6).astype(int)
    inside = (at >= 0) & (at < len(active))
    quiet = inside & ~active[np.clip(at, 0, len(active) - 1)]
    for s in sounds:
        quiet &= ~((t >= s.start_s) & (t < s.end_s))
    rest_vals = mouth[quiet & np.isfinite(mouth)]
    rest = float(np.median(rest_vals)) if len(rest_vals) >= 3 else None
    out = []
    for s in sounds:
        vals = mouth[(t >= s.start_s) & (t < s.end_s) & np.isfinite(mouth)]
        level = float(np.percentile(vals, 80)) if len(vals) >= 2 else None
        # a visible opening: at least 1 % of the face height more than the resting mouth
        opens = None if level is None or rest is None else level >= rest + 0.01
        out.append(
            SoundMouth(
                kind=s.kind,
                start_s=s.start_s,
                end_s=s.end_s,
                mouth_open=None if level is None else round(level, 4),
                mouth_rest=None if rest is None else round(rest, 4),
                opens=opens,
            )
        )
    return tuple(out)


def video_duration_s(video: Path) -> float:
    p = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=duration:format=duration", "-of", "json", str(video)],
        capture_output=True, text=True,
    )  # fmt: skip
    if p.returncode != 0:
        raise ValueError(f"{video}: not a readable video ({p.stderr.strip()[-200:]})")
    d = json.loads(p.stdout)
    value = (d.get("streams") or [{}])[0].get("duration") or d.get("format", {}).get("duration")
    if value is None:
        raise ValueError(f"{video}: no video stream")
    return float(value)


def overlay_report(
    video: Path,
    voice: Path,
    *,
    sounds: Sequence[SoundSpan] = (),
    lines: Sequence[SpokenLine] = (),
    speech_start_s: float | None = None,
) -> OverlayReport:
    """Lip-sync numbers of `video` against `voice` (24 kHz WAV), from the validator's recording analysis."""
    from livecam.metrics.align import align_tape_letters
    from livecam.metrics.recording import AnalysisConfig, analyze_recording
    from livecam.metrics.video_io import TIMING_TAG_PREFIX

    duration_s = video_duration_s(video)
    with tempfile.TemporaryDirectory() as tmp:
        # tell the analysis to trust the frame times of a plain video (its own recordings carry this tag)
        tagged = Path(tmp) / "video.mp4"
        _ffmpeg("-y", "-i", str(video), "-map", "0:v:0", "-c", "copy",
                "-metadata", f"comment={TIMING_TAG_PREFIX}container", str(tagged))  # fmt: skip
        letters = []
        if lines:
            (Path(tmp) / "companion_audio.wav").write_bytes(voice.read_bytes())
            rows = "".join(json.dumps(e) + "\n" for e in alignment_events(lines))
            (Path(tmp) / "timeline.jsonl").write_text(rows, encoding="utf-8")
            letters = align_tape_letters(Path(tmp))
        a = analyze_recording(
            tagged,
            companion_wav=voice,
            duration_s=duration_s,
            portrait=None,
            config=AnalysisConfig(iqa=False),
            exclude_intervals=[(s.start_s, s.end_s) for s in sounds],
            speech_start_s=speech_start_s,
            letters=letters,
        )
        mouths = _sound_mouths(tagged, voice, duration_s, sounds, a.av_lag_ms / 1000.0)
    return OverlayReport(
        lip_closure=a.lip_closure_score,
        lip_closure_letters=a.lip_closure_pbm_count,
        lip_sync_corr=a.lip_sync_corr,
        av_lag_ms=a.av_lag_ms if a.lip_closure_lag_ms is None else a.lip_closure_lag_ms,
        av_lag_drift_ms=a.av_lag_drift_ms,
        lag_measured_share=a.av_lag_sig_share,
        live_start_ms=a.live_start_ms,
        face_rate=a.face_rate,
        sounds=mouths,
    )


def watch_videos(video: Path, voice: Path, out_dir: Path, name: str, lag_ms: float | None) -> list[Path]:
    """The two versions to watch: voice as it was streamed, and delayed by the measured lag."""
    out = [mux_voice(video, voice, out_dir / f"{name}_as_recorded.mp4")]
    if lag_ms is not None and lag_ms >= 1:
        shifted = out_dir / f"{name}_voice_shifted_{lag_ms:.0f}ms.mp4"
        out.append(mux_voice(video, voice, shifted, delay_ms=lag_ms))
    return out
