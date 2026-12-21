"""Self-hosted TTS backends for the tape factory (no third-party API; the GPU node is reached over an SSH
tunnel).

:class:`Qwen3TtsBackend` — Qwen3-TTS-12Hz-1.7B served by vLLM-Omni (``vllm serve ... --omni``), ported from
``sim/local_tts.py`` (benchmarked in ``sim/docs/local-tts-report.md``): VoiceDesign makes the persona's
voice once from a text description, the Base model clones that reference for every line (most stable
timbre), every request is seeded (byte-reproducible tapes).

Voice per persona: every line of a tape is synthesised with ``seed = "<voice_seed>:<turn>"``; the voice
depends only on ``voice_seed`` (the tape seed) and the speaker, never on the turn.

Production audio tags are never sent as text (Qwen3 reads them aloud); the factory cuts lines at their tags
and splices nonverbal clips (:mod:`livecam.tapes.nonverbal`).
"""

from __future__ import annotations

import base64
import hashlib
import io
import math
import re
import wave
from typing import Any, Literal

import httpx

from livecam.common.schemas import VoiceSource
from livecam.tapes.profiles import load_voices, voice_genders

_TAG_RE = re.compile(r"\[([^\[\]]{1,40})\]")


def _strip_tags(text: str) -> str:
    return re.sub(r"\s+", " ", _TAG_RE.sub(" ", text)).strip()


def _h(*parts: str) -> int:
    return int(hashlib.sha256(":".join(parts).encode()).hexdigest()[:12], 16)


def voice_seed_of(seed: str) -> str:
    """`<voice_seed>:<turn>` -> `<voice_seed>`."""
    return seed.rsplit(":", 1)[0] if ":" in seed else seed


def persona_voice_description(voice_seed: str, speaker: Literal["companion", "user"]) -> str:
    """Text description of the persona's voice (fictional adults), fixed for a voice seed. The voice seed's
    gender tag (:func:`livecam.tapes.profiles.voice_genders`) picks a woman's or a man's voice."""
    local = load_voices()["local"]
    h = _h(voice_seed, speaker)
    companion, caller = voice_genders(voice_seed)
    if speaker == "companion":
        age = 25 + h % 12
        if companion == "man":
            accents = local.get("companion_man_accents", local["companion_accents"])
            timbres = local.get("companion_man_timbres", local["user_timbres"])
            noun = "man's"
        else:
            accents, timbres, noun = local["companion_accents"], local["companion_timbres"], "woman's"
        return (
            f"An adult {noun} voice, age {age}, {accents[(h >> 4) % len(accents)]} accent, "
            f"{timbres[(h >> 8) % len(timbres)]}, intimate and close to the microphone."
        )
    age = 28 + h % 15
    if caller == "woman":
        timbres = local.get("user_woman_timbres", local["companion_timbres"])
        return f"An adult woman's voice, age {age}, American accent, {timbres[(h >> 8) % len(timbres)]}."
    timbres = local["user_timbres"]
    return f"An adult man's voice, age {age}, American accent, {timbres[(h >> 8) % len(timbres)]}."


def resample_pcm(pcm: bytes, src: int, dst: int) -> bytes:
    """s16le mono resample by a rational factor (windowed-sinc polyphase, numpy)."""
    if src == dst:
        return pcm
    import numpy as np

    g = math.gcd(src, dst)
    up, down = dst // g, src // g
    x = np.frombuffer(pcm[: len(pcm) - len(pcm) % 2], dtype="<i2").astype(np.float64) / 32768.0
    taps = 24 * max(up, down) + 1
    cutoff = 0.5 / max(up, down)
    n = np.arange(taps) - (taps - 1) / 2
    h = 2 * cutoff * np.sinc(2 * cutoff * n) * np.kaiser(taps, 8.6) * up
    z = np.zeros(len(x) * up)
    z[::up] = x
    y = np.convolve(z, h)[(taps - 1) // 2 :][: len(z)][::down]
    out: bytes = (np.clip(y, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    return out


def _pcm_from_response(resp: httpx.Response) -> bytes:
    data = resp.content
    if data[:4] == b"RIFF":
        with wave.open(io.BytesIO(data)) as w:
            data = w.readframes(w.getnframes())
    return data[: len(data) - (len(data) % 2)]


def _seed_int(seed: str) -> int:
    return _h(seed, "tts") % (2**31 - 1)


class _HttpSpeech:
    def __init__(self, url: str, timeout_s: float, client: httpx.Client | None) -> None:
        self._url = url.rstrip("/")
        self._timeout = timeout_s
        self._client = client

    def _post(self, body: dict[str, Any]) -> bytes:
        own = self._client is None
        http = self._client or httpx.Client(timeout=self._timeout)
        try:
            last = ""
            for _ in range(3):
                resp = http.post(f"{self._url}/v1/audio/speech", json=body, timeout=self._timeout)
                if resp.status_code == 200:
                    pcm = _pcm_from_response(resp)
                    if len(pcm) >= 2 * 2400:  # >= 0.1 s of audio
                        return pcm
                    last = f"empty audio ({len(pcm)} bytes)"
                else:
                    last = f"HTTP {resp.status_code}: {resp.text[:200]}"
                body = {**body, "seed": (int(body.get("seed") or 0) + 1) % (2**31 - 1)}
            raise RuntimeError(f"local TTS failed at {self._url}: {last}")
        finally:
            if own:
                http.close()


class Qwen3TtsBackend(_HttpSpeech):
    """Qwen3-TTS-12Hz-1.7B on a GPU node (vLLM-Omni).

    mode="clone" (default for tapes): the persona voice is designed once (VoiceDesign, fixed reference
    sentence) and every line is synthesised by the Base model as a clone of that reference — stable timbre
    within a tape. mode="design": every line is VoiceDesign with the persona's description (timbre drifts
    between lines).
    """

    styles: frozenset[str] = frozenset()  # no reliable whisper: the factory whisperises by DSP

    def __init__(
        self,
        url: str = "http://127.0.0.1:8091",
        *,
        clone_url: str | None = None,
        mode: Literal["design", "clone"] = "clone",
        timeout_s: float = 180.0,
        client: httpx.Client | None = None,
    ) -> None:
        super().__init__(url, timeout_s, client)
        if mode == "clone" and not clone_url:
            raise ValueError("mode='clone' needs clone_url (a Qwen3-TTS-12Hz-1.7B-Base server)")
        self._mode = mode
        self._clone = _HttpSpeech(clone_url, timeout_s, client) if clone_url else None
        self._refs: dict[str, str] = {}
        self.ref_text: str = load_voices()["local"]["reference_text"]

    @property
    def voice_source(self) -> VoiceSource:
        return "qwen3-tts"

    @property
    def engine(self) -> str:
        return f"qwen3-tts-12hz-1.7b-{self._mode}"

    def describe_voice(self, *, voice_seed: str, speaker: Literal["companion", "user"]) -> dict[str, Any]:
        return {
            "engine": self.engine,
            "description": persona_voice_description(voice_seed, speaker),
            "reference_seed": _seed_int(f"{voice_seed}:{speaker}:ref"),
        }

    def _design(self, text: str, voice: str, seed: str, sample_rate: int) -> bytes:
        pcm = self._post(
            {
                "input": text,
                "task_type": "VoiceDesign",
                "language": "English",
                "instructions": voice,
                "response_format": "wav",
                "sample_rate": 24_000,
                "seed": _seed_int(seed),
            }
        )
        return resample_pcm(pcm, 24_000, sample_rate)

    def voice_design(
        self,
        *,
        text: str,
        voice_seed: str,
        speaker: Literal["companion", "user"],
        style: str,
        seed: str,
        sample_rate: int,
    ) -> bytes:
        """VoiceDesign render in the persona's described voice plus a delivery instruction (e.g. a moan)."""
        voice = persona_voice_description(voice_seed, speaker)
        return self._design(text, f"{voice} {style}".strip(), seed, sample_rate)

    def reference_wav(self, voice_seed: str, speaker: Literal["companion", "user"]) -> bytes:
        """The persona's designed reference clip (24 kHz WAV); also used to clone nonverbal sounds."""
        key = f"{voice_seed}:{speaker}"
        if key not in self._refs:
            pcm = self._design(
                self.ref_text, persona_voice_description(voice_seed, speaker), key + ":ref", 24_000
            )
            buf = io.BytesIO()
            with wave.open(buf, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(24_000)
                w.writeframes(pcm)
            self._refs[key] = base64.b64encode(buf.getvalue()).decode()
        return base64.b64decode(self._refs[key])

    def synthesize_pcm(
        self,
        *,
        text: str,
        speaker: Literal["companion", "user"],
        sample_rate: int,
        seed: str,
        target_duration_s: float,
    ) -> bytes:
        del target_duration_s
        vseed = voice_seed_of(seed)
        spoken = _strip_tags(text) or text
        if self._mode == "clone" and self._clone is not None:
            ref = base64.b64encode(self.reference_wav(vseed, speaker)).decode()
            pcm = self._clone._post(
                {
                    "input": spoken,
                    "task_type": "Base",
                    "language": "English",
                    "ref_audio": "data:audio/wav;base64," + ref,
                    "ref_text": self.ref_text,
                    "response_format": "wav",
                    "sample_rate": 24_000,
                    "seed": _seed_int(seed),
                }
            )
            return resample_pcm(pcm, 24_000, sample_rate)
        return self._design(spoken, persona_voice_description(vseed, speaker), seed, sample_rate)
