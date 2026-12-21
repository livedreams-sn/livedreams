"""Nonverbal clips rendered in the persona's own voice by a speech engine.

:class:`SynthNonverbalSource` turns any "render this prompt in persona X's voice" callable into a
:class:`~livecam.tapes.nonverbal.NonverbalSource`: the prompt is the engine's own tag for the sound plus a
short interjection ("Mmm... ahh..."), the result is trimmed, bounded in length and cached per persona.

- :func:`elevenlabs_nonverbals` — Eleven v4 Turbo performs ``[moans softly]`` / ``[sighs]`` / ``[gasps]`` /
  ``[breathes heavily]`` itself, in the persona's own library voice.
- :func:`engine_nonverbals` — an open-weight engine server (``sim/models/tts-bench2/engine_server.py`` API,
  ``POST /synth``) that clones the persona's Qwen3-TTS reference voice; the engine and its tag syntax are
  chosen in ``docs/research/2026-12-20-open-tts-nonverbals.md``.
"""

from __future__ import annotations

import array
import base64
import hashlib
import re
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import httpx

from livecam.tapes.nonverbal import NonverbalClip, NonverbalSource, fade, read_wav_pcm
from livecam.tapes.profiles import voice_genders

if TYPE_CHECKING:
    from livecam.tapes.factory import ElevenLabsTtsBackend
    from livecam.tapes.tts_local import Qwen3TtsBackend

# Render(prompt, voice_seed, seed) -> s16le mono PCM at the requested sample rate
Render = Callable[[str, str, str, int], bytes]

ELEVENLABS_PROMPTS: dict[str, tuple[str, ...]] = {
    "moan": ("[moans softly] Mmm... ahh...", "[moans] Mmmh... oh...", "[moans softly] Ohh... mmm..."),
    "sigh": ("[sighs] Haah...", "[sighs contentedly] Mmh..."),
    "gasp": ("[gasps] Ah!", "[gasps] Oh!"),
    "breath": ("[breathes heavily] Hah... hah...", "[panting] Hah... hah... hah..."),
    "giggle": ("[giggles] Hehe...",),
}


def trim_silence(pcm: bytes, sample_rate: int, *, rel_db: float = -40.0, pad_ms: int = 30) -> bytes:
    """Cut leading / trailing audio quieter than `rel_db` below the clip's peak (10 ms frames)."""
    a = array.array("h", pcm[: len(pcm) - len(pcm) % 2])
    if not a:
        return b""
    peak = max(abs(x) for x in a) or 1
    thr = peak * 10 ** (rel_db / 20)
    hop = max(1, sample_rate // 100)
    frames = [max((abs(x) for x in a[i : i + hop]), default=0) for i in range(0, len(a), hop)]
    loud = [i for i, f in enumerate(frames) if f > thr]
    if not loud:
        return b""
    pad = pad_ms * sample_rate // 1000
    s = max(0, loud[0] * hop - pad)
    e = min(len(a), (loud[-1] + 1) * hop + pad)
    return a[s:e].tobytes()


# Quality gate: (pcm, sample_rate, kind) -> P(the clip is a `kind` sound)
QualityGate = Callable[[bytes, int, str], float]


class SynthNonverbalSource:
    """Nonverbal clips rendered on demand in the persona's voice; cached per (voice, kind, variant).

    With a quality gate, up to `candidates` renders (different seeds and prompts) are tried per clip and the
    first scoring >= `min_confidence` is kept (else the best one); the score becomes the label's confidence.
    """

    def __init__(
        self,
        render: Render,
        *,
        prompts: Mapping[str, Sequence[str]],
        source: str,
        min_ms: int = 250,
        max_ms: int = 3500,
        variants: int = 3,
        quality_gate: QualityGate | None = None,
        candidates: int = 1,
        min_confidence: float = 0.5,
    ) -> None:
        self._render = render
        self._prompts = {k: tuple(v) for k, v in prompts.items() if v}
        self.source = source
        self._min_ms = min_ms
        self._max_ms = max_ms
        self._variants = max(1, variants)
        self._gate = quality_gate
        self._candidates = max(1, candidates) if quality_gate is not None else 1
        self._min_conf = min_confidence
        self._cache: dict[tuple[str, str, int, int], tuple[bytes, float | None]] = {}

    def kinds(self) -> frozenset[str]:
        return frozenset(self._prompts)

    def _one(
        self, kind: str, prompts: Sequence[str], voice_seed: str, v: int, k: int, sample_rate: int
    ) -> bytes:
        for attempt in range(3):  # a too-short / silent render gets two more seeds
            prompt = prompts[(v + k + attempt) % len(prompts)]
            raw = self._render(prompt, voice_seed, f"{voice_seed}:nv-{kind}-{v}-{k}-{attempt}", sample_rate)
            pcm = trim_silence(raw, sample_rate)
            if len(pcm) / 2 / sample_rate * 1000 >= self._min_ms:
                return pcm[: self._max_ms * sample_rate // 1000 * 2]
        return b""

    def clip(self, *, kind: str, voice_seed: str, seed: str, sample_rate: int) -> NonverbalClip | None:
        prompts = self._prompts.get(kind)
        if not prompts:
            return None
        v = int(hashlib.sha256(f"{seed}:{kind}".encode()).hexdigest()[:8], 16) % self._variants
        key = (voice_seed, kind, v, sample_rate)
        if key not in self._cache:
            best: tuple[bytes, float | None] = (b"", None)
            for k in range(self._candidates):
                pcm = self._one(kind, prompts, voice_seed, v, k, sample_rate)
                if not pcm:
                    continue
                if self._gate is None:
                    best = (pcm, None)
                    break
                score = float(self._gate(pcm, sample_rate, kind))
                if best[1] is None or score > best[1]:
                    best = (pcm, score)
                if score >= self._min_conf:
                    break
            self._cache[key] = (fade(best[0], sample_rate, 40), best[1]) if best[0] else (b"", None)
        pcm, conf = self._cache[key]
        if not pcm:
            return None
        return NonverbalClip(
            kind=kind,
            pcm=pcm,
            sample_rate=sample_rate,
            source=self.source,
            clip_id=f"{kind}-{v}",
            confidence=conf,
        )


# VocalBurst classifier families per nonverbal kind (laion/vocalburst-classifier-single class_to_group.json)
BURST_FAMILY: dict[str, str] = {
    "moan": "groans_and_moans",
    "sigh": "sighs",
    "gasp": "gasps_and_inhales",
    "breath": "breathing",
    "giggle": "laughter",
    "laugh": "laughter",
}


def burst_classifier_gate(
    url: str, *, client: httpx.Client | None = None, timeout_s: float = 60.0
) -> QualityGate:
    """Quality gate backed by the VocalBurst classifier server (`sim/models/tts-bench2/burst_server.py`,
    `POST /classify` with a WAV body) on the GPU node: the probability of the kind's burst family."""
    from livecam.tapes.nonverbal import wav_bytes

    def gate(pcm: bytes, sample_rate: int, kind: str) -> float:
        own = client is None
        http = client or httpx.Client(timeout=timeout_s)
        try:
            r = http.post(
                f"{url.rstrip('/')}/classify", content=wav_bytes(pcm, sample_rate), timeout=timeout_s
            )
            r.raise_for_status()
            data = r.json()
            p = float(data.get("groups", {}).get(BURST_FAMILY.get(kind, ""), 0.0))
            # "Pleasure Moan" is rare in the classifier's training data: count it on top of the family
            if kind == "moan":
                p = min(1.0, p + float(data.get("p_pleasure_moan", 0.0)))
            return p
        finally:
            if own:
                http.close()

    return gate


def elevenlabs_nonverbals(tts: ElevenLabsTtsBackend) -> SynthNonverbalSource:
    """Eleven v4 Turbo renders the tag in the persona's own voice (same voice as the speech)."""

    def render(prompt: str, voice_seed: str, seed: str, sample_rate: int) -> bytes:
        return tts.synthesize_pcm(
            text=prompt, speaker="companion", sample_rate=sample_rate, seed=seed, target_duration_s=1.5
        )

    return SynthNonverbalSource(render, prompts=ELEVENLABS_PROMPTS, source=f"{tts.engine}")


class EngineClient:
    """Client of an open-weight engine server (`POST /synth` -> WAV) on a GPU node behind an SSH tunnel."""

    def __init__(self, url: str, *, timeout_s: float = 300.0, client: httpx.Client | None = None) -> None:
        self._url = url.rstrip("/")
        self._timeout = timeout_s
        self._client = client

    def synth(
        self, *, text: str, ref_wav: bytes, ref_text: str, seed: int, **extra: Any
    ) -> tuple[bytes, int]:
        body = {
            "text": text,
            "ref_wav_b64": base64.b64encode(ref_wav).decode(),
            "ref_text": ref_text,
            "seed": seed,
            **extra,
        }
        own = self._client is None
        http = self._client or httpx.Client(timeout=self._timeout)
        try:
            r = http.post(f"{self._url}/synth", json=body, timeout=self._timeout)
            if r.status_code != 200:
                raise RuntimeError(f"engine {self._url} HTTP {r.status_code}: {r.text[:200]}")
            return read_wav_pcm(r.content)
        finally:
            if own:
                http.close()


# Engine tag syntax per open-weight engine, from the tts-bench2 moan round (docs/research/
# 2026-12-20-open-tts-nonverbals.md). "text || style" passes a style caption with the text.
ENGINE_PROMPTS: dict[str, dict[str, tuple[str, ...]]] = {
    "irodori": {
        "moan": (
            "[breathy moan]あっ……んんっ……[breathy moan] || Aroused and breathless, moaning with pleasure.",
            "[breathy moan]んっ……あぁ……[breathy moan] || Aroused and breathless, moaning with pleasure.",
        ),
        "sigh": ("[breathy sigh]", "[soft breathy sigh]"),
        "gasp": ("[sharp gasp]", "[shaky gasp]"),
        "giggle": ("[soft breathy giggle] Hehe...",),
    },
    "cbx-turbo": {
        "sigh": ("[sigh] Haah...",),
        "gasp": ("[gasp] Ah!",),
        "giggle": ("[chuckle] Hehe...",),
    },
}

# Qwen3-TTS VoiceDesign: interjection || delivery instruction (no tags: Qwen3 reads tags aloud)
QWEN3_PROMPTS: dict[str, tuple[str, ...]] = {
    "moan": (
        "Mmm... ahh... mmmh... || She moans softly with pleasure, breathy and aroused, no words.",
        "Ahh... ahh... mmm... || She moans with pleasure, aroused, breathless.",
    ),
    "breath": ("Hah... hah... hah... || She is panting heavily, out of breath, aroused.",),
    "sigh": ("Haah... || She lets out a long contented sigh.",),
    "gasp": ("Ah! || She gasps sharply in surprise.",),
    "giggle": ("Hehe... || She giggles softly and playfully.",),
}


def _split(prompt: str) -> tuple[str, str]:
    text, _, style = prompt.partition(" || ")
    return text.strip(), style.strip()


class RoutedNonverbalSource:
    """Routes each nonverbal kind to the source that renders it best (e.g. moans from one engine, gasps from
    another)."""

    def __init__(self, routes: Mapping[str, NonverbalSource]) -> None:
        self._routes = dict(routes)

    def kinds(self) -> frozenset[str]:
        out: set[str] = set()
        for kind, src in self._routes.items():
            fn = getattr(src, "kinds", None)
            if not callable(fn) or kind in fn():
                out.add(kind)
        return frozenset(out)

    def clip(self, *, kind: str, voice_seed: str, seed: str, sample_rate: int) -> NonverbalClip | None:
        src = self._routes.get(kind)
        return src.clip(kind=kind, voice_seed=voice_seed, seed=seed, sample_rate=sample_rate) if src else None


def qwen3_nonverbals(
    qwen: Qwen3TtsBackend,
    *,
    prompts: Mapping[str, Sequence[str]] | None = None,
    quality_gate: QualityGate | None = None,
    candidates: int = 4,
) -> SynthNonverbalSource:
    """Nonverbals from Qwen3-TTS VoiceDesign: the persona's voice description + a delivery instruction."""

    def render(prompt: str, voice_seed: str, seed: str, sample_rate: int) -> bytes:
        text, style = _split(prompt)
        if voice_genders(voice_seed)[0] == "man":  # the delivery instruction follows the persona's gender
            style = re.sub(r"\bShe\b", "He", style)
        return qwen.voice_design(
            text=text,
            voice_seed=voice_seed,
            speaker="companion",
            style=style,
            seed=seed,
            sample_rate=sample_rate,
        )

    return SynthNonverbalSource(
        render,
        prompts=prompts or QWEN3_PROMPTS,
        source="qwen3-tts-voicedesign",
        quality_gate=quality_gate,
        candidates=candidates,
    )


def engine_nonverbals(
    url: str,
    *,
    reference: Qwen3TtsBackend,
    engine: str | None = None,
    prompts: Mapping[str, Sequence[str]] | None = None,
    client: httpx.Client | None = None,
    quality_gate: QualityGate | None = None,
    candidates: int = 4,
) -> SynthNonverbalSource:
    """Nonverbals from an open-weight engine cloning the persona's Qwen3 reference voice (best of
    `candidates` renders when a quality gate is given)."""
    from livecam.tapes.tts_local import resample_pcm

    ec = EngineClient(url, client=client)
    name = engine or next(iter(ENGINE_PROMPTS), "engine")
    table = prompts or ENGINE_PROMPTS.get(name)
    if not table:
        raise ValueError(f"no nonverbal prompts for engine {name!r}")

    def render(prompt: str, voice_seed: str, seed: str, sample_rate: int) -> bytes:
        ref = reference.reference_wav(voice_seed, "companion")
        s = int(hashlib.sha256(seed.encode()).hexdigest()[:8], 16) % (2**31 - 1)
        text, style = _split(prompt)
        extra = {"style_caption": style} if style else {}
        pcm, sr = ec.synth(text=text, ref_wav=ref, ref_text=reference.ref_text, seed=s, **extra)
        return resample_pcm(pcm, sr, sample_rate)

    return SynthNonverbalSource(
        render, prompts=table, source=f"engine:{name}", quality_gate=quality_gate, candidates=candidates
    )
