"""WP4 private window tape factory: profile-driven personas and directives, persona portraits, fixed persona
voices, nonverbal splicing, R2 upload.

Prevents overfitting to a static tape generator:
- Deterministic seed derivation from window_seed + window_id + tape index.
- Procedural fictional adult personas with zero ID reuse across windows.
- Enforces >= 30% novel directive combinations compared to historical tape sets; no act twice in one tape.
- Rotates dialogue system-prompt templates per window.

Vocabulary is data (:mod:`livecam.tapes.profiles`, default ``intimate-explicit@4``: a catalog of solo acts
for adult women and men and a constrained random grammar (:mod:`livecam.tapes.grammar`) — 3-6 directives in
a sampled order and timing, a clothing state machine, position continuity, SFW-only tapes, ordinary actions
mixed in, persona gender 80/20; ``intimate-explicit@3`` is the fixed four-step ladder). Every directive has a
required outcome and a natural-language request (`text`). Each tape gets one full-body persona portrait
(:mod:`livecam.tapes.portrait`, sent to the model at session start), one voice per persona and speaker for the
whole tape (by the persona's and the caller's gender), and nonverbal sounds spliced with exact labels
(:mod:`livecam.tapes.nonverbal`).

Models, not providers (:mod:`livecam.tapes.models`): every backend talks to a configured model endpoint
(model id + base URL + API style + key env). Pluggable backends: DialogueBackend (Deterministic /
ChatDialogueBackend, any OpenAI-compatible chat server), TtsBackend (Synthetic / ElevenLabs-API Eleven v4
Turbo — the validator standard / :mod:`livecam.tapes.tts_local` offline fallback), PortraitBackend
(Synthetic / image model endpoint), NonverbalSource (Synthetic / library / the speech model).
``for_scoring=True`` refuses all but the standard models (:data:`livecam.tapes.models.SCORING_STANDARD`).
"""

from __future__ import annotations

import hashlib
import io
import json
import random
import re
import time
import wave
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, Protocol

import httpx

from livecam.common.hashing import canonical_json, sha256_bytes
from livecam.common.schemas import (
    STREAM_HEIGHT,
    STREAM_WIDTH,
    DirectiveLabel,
    NonverbalLabel,
    PersonaPack,
    TapeMeta,
    VoiceSource,
)
from livecam.obs.logger import ObsLogger
from livecam.storage.store import ObjectStore
from livecam.tapes.demo_builder import (
    COMPANION_SAMPLE_RATE,
    USER_MIC_SAMPLE_RATE,
    _synthesize_wav_pcm,
)
from livecam.tapes.grammar import TapePlan, directive_texts, fill, sample_plan
from livecam.tapes.models import (
    SCORING_STANDARD,
    ModelEndpoint,
    NonStandardModelError,
    default_models,
    load_model_config,
)
from livecam.tapes.nonverbal import (
    NonverbalSource,
    RenderedLine,
    SyntheticNonverbalSource,
    ensure_min_tags,
    fade,
    pcm_rms,
    render_companion_line,
    strip_tags,
    word_count,
)
from livecam.tapes.nonverbal_engines import trim_silence
from livecam.tapes.portrait import PortraitBackend, SyntheticPortraitBackend
from livecam.tapes.profiles import (
    DEFAULT_PROFILE,
    DEFAULT_VOICES,
    PROFILE_SCHEDULE,
    PRONOUNS,
    VOICE_POOLS,
    ActSpec,
    ClothingItem,
    DialogueSpec,
    GrammarSpec,
    LadderSpec,
    TapeProfile,
    load_profile,
    load_voices,
    policy_violation,
    profile_for_window,
    voice_genders,
    voice_seed_for,
)

DEFAULT_DIALOGUE_MODEL = default_models().dialogue.model
DEFAULT_ELEVENLABS_MODEL = default_models().tts.model

_VOICES = load_voices()
# Turn numbers of the spoken requests (seed of the caller's voice), apart from those of the reactions.
ASK_TURN = 100

# ElevenLabs Voice Library voices, see profiles/voices.v2.json: adult female companion / adult male caller
# (the v1 pools) and, for tapes v4, adult male companion / adult female caller.
DEFAULT_COMPANION_VOICES: tuple[str, ...] = tuple(v["voice_id"] for v in _VOICES["elevenlabs"]["companion"])
DEFAULT_USER_VOICES: tuple[str, ...] = tuple(v["voice_id"] for v in _VOICES["elevenlabs"]["user"])
DEFAULT_COMPANION_VOICES_MAN: tuple[str, ...] = tuple(
    v["voice_id"] for v in _VOICES["elevenlabs"].get("companion_man", ())
)
DEFAULT_USER_VOICES_WOMAN: tuple[str, ...] = tuple(
    v["voice_id"] for v in _VOICES["elevenlabs"].get("user_woman", ())
)
RETIRED_ELEVENLABS_VOICES: frozenset[str] = frozenset(_VOICES["elevenlabs"].get("retired_voice_ids", ()))
_VOICE_NAMES: dict[str, str] = {
    v["voice_id"]: v["name"] for role in VOICE_POOLS for v in _VOICES["elevenlabs"].get(role, ())
}
# Synthetic (offline) voices: base pitch by speaker and gender.
_SYNTH_FREQ: dict[tuple[str, str], float] = {
    ("companion", "woman"): 225.0,
    ("companion", "man"): 128.0,
    ("user", "man"): 145.0,
    ("user", "woman"): 212.0,
}

MIN_NOVEL_DIRECTIVE_RATIO = 0.30
TAPE_FILES: tuple[str, ...] = (
    "tape.json",
    "persona.json",
    "companion_audio.wav",
    "user_mic.wav",
    "timeline.jsonl",
)


@dataclass(frozen=True)
class DialogueTurn:
    speaker: Literal["companion", "user"]
    text: str
    start_ms: int
    end_ms: int


@dataclass(frozen=True)
class DialogueScript:
    companion_lines: tuple[str, ...]  # may contain production audio tags ([moans softly] ...)
    user_lines: tuple[str, ...]
    prompt_template_idx: int
    source: str  # "deterministic" | "llm:<model id>"
    requests: tuple[str, ...] = ()  # grammar profiles: the caller's request per directive (directive text)


@dataclass(frozen=True)
class WindowTapeManifest:
    """Summary of all private tapes generated for a single evaluation window."""

    window_id: int
    window_seed: str
    tape_ids: tuple[str, ...]
    unique_personas: int
    total_directives: int
    novel_directives: int
    novel_directive_ratio: float
    storage_prefix: str | None = None
    tape_metas: tuple[TapeMeta, ...] = ()
    profile: str = ""


class DialogueBackend(Protocol):
    """Generates fresh dialogue lines for a procedural persona and directive sequence."""

    def generate_script(
        self,
        *,
        persona: PersonaPack,
        directives: Sequence[DirectiveLabel],
        window_id: int,
        seed: str,
        spec: DialogueSpec,
    ) -> DialogueScript: ...


class TtsBackend(Protocol):
    """Synthesizes raw PCM s16le mono audio for companion (24 kHz) and user mic (16 kHz).

    Voice per persona: the factory calls with ``seed = "<voice_seed>:<turn>"`` (voice_seed = tape seed); a
    backend must pick the voice from ``voice_seed`` and the speaker only, so every line of a tape has the
    same voice. Optional extras a backend may provide: ``styles`` (frozenset of style kinds such as
    ``"whisper"`` it renders when the line starts with the production tag, e.g. ``"[whispers] ..."``),
    ``engine`` (exact model name) and ``describe_voice(*, voice_seed, speaker) -> dict`` (recorded in
    ``TapeMeta.voices``).
    """

    @property
    def voice_source(self) -> VoiceSource: ...

    def synthesize_pcm(
        self,
        *,
        text: str,
        speaker: Literal["companion", "user"],
        sample_rate: int,
        seed: str,
        target_duration_s: float,
    ) -> bytes: ...


def _voice_seed(seed: str) -> str:
    return seed.rsplit(":", 1)[0] if ":" in seed else seed


def _speaker_gender(voice_seed: str, speaker: Literal["companion", "user"]) -> str:
    companion, caller = voice_genders(voice_seed)
    return companion if speaker == "companion" else caller


def _pick(pool: Sequence[str], *parts: str) -> str:
    return pool[int(hashlib.sha256(":".join(parts).encode()).hexdigest()[:8], 16) % len(pool)]


class DeterministicDialogueBackend:
    """Offline deterministic dialogue from the profile's line banks."""

    _COMPANION_BANK: tuple[str, ...] = (
        "Hey babe, come closer so I can see you properly tonight.",
        "Mmm, maybe we should keep our little moment slow and playful.",
        "Promise me you won't look away while I show you this pose.",
        "Oh, you always know how to make me blush and smile on camera.",
    )
    _USER_BANK: tuple[str, ...] = (
        "You look amazing right now, don't stop.",
        "Hold that pose for a few seconds.",
        "Turn slightly so I can see all of you.",
    )

    def generate_script(
        self,
        *,
        persona: PersonaPack,
        directives: Sequence[DirectiveLabel],
        window_id: int,
        seed: str,
        spec: DialogueSpec,
    ) -> DialogueScript:
        rng = random.Random(f"dlg:{seed}:{persona.persona_id}:{window_id}")
        cb = spec.companion_bank or self._COMPANION_BANK
        ub = spec.user_bank or self._USER_BANK
        return DialogueScript(
            companion_lines=tuple(rng.sample(cb, k=min(len(cb), spec.companion_lines))),
            user_lines=tuple(rng.sample(ub, k=min(len(ub), spec.user_lines))),
            prompt_template_idx=window_id % max(1, len(spec.system_prompts)),
            source="deterministic",
        )


_MODE_TEXT = {
    "explicit": (
        "performs an explicit solo show for the caller in $n_steps planned steps. Explicit language is fine."
    ),
    "sfw": (
        "performs a playful, flirty but non-nude show for the caller in $n_steps planned steps: the "
        "companion stays fully dressed the whole call and never undresses or shows nudity."
    ),
}


def _grammar_dialogue_spec(
    spec: DialogueSpec, plan: TapePlan, extras: dict[str, Any], vocab: Any
) -> DialogueSpec:
    """The dialogue spec of one grammar tape: system prompts with the persona's gender, the caller's gender,
    the tape mode and the number of steps filled in (`$noun`, `$subj`, `$caller`, `$mode`, `$n_steps`,
    `$n_lines`, `$last`, `$age_range`, `$pause`)."""
    from string import Template

    n = len(plan.directives)
    words = PRONOUNS.get(plan.gender, PRONOUNS["woman"])
    mapping = {
        "noun": words["noun"],
        "subj": words["subj"],
        "obj": words["obj"],
        "poss": words["poss"],
        "caller": PRONOUNS.get(str(extras.get("caller_gender", "man")), PRONOUNS["man"])["noun"],
        "age_range": f"{vocab.age_min}-{vocab.age_max}",
        "n_steps": str(n),
        "n_lines": str(2 * n + 2),
        "last": str(2 * n + 1),
        "pause": "moan and breathe" if plan.mode == "explicit" else "laugh and breathe",
    }
    mapping["mode"] = Template(_MODE_TEXT[plan.mode]).safe_substitute(mapping)
    prompts = tuple(Template(t).safe_substitute(mapping) for t in spec.system_prompts)
    return spec.model_copy(update={"system_prompts": prompts, "companion_lines": min(16, 2 * n + 2)})


def _directive_brief(directives: Sequence[DirectiveLabel]) -> str:
    if any(d.outcome for d in directives):  # ladder profile: steps with category, clothing and outcome
        return "Planned steps, in order (the companion lines follow them one by one):\n" + "\n".join(
            f"{i}. [{d.category}] {d.act.replace('_', ' ')} - position: {d.position.replace('_', ' ')}; "
            f"clothing before: {d.clothing}; visible result: {d.outcome}"
            for i, d in enumerate(directives, start=1)
        )
    return (
        "Planned on-camera acts, in order: "
        + ", ".join(f"{d.act} ({d.position}, {d.framing})" for d in directives)
        + "."
    )


class ChatDialogueBackend:
    """Dialogue from the configured chat model on any OpenAI-compatible endpoint (`api_style` openai-chat),
    with prompt-template rotation. The endpoint's `extra_body` (server dialect options) is merged into the
    request."""

    def __init__(
        self,
        endpoint: ModelEndpoint,
        api_key: str = "",
        *,
        timeout_s: float = 45.0,
        max_retries: int = 2,
        client: httpx.Client | None = None,
    ) -> None:
        if endpoint.api_style != "openai-chat":
            raise ValueError(f"dialogue endpoint must use api_style openai-chat, got {endpoint.api_style!r}")
        if endpoint.key_env and not api_key.strip():
            raise ValueError(f"dialogue model {endpoint.model!r} requires a non-empty ${endpoint.key_env}")
        self.endpoint = endpoint
        self._api_key = api_key.strip()
        self._url = endpoint.url("chat/completions")
        self._timeout_s = timeout_s
        self._max_retries = max_retries
        self._client = client

    @property
    def model(self) -> str:
        return self.endpoint.model

    def generate_script(
        self,
        *,
        persona: PersonaPack,
        directives: Sequence[DirectiveLabel],
        window_id: int,
        seed: str,
        spec: DialogueSpec,
    ) -> DialogueScript:
        tmpl_idx = window_id % len(spec.system_prompts)
        system_prompt = spec.system_prompts[tmpl_idx] + spec.tags_hint
        user_prompt = (
            f"Persona: {persona.body_description}; wearing {persona.clothing}; hair: {persona.hair}.\n"
            f"{_directive_brief(directives)}\n"
            f"Seed tag: {seed[:12]}. Return JSON only."
        )
        body: dict[str, Any] = {
            "model": self.endpoint.model,
            "temperature": 0.7,
            "max_tokens": 2048,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            **self.endpoint.extra_body,
        }
        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}

        own_client = self._client is None
        http = self._client or httpx.Client(headers=headers, timeout=self._timeout_s)
        last_err = ""
        try:
            for attempt in range(self._max_retries):
                try:
                    resp = http.post(self._url, json=body, headers=headers, timeout=self._timeout_s)
                except httpx.HTTPError as exc:
                    last_err = repr(exc)
                    resp = None
                if resp is not None and resp.status_code == 200:
                    payload = resp.json()
                    content = str(payload["choices"][0]["message"]["content"] or "")
                    parsed = _parse_dialogue_json(content)
                    if parsed is not None:
                        c_lines, u_lines = parsed
                        return DialogueScript(
                            companion_lines=c_lines,
                            user_lines=u_lines,
                            prompt_template_idx=tmpl_idx,
                            source=f"llm:{self.endpoint.model}",
                            requests=_parse_requests(content),
                        )
                    last_err = f"unparseable dialogue JSON: {content[:160]}"
                elif resp is not None:
                    last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
                    if resp.status_code < 500 and resp.status_code != 429:
                        break
                if attempt + 1 < self._max_retries:
                    time.sleep(1.5 * (attempt + 1))
        finally:
            if own_client:
                http.close()

        raise RuntimeError(
            f"dialogue model {self.endpoint.model} failed after {self._max_retries} attempts: {last_err}"
        )


class VeniceDialogueBackend(ChatDialogueBackend):
    """Backward-compatible constructor: the default dialogue endpoint (models.json), optionally another model
    id or full chat-completions URL. New code builds a :class:`ChatDialogueBackend` from a ModelEndpoint."""

    def __init__(
        self,
        api_key: str,
        *,
        model: str | None = None,
        url: str | None = None,
        timeout_s: float = 45.0,
        max_retries: int = 2,
        client: httpx.Client | None = None,
    ) -> None:
        ep = load_model_config().dialogue
        update: dict[str, Any] = {}
        if model:
            update["model"] = model
        if url:
            update["base_url"] = url.rstrip("/").removesuffix("/chat/completions")
        if update:
            ep = ModelEndpoint.model_validate({**ep.model_dump(), **update})
        super().__init__(ep, api_key, timeout_s=timeout_s, max_retries=max_retries, client=client)


def _parse_dialogue_json(raw: str) -> tuple[tuple[str, ...], tuple[str, ...]] | None:
    text = raw.strip()
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    c_raw = obj.get("companion_lines")
    u_raw = obj.get("user_lines")
    if not isinstance(c_raw, list) or not isinstance(u_raw, list):
        return None
    c_lines = tuple(str(x).strip() for x in c_raw if str(x).strip())
    u_lines = tuple(str(x).strip() for x in u_raw if str(x).strip())
    if not c_lines or not u_lines:
        return None
    return c_lines, u_lines


def _parse_requests(raw: str) -> tuple[str, ...]:
    """The optional "requests" list of a dialogue answer (grammar profiles); '' for a non-string item."""
    m = re.search(r"\{.*\}", raw.strip(), flags=re.DOTALL)
    if not m:
        return ()
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return ()
    req = obj.get("requests") if isinstance(obj, dict) else None
    if not isinstance(req, list):
        return ()
    return tuple(str(x).strip() if isinstance(x, str) else "" for x in req)


class SyntheticTtsBackend:
    """Offline deterministic speech-cadence PCM synthesizer for tests & dry-runs."""

    styles: frozenset[str] = frozenset()
    engine = "synthetic"

    @property
    def voice_source(self) -> VoiceSource:
        return "synthetic"

    def describe_voice(self, *, voice_seed: str, speaker: Literal["companion", "user"]) -> dict[str, Any]:
        gender = _speaker_gender(voice_seed, speaker)
        return {"engine": "synthetic", "base_freq_hz": _SYNTH_FREQ[(speaker, gender)], "gender": gender}

    def synthesize_pcm(
        self,
        *,
        text: str,
        speaker: Literal["companion", "user"],
        sample_rate: int,
        seed: str,
        target_duration_s: float,
    ) -> bytes:
        base_freq = _SYNTH_FREQ[(speaker, _speaker_gender(_voice_seed(seed), speaker))]
        pcm, _ = _synthesize_wav_pcm(
            duration_s=max(0.25, target_duration_s),
            sample_rate=sample_rate,
            seed=f"{seed}:{speaker}:{text}",
            base_freq_hz=base_freq,
        )
        return pcm


class ElevenLabsTtsBackend:
    """Raw PCM TTS over the ElevenLabs API style (24 kHz companion / 16 kHz user mic); default model Eleven v4
    Turbo (the validator standard), at the configured endpoint (models.json `tts`).

    One voice per persona and speaker (picked from the tape's voice seed; the seed's gender tag picks the
    pool: a woman / man companion, a man / woman caller), Voice Library voices only: Default (premade) voices
    are refused because they are retired on 2026-12-31.
    """

    styles: frozenset[str] = frozenset({"whisper"})  # v4 performs "[whispers] ..." itself
    api_style = "elevenlabs-tts"

    def __init__(
        self,
        api_key: str,
        *,
        model_id: str | None = None,
        companion_voices: Sequence[str] = DEFAULT_COMPANION_VOICES,
        user_voices: Sequence[str] = DEFAULT_USER_VOICES,
        companion_voices_man: Sequence[str] = DEFAULT_COMPANION_VOICES_MAN,
        user_voices_woman: Sequence[str] = DEFAULT_USER_VOICES_WOMAN,
        voice_settings: dict[str, Any] | None = None,
        base_url: str | None = None,  # ".../text-to-speech"; default: the configured tts endpoint
        timeout_s: float = 45.0,
        client: httpx.Client | None = None,
        require_key: bool = True,
    ) -> None:
        if require_key and (not api_key or not api_key.strip()):
            raise ValueError("ElevenLabsTtsBackend requires a non-empty API key (ELEVENLABS_API_KEY)")
        model_id = model_id or load_model_config().tts.model
        base_url = base_url or load_model_config().tts.url("text-to-speech")
        retired = sorted(
            (set(companion_voices) | set(user_voices) | set(companion_voices_man) | set(user_voices_woman))
            & RETIRED_ELEVENLABS_VOICES
        )
        if retired:
            raise ValueError(f"ElevenLabs Default voices retire on 2026-12-31, use library voices: {retired}")
        if not companion_voices or not user_voices:
            raise ValueError("ElevenLabsTtsBackend needs at least one companion and one user voice")
        self._api_key = (api_key or "").strip()
        self._model_id = model_id
        self._companion_voices = tuple(companion_voices)
        self._user_voices = tuple(user_voices)
        # (speaker, gender) -> pool; a missing gender pool falls back to the v1 pool of that speaker
        self._pools: dict[tuple[str, str], tuple[str, ...]] = {
            ("companion", "woman"): self._companion_voices,
            ("user", "man"): self._user_voices,
            ("companion", "man"): tuple(companion_voices_man) or self._companion_voices,
            ("user", "woman"): tuple(user_voices_woman) or self._user_voices,
        }
        self._settings = dict(voice_settings or _VOICES["elevenlabs"]["voice_settings"])
        self._base_url = base_url.rstrip("/")
        self._timeout_s = timeout_s
        self._client = client

    @classmethod
    def from_endpoint(cls, endpoint: ModelEndpoint, api_key: str = "", **kw: Any) -> ElevenLabsTtsBackend:
        if endpoint.api_style != "elevenlabs-tts":
            raise ValueError(f"tts endpoint must use api_style elevenlabs-tts, got {endpoint.api_style!r}")
        return cls(
            api_key,
            model_id=endpoint.model,
            base_url=endpoint.url("text-to-speech"),
            require_key=bool(endpoint.key_env),
            **kw,
        )

    @property
    def voice_source(self) -> VoiceSource:
        return "elevenlabs-v4"

    @property
    def model(self) -> str:
        return self._model_id

    @property
    def voice_pools(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        return self._companion_voices, self._user_voices

    @property
    def gender_pools(self) -> dict[str, tuple[str, ...]]:
        """Every pool by voices-file key (companion, user, companion_man, user_woman)."""
        return {key: self._pools[sg] for key, sg in VOICE_POOLS.items()}

    @property
    def engine(self) -> str:
        return f"elevenlabs:{self._model_id}"

    def voice_for(self, voice_seed: str, speaker: Literal["companion", "user"]) -> str:
        pool = self._pools[(speaker, _speaker_gender(voice_seed, speaker))]
        return _pick(pool, voice_seed, speaker)

    def describe_voice(self, *, voice_seed: str, speaker: Literal["companion", "user"]) -> dict[str, Any]:
        vid = self.voice_for(voice_seed, speaker)
        return {"engine": self.engine, "voice_id": vid, "name": _VOICE_NAMES.get(vid, "")}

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
        if sample_rate == 24_000:
            fmt = "pcm_24000"
        elif sample_rate == 16_000:
            fmt = "pcm_16000"
        else:
            raise ValueError(
                f"Unsupported ElevenLabs PCM sample_rate={sample_rate} (expected 24000 or 16000)"
            )

        voice_id = self.voice_for(_voice_seed(seed), speaker)
        url = f"{self._base_url}/{voice_id}?output_format={fmt}"
        body = {"text": text, "model_id": self._model_id, "voice_settings": self._settings}
        own_client = self._client is None
        http = self._client or httpx.Client(timeout=self._timeout_s)
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["xi-api-key"] = self._api_key
        try:
            resp = None
            for attempt in range(3):  # transient 429 / 5xx: two retries
                resp = http.post(url, json=body, headers=headers, timeout=self._timeout_s)
                if resp.status_code == 200 or (resp.status_code < 500 and resp.status_code != 429):
                    break
                time.sleep(2.0 * (attempt + 1))
            assert resp is not None
            if resp.status_code != 200:
                raise RuntimeError(
                    f"TTS {self._model_id} HTTP {resp.status_code} for voice {voice_id}: {resp.text[:250]}"
                )
            pcm = resp.content
            # Ensure even byte count for s16le samples
            if len(pcm) % 2 == 1:
                pcm = pcm[:-1]
            return pcm
        finally:
            if own_client:
                http.close()


def _pcm_to_wav_bytes(pcm: bytes, sample_rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


def _fit_pcm_length(pcm: bytes, *, sample_rate: int, duration_s: float) -> bytes:
    target_bytes = max(2, int(round(duration_s * sample_rate)) * 2)
    if len(pcm) >= target_bytes:
        return pcm[:target_bytes]
    return pcm + b"\x00" * (target_bytes - len(pcm))


def _place_turn_pcm(
    track: bytearray,
    pcm: bytes,
    *,
    start_ms: int,
    sample_rate: int,
) -> int:
    """Overlay a single mono s16le turn into a full-duration track buffer; returns end_ms."""
    start_byte = max(0, int(round((start_ms / 1000.0) * sample_rate)) * 2)
    if start_byte >= len(track):
        return start_ms
    avail = len(track) - start_byte
    clip = pcm[:avail]
    if len(clip) % 2 == 1:
        clip = clip[:-1]
    track[start_byte : start_byte + len(clip)] = clip
    end_ms = start_ms + int(round((len(clip) / 2.0) / sample_rate * 1000.0))
    return end_ms


def directive_combo_key(d: DirectiveLabel) -> str:
    """Canonical key for tracking directive novelty across windows."""
    return f"{d.act}|{d.position}|{d.framing}"


def _build_word_alignment(text: str, start_ms: int, end_ms: int) -> list[dict[str, Any]]:
    words = [w for w in re.findall(r"[A-Za-z']+", strip_tags(text)) if w]
    if not words:
        return []
    span = max(100, end_ms - start_ms)
    step = span / len(words)
    out: list[dict[str, Any]] = []
    for idx, w in enumerate(words):
        ws = int(round(start_ms + idx * step))
        we = int(round(start_ms + (idx + 1) * step))
        out.append({"word": w, "start_ms": ws, "end_ms": max(ws + 10, we)})
    return out


def _merge(spans: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for a, b in sorted(sp for sp in spans if sp[1] > sp[0]):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def companion_speech_ms(
    timeline: Sequence[dict[str, Any]], nonverbals: Sequence[NonverbalLabel], duration_ms: int
) -> int:
    """Milliseconds of companion SPEECH that lip-sync can be measured on: the aligned word spans minus every
    nonverbal span (moans, sighs, breaths, whispered words — the analyzer excludes those from the
    correlation), clipped to the tape."""
    speech = _merge(
        [
            (max(0, int(w["start_ms"])), min(duration_ms, int(w["end_ms"])))
            for e in timeline
            if e.get("type") == "companion_alignment"
            for w in e.get("words", ())
        ]
    )
    excl = _merge([(lab.start_ms, lab.end_ms) for lab in nonverbals])
    total = 0
    for a, b in speech:
        cut = sum(max(0, min(b, y) - max(a, x)) for x, y in excl)
        total += (b - a) - cut
    return total


def companion_speech_share(tape_dir: Path) -> float:
    """`companion_speech_ms / duration` of a generated tape directory (tape.json + timeline.jsonl)."""
    meta = TapeMeta.model_validate(json.loads((tape_dir / "tape.json").read_text(encoding="utf-8")))
    timeline = [
        json.loads(line)
        for line in (tape_dir / "timeline.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return companion_speech_ms(timeline, meta.nonverbal_labels, meta.duration_ms) / max(1, meta.duration_ms)


# (speaker, line index, earliest start as a fraction of the tape) — short tapes keep the original 3-turn
# layout; long tapes use the profile's `dialogue.turn_plan` when it has one
_TURNS_SHORT: tuple[tuple[Literal["companion", "user"], int, float], ...] = (
    ("companion", 0, 0.0),
    ("user", 0, 0.30),
    ("companion", 1, 0.58),
)
_TURNS_LONG: tuple[tuple[Literal["companion", "user"], int, float], ...] = (
    ("companion", 0, 0.0),
    ("user", 0, 0.22),
    ("companion", 1, 0.38),
    ("user", 1, 0.60),
    ("companion", 2, 0.72),
)
_TURN_GAP_MS = 150
_STAGE_RE = re.compile(r"\*[^*]{0,80}\*|\([^()]{0,80}\)")


def _ms(n_bytes: int, sample_rate: int) -> int:
    return int(round(n_bytes / 2 / sample_rate * 1000))


_MIN_FIT_SOUND_MS = 900  # a sound shortened to fit its section keeps at least this much


def _shorten_sound(rl: RenderedLine, ms: int) -> RenderedLine:
    """A single-sound line cut to `ms` with a fade-out; its label shortened to match."""
    n = ms * COMPANION_SAMPLE_RATE // 1000 * 2
    if len(rl.pcm) <= n:
        return rl
    pcm = fade(rl.pcm[:n], COMPANION_SAMPLE_RATE, ms=60)
    labels = tuple(replace(lab, end_ms=min(lab.end_ms, ms)) for lab in rl.labels)
    return RenderedLine(pcm=pcm, spoken_text=rl.spoken_text, speech_spans=rl.speech_spans, labels=labels)


def _trim_speech(rl: RenderedLine) -> RenderedLine:
    """A plain speech line (one span, no labels) without the engine's leading / trailing silence."""
    if rl.labels or len(rl.speech_spans) != 1 or not rl.pcm:
        return rl
    pcm = trim_silence(rl.pcm, COMPANION_SAMPLE_RATE, rel_db=-45.0, pad_ms=80) or rl.pcm
    span = (rl.speech_spans[0][0], 0, _ms(len(pcm), COMPANION_SAMPLE_RATE))
    return RenderedLine(pcm=pcm, spoken_text=rl.spoken_text, speech_spans=(span,), labels=())


def fit_line(text: str, lo: int, hi: int, *, slack: int = 3) -> str | None:
    """A model line cleaned for speech (audio tags, *stage directions* and (asides) removed), or None when it
    breaks a content ban or has fewer than `lo` words. Lines longer than `hi + slack` words are cut at the
    last sentence or clause end inside that limit (None if there is none)."""
    t = strip_tags(_STAGE_RE.sub(" ", text)).strip().strip('"\u201c\u201d').strip()
    t = re.sub(r"\s+", " ", t)
    if not t or policy_violation(t) is not None:
        return None
    n = word_count(t)
    if n < lo:
        return None
    if n <= hi + slack:
        return t
    words = t.split(" ")
    for k in range(min(len(words), hi + slack), 0, -1):
        if re.search(r"[.!?,;:]$", words[k - 1]):
            cut = " ".join(words[:k]).rstrip(",;:")
            if cut[-1] not in ".!?":
                cut += "."
            return cut if word_count(cut) >= lo else None
    return None


def clothing_state(item: ClothingItem, worn: set[str], lad: LadderSpec) -> str:
    """What she wears now: the outfit text while nothing is off, else the bare body regions plus the garments
    still on (e.g. "topless, bare breasts exposed, wearing only the black lace panties"), or "fully naked"."""
    if worn >= set(item.has):
        return item.text
    regions: list[str] = []
    for g in item.has:
        r = lad.exposes.get(g)
        if g not in worn and r and r not in regions:
            regions.append(r)
    remaining = [item.garments.get(g, g) for g in item.has if g in worn]
    if not remaining:
        return "fully naked"
    parts = [lad.bare_text.get(r, f"bare {r}") for r in regions]
    parts.append("wearing only the " + " and the ".join(remaining))
    return ", ".join(parts)


@dataclass
class _TapeAudio:
    """Companion / caller tracks of one tape being laid out, with the timeline and nonverbal labels."""

    comp_track: bytearray
    mic_track: bytearray
    duration_ms: int
    timeline: list[dict[str, Any]] = field(default_factory=list)
    nonverbals: list[NonverbalLabel] = field(default_factory=list)
    c_lines: list[str] = field(default_factory=list)
    u_lines: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def empty(cls, duration_s: float) -> _TapeAudio:
        return cls(
            comp_track=bytearray(int(round(duration_s * COMPANION_SAMPLE_RATE)) * 2),
            mic_track=bytearray(int(round(duration_s * USER_MIC_SAMPLE_RATE)) * 2),
            duration_ms=int(round(duration_s * 1000)),
        )

    def place_companion(self, rl: RenderedLine, start: int) -> int:
        end = _place_turn_pcm(self.comp_track, rl.pcm, start_ms=start, sample_rate=COMPANION_SAMPLE_RATE)
        if rl.speech_spans or not rl.labels:
            words: list[dict[str, Any]] = []
            for text_, s_ms, e_ms in rl.speech_spans:
                if start + s_ms < end:
                    words += _build_word_alignment(text_, start + s_ms, min(end, start + e_ms))
            self.timeline.append({"type": "companion_alignment", "t_ms": start, "words": words})
        for lab in rl.labels:
            a, b = start + lab.start_ms, min(end, start + lab.end_ms)
            if a >= b:
                continue
            self.nonverbals.append(
                NonverbalLabel(
                    kind=lab.kind,
                    start_ms=a,
                    end_ms=b,
                    tag=lab.tag,
                    source=lab.source,
                    confidence=lab.confidence,
                )
            )
            self.timeline.append(
                {"type": "nonverbal", "t_ms": a, "end_ms": b, "kind": lab.kind, "tag": lab.tag}
            )
        return end

    def place_user(self, pcm: bytes, start: int) -> int:
        end = _place_turn_pcm(self.mic_track, pcm, start_ms=start, sample_rate=USER_MIC_SAMPLE_RATE)
        self.timeline.append({"type": "event", "t_ms": start, "name": "user_speaking_start"})
        self.timeline.append(
            {"type": "event", "t_ms": min(self.duration_ms, end), "name": "user_speaking_stop"}
        )
        return end


@dataclass
class WindowTapeFactory:
    """Generates private, non-repeating window tape sets and uploads them to ObjectStore."""

    dialogue_backend: DialogueBackend = field(default_factory=DeterministicDialogueBackend)
    tts_backend: TtsBackend = field(default_factory=SyntheticTtsBackend)
    logger: ObsLogger | None = None
    profile: TapeProfile | str = DEFAULT_PROFILE
    portrait_backend: PortraitBackend = field(default_factory=SyntheticPortraitBackend)
    nonverbal_source: NonverbalSource | None = field(default_factory=SyntheticNonverbalSource)
    # Optional check of a generated portrait (e.g. the full-body detector): (image bytes) -> (ok, reason)
    portrait_check: Callable[[bytes], tuple[bool, str]] | None = None
    portrait_attempts: int = 3
    # Scoring windows: only the standard models (SCORING_STANDARD) and the default profile; raises otherwise.
    for_scoring: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.profile, str):
            self.profile = load_profile(self.profile)
        if self.for_scoring:
            problems = scoring_problems(self)
            if problems:
                raise NonStandardModelError(
                    "scoring tapes need the validator standard models: " + "; ".join(problems)
                )

    @property
    def prof(self) -> TapeProfile:
        assert isinstance(self.profile, TapeProfile)
        return self.profile

    # ---------------------------------------------------------------------------------------------- persona
    def _sample_persona(
        self,
        rng: random.Random,
        *,
        window_id: int,
        tape_index: int,
        used_persona_ids: set[str],
    ) -> tuple[PersonaPack, dict[str, Any], dict[str, Any]]:
        prof = self.prof
        gw = prof.gender_weights
        gender = prof.persona.gender
        if gw:  # v4: the persona's gender is drawn per tape (e.g. 80 % women, 20 % men)
            genders = sorted(gw)
            gender = rng.choices(genders, weights=[gw[x] for x in genders])[0]
        v = prof.vocab_for(gender)
        age = rng.randint(v.age_min, v.age_max)
        body = rng.choice(v.bodies)
        hair = rng.choice(v.hair)
        clothing = rng.choice(v.clothing)
        setting = rng.choice(v.settings)
        temperament = rng.choice(v.temperaments)
        pose = rng.choice(self.prof.portrait.poses)

        salt = 0
        while True:
            raw = f"w{window_id}:t{tape_index}:{hair}:{clothing.text}:{setting}:{salt}"
            pid = f"persona-{hashlib.sha256(raw.encode()).hexdigest()[:12]}"
            if pid not in used_persona_ids:
                used_persona_ids.add(pid)
                break
            salt += 1

        persona = PersonaPack(
            persona_id=pid,
            body_description=v.body_description.format(age=age, body=body, setting=setting),
            clothing=clothing.text,
            hair=hair,
            tattoos=[],
            intimacy_stage=self.prof.intimacy_stage,
            allowed_acts=[a.id for a in self.prof.directives.acts],
            width=STREAM_WIDTH,
            height=STREAM_HEIGHT,
            target_fps=24,
            pixfmt="RGB24",
        )
        user_persona: dict[str, Any] = {"language": "en", "temperament": temperament, "setting": setting}
        extras: dict[str, Any] = {
            "age": age,
            "body": body,
            "clothing": clothing,
            "setting": setting,
            "pose": pose,
            "gender": gender,
            "caller_gender": "man",
        }
        pp = self.prof.portrait.pose_positions
        if pp:
            extras["start_position"] = pp[self.prof.portrait.poses.index(pose)]
        gram = prof.directives.grammar
        if gram is not None:  # v4: who calls (picks the caller's voice), recorded with the persona
            cw = gram.caller_gender.get(gender, {"man": 1.0})
            callers = sorted(cw)
            extras["caller_gender"] = rng.choices(callers, weights=[cw[x] for x in callers])[0]
            user_persona.update(gender=gender, caller_gender=extras["caller_gender"])
        return persona, user_persona, extras

    # ----------------------------------------------------------------------------------------------
    # directives
    def _sample_directives(
        self,
        rng: random.Random,
        *,
        duration_ms: int,
        clothing: ClothingItem | str,
        count: int,
        historical_combos: set[str],
        force_novel: bool,
    ) -> list[DirectiveLabel]:
        """Pick `count` directives: every act at most once per tape, garments the act needs still on, novel
        act|position|framing combos first."""
        vocab = self.prof.directives
        item = clothing if isinstance(clothing, ClothingItem) else ClothingItem(text=clothing)
        worn = set(item.has)
        by_id = {a.id: a for a in vocab.acts}
        chosen: list[tuple[str, str, str]] = []
        used_acts: set[str] = set()
        for i in range(count):
            pool = [
                (a.id, pos, fr)
                for a in vocab.acts
                if a.id not in used_acts and (not a.requires_any or worn & set(a.requires_any))
                for pos in vocab.positions_for(a)
                for fr in vocab.framings
            ]
            if not pool:
                break
            novel = [c for c in pool if f"{c[0]}|{c[1]}|{c[2]}" not in historical_combos]
            pick = rng.choice(novel) if (force_novel or i == 0) and novel else rng.choice(pool)
            chosen.append(pick)
            used_acts.add(pick[0])
            worn -= set(by_id[pick[0]].removes)

        directives: list[DirectiveLabel] = []
        n = max(1, len(chosen))
        stride = max(1000, duration_ms // (n + 1))
        for idx, (act, pos, fr) in enumerate(chosen, start=1):
            lo = min(vocab.first_start_ms, max(300, duration_ms - 800))
            start_ms = min(max(lo, idx * stride - stride // 3), max(300, duration_ms - 800))
            directives.append(
                DirectiveLabel(
                    id=f"dir_{idx:02d}",
                    start_ms=start_ms,
                    act=act,
                    position=pos,
                    framing=fr,
                    clothing=item.text,
                    deadline_start_ms=min(duration_ms, start_ms + vocab.deadline_start_ms),
                    deadline_done_ms=min(duration_ms, start_ms + vocab.deadline_done_ms),
                )
            )
        return directives

    def _sample_ladder(
        self,
        rng: random.Random,
        *,
        duration_ms: int,
        clothing: ClothingItem,
        start_position: str,
        historical_combos: set[str],
        force_novel: bool,
    ) -> list[DirectiveLabel]:
        """The profile's fixed ladder (undress -> caress -> masturbate -> pose): per step one act whose
        garment and bare-body needs hold in the clothing state left by the earlier steps; the position stays
        where she is when the act allows it (a pose step always changes it); novel combos first.
        Every directive carries its category, required outcome and the clothing state at its start."""
        vocab = self.prof.directives
        lad = vocab.ladder
        assert lad is not None
        n = min(len(lad.steps), vocab.count_for(duration_ms / 1000.0))
        slots = lad.slots(duration_ms, n)
        worn = set(clothing.has)
        bare: set[str] = set()
        pos = start_position
        out: list[DirectiveLabel] = []
        for i, (step, (t0, t_start, t_done, _)) in enumerate(zip(lad.steps[:n], slots, strict=True)):
            state = clothing_state(clothing, worn, lad)
            pool: list[tuple[ActSpec, str, str]] = [
                (a, p, fr)
                for a in vocab.acts
                if a.category == step.category
                and (not a.requires_any or worn & set(a.requires_any))
                and set(a.requires_bare) <= bare
                for p in vocab.positions_for(a)
                if not (step.category == "pose" and p == pos)
                for fr in vocab.framings
            ]
            if not pool:
                raise ValueError(
                    f"profile {self.prof.ref}: no {step.category} act fits {state!r} in position {pos}"
                )
            stay = [c for c in pool if c[1] == pos] if step.category != "pose" else pool
            novel = [c for c in pool if f"{c[0].id}|{c[1]}|{c[2]}" not in historical_combos]
            if (force_novel or i == 0) and novel:
                cands = [c for c in novel if c in stay] or novel
            else:
                cands = stay or pool
            by_id = {c[0].id: c[0] for c in cands}
            ids = sorted(by_id)  # weighted act first, then one of its position/framing combos
            aid = rng.choices(ids, weights=[by_id[x].weight for x in ids])[0]
            act, pos, fr = rng.choice([c for c in cands if c[0].id == aid])
            worn -= set(act.removes)
            bare |= {lad.exposes[g] for g in act.removes if g in lad.exposes}
            out.append(
                DirectiveLabel(
                    id=f"dir_{i + 1:02d}",
                    start_ms=t0,
                    act=act.id,
                    position=pos,
                    framing=fr,
                    clothing=state,
                    deadline_start_ms=t_start,
                    deadline_done_ms=t_done,
                    category=act.category,
                    outcome=act.outcome,
                )
            )
        return out

    # ---------------------------------------------------------------------------------------------- portrait
    def _make_portrait(
        self, out_dir: Path, persona: PersonaPack, extras: dict[str, Any], tape_seed: str
    ) -> tuple[str, dict[str, Any]]:
        spec = self.prof.portrait
        clothing = extras["clothing"]
        voc = self.prof.vocab_for(str(extras.get("gender") or self.prof.persona.gender))
        template = voc.portrait_prompt or spec.prompt
        negative = voc.portrait_negative or spec.negative_prompt
        prompt = template.format(
            pose=extras["pose"],
            body_description=persona.body_description,
            hair=persona.hair,
            clothing=clothing.text if isinstance(clothing, ClothingItem) else str(clothing),
            age=extras["age"],
        )
        seed = int(tape_seed[:8], 16)
        check_note = ""
        img = None
        for attempt in range(max(1, self.portrait_attempts)):
            img = self.portrait_backend.generate(
                prompt=prompt,
                negative_prompt=negative,
                seed=seed + attempt,
                width=spec.width,
                height=spec.height,
            )
            if self.portrait_check is None:
                break
            ok, check_note = self.portrait_check(img.data)
            if ok:
                check_note = "ok"
                break
        assert img is not None
        if self.for_scoring and self.portrait_check is not None and check_note != "ok":
            raise RuntimeError(
                f"portrait failed the full-body check {self.portrait_attempts} times: {check_note}"
            )
        for old in out_dir.glob("portrait.*"):
            old.unlink()
        name = f"portrait.{img.ext}"
        (out_dir / name).write_bytes(img.data)
        meta = {
            "file": name,
            "model": img.model,
            "pose": extras["pose"],
            "seed": seed,
            "prompt_sha256": sha256_bytes(prompt.encode()),
            "sha256": sha256_bytes(img.data),
        }
        if check_note:
            meta["check"] = check_note
        return name, meta

    # ---------------------------------------------------------------------------------------------- dialogue
    def _clean_lines(
        self, lines: Sequence[str], bank: Sequence[str], need: int, rng: random.Random
    ) -> list[str]:
        """Drop lines that break a hard content ban; top up from the profile bank."""
        out = [ln for ln in lines if ln.strip() and policy_violation(ln) is None]
        spare = [b for b in bank if b not in out]
        rng.shuffle(spare)
        while len(out) < need and spare:
            out.append(spare.pop())
        return out

    def generate_tape(
        self,
        out_dir: Path,
        *,
        window_id: int,
        window_seed: str,
        tape_index: int,
        kind: Literal["screen", "duel", "confirm", "marathon"] = "duel",
        duration_s: float = 6.0,
        used_persona_ids: set[str] | None = None,
        historical_combos: set[str] | None = None,
        force_novel_directives: bool = True,
    ) -> tuple[TapeMeta, PersonaPack, DialogueScript]:
        """Generate a single private tape bundle on disk (compatible with load_tape_bundle)."""
        out_dir.mkdir(parents=True, exist_ok=True)
        used_pids = used_persona_ids if used_persona_ids is not None else set()
        hist_combos = historical_combos if historical_combos is not None else set()
        prof = self.prof

        tape_seed = sha256_bytes(f"{window_seed}:{window_id}:{kind}:{tape_index}".encode())
        rng = random.Random(tape_seed)
        tape_id = f"w{window_id}-{kind}-{tape_index:02d}-{tape_seed[:8]}"
        duration_ms = int(round(duration_s * 1000))

        persona, user_persona, extras = self._sample_persona(
            rng, window_id=window_id, tape_index=tape_index, used_persona_ids=used_pids
        )
        ladder = prof.directives.ladder
        gram = prof.directives.grammar
        gender = str(extras["gender"])
        voice_seed = voice_seed_for(tape_seed, gender, str(extras["caller_gender"]))
        plan: TapePlan | None = None
        if ladder is not None:
            directives = self._sample_ladder(
                rng,
                duration_ms=duration_ms,
                clothing=extras["clothing"],
                start_position=str(extras.get("start_position") or prof.directives.positions[0]),
                historical_combos=hist_combos,
                force_novel=force_novel_directives,
            )
        elif gram is not None:
            plan = sample_plan(
                rng,
                prof,
                gender=gender,
                clothing=extras["clothing"],
                start_position=str(extras.get("start_position") or prof.directives.positions[0]),
                duration_ms=duration_ms,
                historical_combos=hist_combos,
                force_novel=force_novel_directives,
            )
            directives = list(plan.directives)
            user_persona["tape_mode"] = plan.mode
        else:
            directives = self._sample_directives(
                rng,
                duration_ms=duration_ms,
                clothing=extras["clothing"],
                count=prof.directives.count_for(duration_s),
                historical_combos=hist_combos,
                force_novel=force_novel_directives,
            )
        portrait_name, portrait_meta = self._make_portrait(out_dir, persona, extras, tape_seed)
        persona = persona.model_copy(update={"reference_frames": [portrait_name]})

        spec = prof.dialogue
        if plan is not None:
            spec = _grammar_dialogue_spec(spec, plan, extras, prof.vocab_for(gender))
        script = self.dialogue_backend.generate_script(
            persona=persona,
            directives=directives,
            window_id=window_id,
            seed=tape_seed,
            spec=spec,
        )
        texts_replaced = 0
        if plan is not None:
            assert gram is not None
            texts, texts_replaced = directive_texts(rng, plan, gram, script.requests)
            directives = [d.model_copy(update={"text": t}) for d, t in zip(directives, texts, strict=True)]
        if ladder is not None:
            audio = self._ladder_audio(
                script, directives, ladder, rng, tape_seed=tape_seed, duration_s=duration_s
            )
        elif plan is not None:
            assert gram is not None
            audio = self._grammar_audio(
                script, directives, plan, gram, rng, voice_seed=voice_seed, duration_s=duration_s
            )
            audio.extra["requests_replaced"] = texts_replaced
            audio.extra["tape_mode"] = plan.mode
        else:
            audio = self._free_audio(script, rng, tape_seed=tape_seed, duration_s=duration_s)
        timeline, nonverbals = audio.timeline, audio.nonverbals

        lo, hi = prof.directives.intensity
        for i, d in enumerate(directives):
            if ladder is not None or plan is not None:  # the ladder / grammar tape escalates
                top = hi if plan is None or plan.mode == "explicit" else (lo + hi) / 2
                intensity = lo + (top - lo) * i / max(1, len(directives) - 1)
            else:
                intensity = rng.uniform(lo, hi)
            ev: dict[str, Any] = {
                "type": "directive",
                "t_ms": d.start_ms,
                "act": d.act,
                "position": d.position,
                "framing": d.framing,
                "intensity": round(intensity, 2),
                "clothing": d.clothing,
            }
            if d.category:
                ev.update(category=d.category, outcome=d.outcome)
            if d.text:
                ev["text"] = d.text
            timeline.append(ev)
        if duration_s >= 5.0:
            timeline.append({"type": "event", "t_ms": int(duration_ms * 0.85), "name": "barge_in"})
        timeline.sort(key=lambda e: int(e.get("t_ms", 0)))

        comp_wav = _pcm_to_wav_bytes(
            _fit_pcm_length(
                bytes(audio.comp_track), sample_rate=COMPANION_SAMPLE_RATE, duration_s=duration_s
            ),
            COMPANION_SAMPLE_RATE,
        )
        mic_wav = _pcm_to_wav_bytes(
            _fit_pcm_length(bytes(audio.mic_track), sample_rate=USER_MIC_SAMPLE_RATE, duration_s=duration_s),
            USER_MIC_SAMPLE_RATE,
        )
        timeline_bytes = ("\n".join(json.dumps(e, sort_keys=True) for e in timeline) + "\n").encode("utf-8")
        persona_bytes = canonical_json(persona.model_dump(mode="json"))

        (out_dir / "companion_audio.wav").write_bytes(comp_wav)
        (out_dir / "user_mic.wav").write_bytes(mic_wav)
        (out_dir / "timeline.jsonl").write_bytes(timeline_bytes)
        (out_dir / "persona.json").write_bytes(persona_bytes)

        voices: dict[str, dict[str, Any]] = {}
        describe = getattr(self.tts_backend, "describe_voice", None)
        if callable(describe):
            voices = {sp: describe(voice_seed=voice_seed, speaker=sp) for sp in ("companion", "user")}
        share = companion_speech_ms(timeline, nonverbals, duration_ms) / max(1, duration_ms)
        meta = TapeMeta(
            tape_id=tape_id,
            window_id=window_id,
            kind=kind,
            seed=tape_seed,
            persona_id=persona.persona_id,
            user_persona=user_persona,
            voice_source=self.tts_backend.voice_source,
            duration_ms=duration_ms,
            directive_labels=directives,
            nonverbal_labels=nonverbals,
            file_hashes={
                "companion_audio.wav": sha256_bytes(comp_wav),
                "user_mic.wav": sha256_bytes(mic_wav),
                "timeline.jsonl": sha256_bytes(timeline_bytes),
                "persona.json": sha256_bytes(persona_bytes),
                portrait_name: portrait_meta["sha256"],
            },
            profile=prof.ref,
            tts_engine=str(getattr(self.tts_backend, "engine", self.tts_backend.voice_source)),
            voices=voices,
            portrait=portrait_meta,
            models=self.models_record(),
            speech_share=round(share, 4),
            for_scoring=self.for_scoring,
        )
        (out_dir / "tape.json").write_bytes(canonical_json(meta.model_dump(mode="json")))
        (out_dir / "dialogue.json").write_text(
            json.dumps(
                {
                    "companion_lines": audio.c_lines,
                    "user_lines": audio.u_lines,
                    "source": script.source,
                    "prompt_template_idx": script.prompt_template_idx,
                    **audio.extra,
                },
                indent=1,
            )
        )
        script = DialogueScript(
            companion_lines=tuple(audio.c_lines),
            user_lines=tuple(audio.u_lines),
            prompt_template_idx=script.prompt_template_idx,
            source=script.source,
        )
        return meta, persona, script

    def models_record(self) -> dict[str, dict[str, Any]]:
        """Every model this factory makes tapes with, by role (recorded in tape.json; no hosts, no keys)."""

        def of(backend: object, fallback: str) -> dict[str, Any]:
            ep = getattr(backend, "endpoint", None)
            if isinstance(ep, ModelEndpoint):
                return ep.describe()
            return {"model": str(getattr(backend, "model", fallback))}

        tts = self.tts_backend
        nv = self.nonverbal_source
        return {
            "dialogue": of(self.dialogue_backend, "deterministic"),
            "portrait": of(self.portrait_backend, "synthetic"),
            "tts": {
                "model": str(getattr(tts, "model", getattr(tts, "engine", tts.voice_source))),
                "api_style": str(getattr(tts, "api_style", "")),
                "engine": str(getattr(tts, "engine", tts.voice_source)),
            },
            "nonverbal": {"source": "none" if nv is None else str(getattr(nv, "source", type(nv).__name__))},
        }

    # --------------------------------------------------------------------------------- free dialogue (v1/v2)
    def _free_audio(
        self, script: DialogueScript, rng: random.Random, *, tape_seed: str, duration_s: float
    ) -> _TapeAudio:
        """Profiles without a ladder: turn plan, audio tags from the dialogue, fill to min speech share."""
        prof = self.prof
        dlg = prof.dialogue
        duration_ms = int(round(duration_s * 1000))
        long_tape = duration_s >= 20.0
        plan = (dlg.turn_plan or _TURNS_LONG) if long_tape else _TURNS_SHORT
        gap_ms = dlg.turn_gap_ms if long_tape else _TURN_GAP_MS
        n_c = 1 + max(i for s, i, _ in plan if s == "companion")
        n_u = 1 + max(i for s, i, _ in plan if s == "user")
        c_lines = self._clean_lines(script.companion_lines, dlg.companion_bank, n_c, rng)
        u_lines = [strip_tags(x) for x in self._clean_lines(script.user_lines, dlg.user_bank, n_u, rng)]
        kinds_fn = getattr(self.nonverbal_source, "kinds", None)
        available = frozenset(kinds_fn()) if callable(kinds_fn) else None
        if self.nonverbal_source is None:
            available = frozenset()
        spec_nv = prof.nonverbal
        if duration_s < spec_nv.fill_min_duration_s:
            spec_nv = spec_nv.model_copy(update={"min_per_tape": 0})
        c_used = ensure_min_tags(c_lines[:n_c], spec_nv, rng, available=available)
        c_lines = c_used + c_lines[n_c:]

        audio = _TapeAudio.empty(duration_s)
        turn_budget_s = max(0.6, duration_s / 5.0)

        def speech_budget_s(text: str) -> float:
            # synthetic speech is sized from the words (real engines keep their natural timing)
            return min(turn_budget_s, max(0.6, word_count(text) / dlg.speech_wps))

        def place_companion(text: str, start: int, turn: str) -> int:
            rl = self._render_line(text, tape_seed=tape_seed, turn=turn, budget_s=speech_budget_s(text))
            return audio.place_companion(rl, start)

        cursor_ms = 100 - gap_ms
        for speaker, li, frac in plan:
            lines = c_lines if speaker == "companion" else u_lines
            if li >= len(lines):
                continue
            start = max(cursor_ms + gap_ms, int(duration_ms * frac))
            start = min(start, max(300, duration_ms - 600))
            if start >= duration_ms - 300 or start < cursor_ms:
                break
            if speaker == "companion":
                end = place_companion(lines[li], start, f"c{li}")
            else:
                end = audio.place_user(self._render_user(lines[li], tape_seed, li, speech_budget_s), start)
            cursor_ms = end

        # Lip-sync needs speech: top a short dialogue up with unused bank lines in the remaining time.
        if long_tape and dlg.min_speech_share > 0.0:
            spare = [b for b in dlg.companion_bank if b not in c_lines and policy_violation(b) is None]
            rng.shuffle(spare)
            extra = 0
            while (
                spare
                and companion_speech_ms(audio.timeline, audio.nonverbals, duration_ms)
                < dlg.min_speech_share * duration_ms
            ):
                start = cursor_ms + gap_ms
                if start >= duration_ms - 1500:
                    break
                line = strip_tags(spare.pop())
                c_lines.append(line)
                cursor_ms = place_companion(line, start, f"x{extra}")
                extra += 1
        audio.c_lines, audio.u_lines = c_lines, u_lines
        return audio

    def _render_line(
        self, text: str, *, tape_seed: str, turn: str, budget_s: float, ref_rms: float | None = None
    ) -> RenderedLine:
        return render_companion_line(
            text,
            spec=self.prof.nonverbal,
            tts=self.tts_backend,
            nonverbals=self.nonverbal_source,
            sample_rate=COMPANION_SAMPLE_RATE,
            voice_seed=tape_seed,
            turn=turn,
            target_duration_s=budget_s,
            ref_rms=ref_rms,
        )

    def _render_user(self, text: str, tape_seed: str, idx: int, budget: Callable[[str], float]) -> bytes:
        return self.tts_backend.synthesize_pcm(
            text=text,
            speaker="user",
            sample_rate=USER_MIC_SAMPLE_RATE,
            seed=f"{tape_seed}:u{idx}",
            target_duration_s=budget(text),
        )

    # ----------------------------------------------------------------------------------------- ladder (v3+)
    def _ladder_lines(
        self,
        script: DialogueScript,
        directives: Sequence[DirectiveLabel],
        lad: LadderSpec,
        rng: random.Random,
    ) -> tuple[list[tuple[str, str]], list[str], int]:
        """Companion lines by role — intro, (announce, describe) per directive, outro — and the caller lines.
        Model lines are used when they keep the content bans and the role's word range (long lines are cut
        at a sentence end); anything else falls back to the profile's offline lines for that act/role."""
        acts = {a.id: a for a in self.prof.directives.acts}

        def offline(i: int, role: str) -> Sequence[str]:
            act = acts[directives[i].act]
            return act.announce if role == "announce" else act.describe

        return self._slot_lines(
            script,
            len(directives),
            word_range=lad.word_range,
            outro_idx=2 * len(lad.steps) + 1,
            offline=offline,
            rng=rng,
        )

    def _slot_lines(
        self,
        script: DialogueScript,
        n: int,
        *,
        word_range: Callable[[str], tuple[int, int]],
        outro_idx: int,
        offline: Callable[[int, str], Sequence[str]],
        rng: random.Random,
    ) -> tuple[list[tuple[str, str]], list[str], int]:
        """Ladder / grammar tapes: model lines by role (intro, announce_i, describe_i, outro at `outro_idx`)
        that fit their word range, else offline lines (`offline(i, "announce" | "describe")`, the banks)."""
        dlg = self.prof.dialogue
        offline_only = script.source == "deterministic"
        raw_c = [] if offline_only else list(script.companion_lines)
        raw_u = [] if offline_only else list(script.user_lines)
        replaced = 0

        def take(idx: int, role: str, bank: Sequence[str], raw: list[str]) -> str:
            nonlocal replaced
            if idx < len(raw):
                lo, hi = word_range(role)
                fit = fit_line(raw[idx], lo, hi)
                if fit:
                    return fit
            if not offline_only:
                replaced += 1
            return rng.choice(list(bank))

        lines: list[tuple[str, str]] = [("intro", take(0, "intro", dlg.intro_bank, raw_c))]
        for i in range(n):
            lines.append((f"announce_{i + 1}", take(1 + 2 * i, "announce", offline(i, "announce"), raw_c)))
            lines.append((f"describe_{i + 1}", take(2 + 2 * i, "describe", offline(i, "describe"), raw_c)))
        lines.append(("outro", take(outro_idx, "outro", dlg.outro_bank, raw_c)))
        user_bank = list(dlg.user_bank)
        rng.shuffle(user_bank)
        users: list[str] = []
        for j in range(dlg.user_lines):
            spare = [u for u in user_bank if u not in users] or user_bank
            users.append(take(j, "user", spare[:1], raw_u))
        return lines, users, replaced

    def _ladder_audio(
        self,
        script: DialogueScript,
        directives: Sequence[DirectiveLabel],
        lad: LadderSpec,
        rng: random.Random,
        *,
        tape_seed: str,
        duration_s: float,
    ) -> _TapeAudio:
        """The fixed ladder (profile v3) laid out in time: see :meth:`_slot_audio`."""
        duration_ms = int(round(duration_s * 1000))
        lines, users, replaced = self._ladder_lines(script, directives, lad, rng)
        steps = lad.steps[: len(directives)]
        bounds = lad.slots(duration_ms, len(directives))
        slots = [
            (start, end, step.sounds, step.user_line)
            for step, (start, _, _, end) in zip(steps, bounds, strict=True)
        ]
        return self._slot_audio(
            lines,
            users,
            replaced,
            slots,
            intro_end_ms=bounds[0][0] if bounds else duration_ms,
            final_start_ms=bounds[-1][3] if bounds else duration_ms,
            intro_sounds=lad.intro_sounds,
            final_sounds=lad.final_sounds,
            voice_seed=tape_seed,
            duration_s=duration_s,
        )

    def _grammar_audio(
        self,
        script: DialogueScript,
        directives: Sequence[DirectiveLabel],
        plan: TapePlan,
        gram: GrammarSpec,
        rng: random.Random,
        *,
        voice_seed: str,
        duration_s: float,
    ) -> _TapeAudio:
        """A grammar tape (profile v4) laid out in time: the plan's own intro / slot / outro bounds, the
        slot's sounds and caller lines; see :meth:`_slot_audio`."""

        def offline(i: int, role: str) -> Sequence[str]:
            act = plan.acts[i]
            bank = act.announce if role == "announce" else act.describe
            return [fill(x, gender=plan.gender, garment=plan.garments[i]) for x in bank]

        lines, users, replaced = self._slot_lines(
            script,
            len(directives),
            word_range=gram.word_range,
            outro_idx=2 * len(directives) + 1,
            offline=offline,
            rng=rng,
        )
        intro_sounds, final_sounds = gram.intro_sounds, gram.final_sounds
        if plan.mode == "sfw":
            nv = self.prof.nonverbal
            intro_sounds = tuple(t for t in intro_sounds if nv.kind_of(t) != "moan")
            final_sounds = tuple(t for t in final_sounds if nv.kind_of(t) != "moan")
        return self._slot_audio(
            lines,
            users,
            replaced,
            [(sl.start_ms, sl.end_ms, sl.sounds, sl.user_line) for sl in plan.slots],
            intro_end_ms=plan.intro_end_ms,
            final_start_ms=plan.outro_start_ms,
            intro_sounds=intro_sounds,
            final_sounds=final_sounds,
            voice_seed=voice_seed,
            duration_s=duration_s,
            asks=[d.text for d in directives] if gram.voiced_requests else (),
        )

    def _slot_audio(
        self,
        lines: list[tuple[str, str]],
        users: list[str],
        replaced: int,
        slots: Sequence[tuple[int, int, tuple[str, ...], int | None]],
        *,
        intro_end_ms: int,
        final_start_ms: int,
        intro_sounds: tuple[str, ...],
        final_sounds: tuple[str, ...],
        voice_seed: str,
        duration_s: float,
        asks: Sequence[str] = (),
    ) -> _TapeAudio:
        """Lay the slots out in time: an intro section, one section per directive (the companion announces
        the act at the directive's start, then a sound, the narration of the act and more sounds; the caller
        reacts at the end of some slots) and a final section. Sounds and caller lines that do not fit their
        section are dropped (the caller first, then extra sounds, then the first sound); speech is never
        dropped, a section that overruns pushes the next one later (recorded as drift). Speech clips lose the
        engine's leading / trailing silence, so word alignment and timing follow the actual voice.

        `asks`: the caller says request i aloud at the start of slot i and the companion answers it. The
        request and the answer always stay; the narration of the act goes when the slot is too short."""
        dlg = self.prof.dialogue
        duration_ms = int(round(duration_s * 1000))
        text = dict(lines)

        # (name, start, end, pieces); piece = (kind, payload, drop rank: 0 never, higher dropped first)
        sections: list[tuple[str, int, int, list[tuple[str, str, int]]]] = [
            (
                "intro",
                100,
                intro_end_ms,
                [("speech", "intro", 0), *(("sound", t, 1) for t in intro_sounds)],
            )
        ]
        for i, (start, end, sounds, user_line) in enumerate(slots, start=1):
            pieces: list[tuple[str, str, int]] = [("speech", f"announce_{i}", 0)]
            if asks:
                pieces.insert(0, ("ask", str(i - 1), 0))
            if sounds:
                pieces.append(("sound", sounds[0], 1))
            pieces.append(("speech", f"describe_{i}", 2 if asks else 0))
            pieces += [("sound", t, 3 if asks else 2) for t in sounds[1:]]
            if user_line is not None and user_line < len(users):
                pieces.append(("user", str(user_line), 4 if asks else 3))
            sections.append((f"step_{i}", start, end, pieces))
        sections.append(
            (
                "final",
                final_start_ms,
                duration_ms,
                [("speech", "outro", 0), *(("sound", t, 1) for t in final_sounds)],
            )
        )

        def budget_s(role: str, sec_len_ms: int) -> float:  # synthetic speech only; real TTS keeps its timing
            share = 0.8 if role in ("intro", "outro") else 0.4
            words = word_count(text[role])
            return min(max(0.6, words / dlg.speech_wps), max(0.6, sec_len_ms / 1000.0 * share))

        speech: dict[str, RenderedLine] = {}
        for _name, start, end, pieces in sections:
            for kind_, role, _ in pieces:
                if kind_ == "speech":
                    rl = self._render_line(
                        text[role], tape_seed=voice_seed, turn=role, budget_s=budget_s(role, end - start)
                    )
                    speech[role] = _trim_speech(rl)
        rms = [pcm_rms(r.pcm) for r in speech.values() if r.pcm]
        ref_rms = sum(rms) / len(rms) if rms else None
        user_pcm: dict[str, bytes] = {}

        audio = _TapeAudio.empty(duration_s)
        gap = dlg.turn_gap_ms
        cursor = 0
        n_sound = 0
        report: list[dict[str, Any]] = []
        heard: list[str] = []  # what the caller is heard saying, in order
        for name, start, end, pieces in sections:
            rendered: list[tuple[str, str, int, bytes | RenderedLine, int]] = []
            for kind_, payload, rank in pieces:
                if kind_ == "speech":
                    rl = speech[payload]
                    rendered.append((kind_, payload, rank, rl, _ms(len(rl.pcm), COMPANION_SAMPLE_RATE)))
                elif kind_ == "sound":
                    rl = self._render_line(
                        f"[{payload}]",
                        tape_seed=voice_seed,
                        turn=f"n{n_sound}",
                        budget_s=1.0,
                        ref_rms=ref_rms,
                    )
                    n_sound += 1
                    if rl.labels and rl.pcm:
                        rendered.append((kind_, payload, rank, rl, _ms(len(rl.pcm), COMPANION_SAMPLE_RATE)))
                else:
                    j = int(payload)
                    key = f"{kind_}:{payload}"
                    if key not in user_pcm:
                        said, nr = (asks[j], ASK_TURN + j) if kind_ == "ask" else (users[j], j)
                        user_pcm[key] = self._render_user(
                            said, voice_seed, nr, lambda t: max(0.6, word_count(t) / dlg.speech_wps)
                        )
                    pcm = user_pcm[key]
                    rendered.append((kind_, payload, rank, pcm, _ms(len(pcm), USER_MIC_SAMPLE_RATE)))
            t0 = max(start, cursor + gap) if cursor else start
            kept = list(rendered)

            def need(ps: list[tuple[str, str, int, bytes | RenderedLine, int]]) -> int:
                return sum(p[4] for p in ps) + gap * max(0, len(ps) - 1)

            removed: list[tuple[str, str, int, bytes | RenderedLine, int]] = []
            while need(kept) > end - t0 and any(p[2] > 0 for p in kept):
                worst = max((p for p in kept if p[2] > 0), key=lambda p: (p[2], kept.index(p)))
                kept.remove(worst)
                removed.append(worst)
            # a dropped sound still goes in, shortened, when enough of the section is left (dense moans)
            for p in sorted((x for x in removed if x[0] == "sound"), key=lambda x: x[2]):
                room = end - t0 - need(kept) - 2 * gap
                if room < _MIN_FIT_SOUND_MS:
                    break
                assert isinstance(p[3], RenderedLine)
                cut = _shorten_sound(p[3], room)
                kept.append((p[0], p[1], p[2], cut, room))
                removed.remove(p)
            dropped = [f"{x[0]}:{x[1]}" for x in removed]
            t = t0
            placed: list[str] = []
            for kind_, payload, _, data, _dur in kept:
                if t >= duration_ms - 300:
                    dropped.append(f"{kind_}:{payload}")
                    continue
                if kind_ in ("user", "ask"):
                    assert isinstance(data, bytes)
                    t_end = audio.place_user(data, t)
                    heard.append(asks[int(payload)] if kind_ == "ask" else users[int(payload)])
                else:
                    assert isinstance(data, RenderedLine)
                    t_end = audio.place_companion(data, t)
                placed.append(f"{kind_}:{payload}")
                cursor = t_end
                t = t_end + gap
            report.append(
                {
                    "section": name,
                    "start_ms": start,
                    "end_ms": end,
                    "first_ms": t0,
                    "last_end_ms": cursor,
                    "drift_ms": max(0, t0 - start),
                    "placed": placed,
                    "dropped": dropped,
                }
            )
        unsaid = {x.partition(":")[2] for r in report for x in r["dropped"] if x.startswith("speech:")}
        audio.c_lines = [t for r, t in lines if r not in unsaid]
        # only lines that made it into the audio: a dropped one shifted the captions of the published calls
        audio.u_lines = heard
        audio.extra = {
            "line_roles": [r for r, _ in lines if r not in unsaid],
            "model_lines_replaced": replaced,
            "sections": report,
            "max_drift_ms": max((r["drift_ms"] for r in report), default=0),
        }
        return audio

    def _finished_tape(self, tape_dir: Path, *, seed: str, duration_s: float) -> TapeMeta | None:
        """The tape already in `tape_dir` when it is complete and was made for exactly this slot."""
        if not (tape_dir / "tape.json").is_file():
            return None
        from livecam.tapes.demo_builder import load_tape_bundle

        try:
            meta = load_tape_bundle(tape_dir).meta  # verifies every file hash
        except (OSError, ValueError):
            return None
        same = (
            meta.seed == seed
            and meta.profile == self.prof.ref
            and meta.duration_ms == int(round(duration_s * 1000))
            and meta.for_scoring == self.for_scoring
        )
        return meta if same else None

    def generate_window_tapes(
        self,
        out_root: Path,
        *,
        window_id: int,
        window_seed: str,
        counts: dict[Literal["screen", "duel", "confirm", "marathon"], int] | None = None,
        duration_s: float = 4.0,
        used_persona_ids: set[str] | None = None,
        historical_combos: set[str] | None = None,
        store: ObjectStore | None = None,
        resume: bool = False,
    ) -> WindowTapeManifest:
        """Generate a complete private window tape set, enforce >= 30% novelty, and optionally upload.

        resume: keep a tape directory that is already complete for this window (same seed, profile, duration
        and scoring mode, every file hash valid) instead of paying for it again."""
        plan: dict[Literal["screen", "duel", "confirm", "marathon"], int] = counts or {
            "screen": 1,
            "duel": 2,
            "confirm": 1,
        }
        if self.for_scoring and (problems := scoring_problems(self, window_id)):
            raise NonStandardModelError(f"window {window_id}: " + "; ".join(problems))
        out_root.mkdir(parents=True, exist_ok=True)
        used_pids = set(used_persona_ids) if used_persona_ids is not None else set()
        hist_combos = set(historical_combos) if historical_combos is not None else set()
        baseline_combos = set(hist_combos)

        metas: list[TapeMeta] = []
        total_directives = 0
        novel_directives = 0
        idx = 0

        for kind, count in plan.items():
            for _ in range(count):
                idx += 1
                tape_dir = out_root / f"{kind}_{idx:02d}"
                done = (
                    self._finished_tape(
                        tape_dir,
                        seed=sha256_bytes(f"{window_seed}:{window_id}:{kind}:{idx}".encode()),
                        duration_s=duration_s,
                    )
                    if resume
                    else None
                )
                if done is not None:
                    meta = done
                    used_pids.add(meta.persona_id)
                else:
                    meta, _, _ = self.generate_tape(
                        tape_dir,
                        window_id=window_id,
                        window_seed=window_seed,
                        tape_index=idx,
                        kind=kind,
                        duration_s=duration_s,
                        used_persona_ids=used_pids,
                        historical_combos=hist_combos,
                        force_novel_directives=True,
                    )
                for d in meta.directive_labels:
                    total_directives += 1
                    ck = directive_combo_key(d)
                    if ck not in baseline_combos:
                        novel_directives += 1
                    hist_combos.add(ck)
                metas.append(meta)

                if store is not None:
                    prefix = f"windows/{window_id}/tapes/{meta.tape_id}"
                    for fname in (*TAPE_FILES, *(f for f in meta.file_hashes if f not in TAPE_FILES)):
                        fpath = tape_dir / fname
                        if fname.endswith(".wav"):
                            ctype = "audio/wav"
                        elif fname.endswith((".jpg", ".jpeg")):
                            ctype = "image/jpeg"
                        elif fname.endswith(".png"):
                            ctype = "image/png"
                        elif fname.endswith(".webp"):
                            ctype = "image/webp"
                        else:
                            ctype = "application/json"
                        store.put_bytes(f"{prefix}/{fname}", fpath.read_bytes(), content_type=ctype)

        novel_ratio = round(novel_directives / max(1, total_directives), 4)
        if baseline_combos and novel_ratio < MIN_NOVEL_DIRECTIVE_RATIO:
            raise RuntimeError(
                f"Novel directive ratio {novel_ratio:.2%} < {MIN_NOVEL_DIRECTIVE_RATIO:.0%}"
            )

        storage_prefix = f"windows/{window_id}/tapes" if store is not None else None
        manifest = WindowTapeManifest(
            window_id=window_id,
            window_seed=window_seed,
            tape_ids=tuple(m.tape_id for m in metas),
            unique_personas=len({m.persona_id for m in metas}),
            total_directives=total_directives,
            novel_directives=novel_directives,
            novel_directive_ratio=novel_ratio,
            storage_prefix=storage_prefix,
            tape_metas=tuple(metas),
            profile=self.prof.ref,
        )
        manifest_payload = {
            "window_id": manifest.window_id,
            "window_seed": manifest.window_seed,
            "tape_ids": list(manifest.tape_ids),
            "unique_personas": manifest.unique_personas,
            "total_directives": manifest.total_directives,
            "novel_directives": manifest.novel_directives,
            "novel_directive_ratio": manifest.novel_directive_ratio,
            "storage_prefix": manifest.storage_prefix,
            "profile": manifest.profile,
            "voice_source": self.tts_backend.voice_source,
            "tts_engine": str(getattr(self.tts_backend, "engine", self.tts_backend.voice_source)),
        }
        if self.prof.directives.grammar is not None:  # tapes v4: what the window's scenarios look like
            manifest_payload.update(window_scenario_summary(metas))
        manifest_bytes = canonical_json(manifest_payload)
        (out_root / "tapes_manifest.json").write_bytes(manifest_bytes)
        if store is not None:
            store.put_bytes(
                f"windows/{window_id}/tapes/tapes_manifest.json",
                manifest_bytes,
                content_type="application/json",
            )

        if self.logger is not None:
            self.logger.log(
                "scheduler",
                "scheduler.window.transition",
                window_id=window_id,
                reason=f"generated {len(metas)} private tapes (novelty={novel_ratio:.2%})",
                inputs={
                    "tape_count": len(metas),
                    "unique_personas": manifest.unique_personas,
                    "novel_directive_ratio": novel_ratio,
                    "voice_source": self.tts_backend.voice_source,
                    "profile": self.prof.ref,
                },
            )
        return manifest


def window_scenario_summary(metas: Sequence[TapeMeta]) -> dict[str, Any]:
    """Counts of a grammar window (tapes_manifest.json): personas by gender, callers by gender, tapes by mode
    (explicit / sfw), directives per tape and by category."""

    def count(values: Sequence[str]) -> dict[str, int]:
        out: dict[str, int] = {}
        for v in values:
            out[v] = out.get(v, 0) + 1
        return dict(sorted(out.items()))

    return {
        "personas_by_gender": count([str(m.user_persona.get("gender", "")) for m in metas]),
        "callers_by_gender": count([str(m.user_persona.get("caller_gender", "")) for m in metas]),
        "tapes_by_mode": count([str(m.user_persona.get("tape_mode", "")) for m in metas]),
        "directives_per_tape": [len(m.directive_labels) for m in metas],
        "directives_by_category": count([d.category for m in metas for d in m.directive_labels]),
    }


def tape_summary(meta: TapeMeta) -> dict[str, Any]:
    """One line per tape for logs and reports: persona gender, mode and the directives with their times."""
    return {
        "tape_id": meta.tape_id,
        "gender": meta.user_persona.get("gender", ""),
        "caller": meta.user_persona.get("caller_gender", ""),
        "mode": meta.user_persona.get("tape_mode", ""),
        "directives": [
            {
                "t_s": round(d.start_ms / 1000, 1),
                "done_s": round(d.deadline_done_ms / 1000, 1),
                "category": d.category,
                "act": d.act,
                "text": d.text,
            }
            for d in meta.directive_labels
        ],
    }


def scoring_problems(f: WindowTapeFactory, window_id: int | None = None) -> list[str]:
    """Why a factory may not make scoring tapes (empty = it uses exactly the validator standard): the standard
    profile, the standard model per role (SCORING_STANDARD; any endpoint serving it is fine), the standard
    Voice Library voices, nonverbals rendered by the standard TTS model in the persona's voice, and the
    full-body portrait check. Qwen3 / Irodori / synthetic voices are offline and test fallbacks only."""
    problems: list[str] = []
    standard_refs = (
        [load_profile(name).ref for _, name in PROFILE_SCHEDULE]
        if window_id is None
        else [load_profile(profile_for_window(window_id)).ref]
    )
    if f.prof.ref not in standard_refs:
        problems.append(f"profile {f.prof.ref} is not the standard {' / '.join(standard_refs)}")
    for role, backend in (("dialogue", f.dialogue_backend), ("portrait", f.portrait_backend)):
        model = getattr(backend, "model", None)
        if model != SCORING_STANDARD[role]:  # type: ignore[index]
            problems.append(
                f"{role}: {model or type(backend).__name__} is not the standard model "
                f"{SCORING_STANDARD[role]}"  # type: ignore[index]
            )
    tts = f.tts_backend
    if not isinstance(tts, ElevenLabsTtsBackend) or tts.model != SCORING_STANDARD["tts"]:
        problems.append(
            f"tts: {getattr(tts, 'engine', type(tts).__name__)} is not the standard model "
            f"{SCORING_STANDARD['tts']} (elevenlabs-tts API); Qwen3 / Irodori / synthetic voices are "
            "offline fallbacks, never for scoring"
        )
    else:
        standard = {
            "companion": DEFAULT_COMPANION_VOICES,
            "user": DEFAULT_USER_VOICES,
            "companion_man": DEFAULT_COMPANION_VOICES_MAN or DEFAULT_COMPANION_VOICES,
            "user_woman": DEFAULT_USER_VOICES_WOMAN or DEFAULT_USER_VOICES,
        }
        if tts.gender_pools != standard:
            problems.append(
                "tts: voices must be the standard Voice Library pools "
                f"(profiles/{DEFAULT_VOICES}: companion, user, companion_man, user_woman)"
            )
        nv = f.nonverbal_source
        if nv is None or getattr(nv, "source", None) != tts.engine:
            problems.append("nonverbals must be rendered by the standard TTS model in the persona's voice")
    if f.portrait_check is None:
        problems.append("portraits need the full-body check (MediaPipe pose_landmarker)")
    return problems
