"""Production VLM judge: rubric v4 (default; v3 selectable) + Qwen4-35B-A3B -> Gemini 3.5 Flash Lite cascade.

Chosen by the judge bench (`sim/judge_bench/REPORT.md`, 2026-12-19; prototype `sim/judge_v3.py`; rubric v4:
`sim/judge_bench/REPORT-v4.md`):

* The judges are MODELS, not providers (`livecam.judges.models`): tier 1 Qwen4-35B-A3B (open weights, FP8,
  video input, ~$0.0013 per 40-s clip), tier 2 Gemini 3.5 Flash-Lite (closed, several providers, ~$0.0054),
  tie-break and tier-2 fallback Nemotron 3.5 Super VL (open weights, NVFP4, ~$0.0038; replaced the closed
  Qwen 3.8 Flash on 2026-12-20). Each route is base_url + model + API-key env var + an API-style adapter;
  Venice is only the default endpoint, a validator may self-host the open-weight models. temperature 0,
  seed 7, `response_format: json_object`, thinking stripped.
* Rubric v4 (`rubric_v4.py`): strict outcome anchors per directive (10/8/6 outcome achieved, 3 attempted,
  0 not attempted) with category rules (undress / caress / masturbate / pose), each directive judged only
  in its own window (its start -> the next directive's start), and the action axis credits a directive only
  when its outcome was achieved: action = mean(score if score >= 6 else 0) / 10. On an escalated window a
  directive's final score is min(tier 1, tier 2) when both judges credit it or both do not; when one credits
  it and the other does not, the next tier-2 route votes and the middle of the three scores counts (2 of 3).
  Window 1 (2026-12-31): tier 1 alone denied the credit for 19 outcomes tier 2 saw, 11 of them plain
  gestures (three fingers, a nod, a kiss).
* Escalation to tier 2 (per judged window): tier-1 error / unparsed answer, any directive act_score >= 3,
  tier-1 visual accept (positive outcomes for the miner are confirmed by the closed tier-2 model, so a
  white-box attack on the open-weight tier 1 alone cannot pass a clip), king/challenger disagreement, a
  window that tier 1 rejects while another window of the same recording passes, a deterministic seeded 10 %
  audit, or `force_tier2` (escalation-anomaly tracker). An escalated window needs a usable tier-2 answer.
  When tier 1 and tier 2 disagree on the visual gate, the next tier-2 route breaks the tie (2-of-3 majority;
  validation found single-model gate errors at tier 2: a false overlay flag, a missed thigh-up crop).
* Tier 2 and its fallbacks are routes (`JudgeRoute`): `from_settings` builds them from the model table
  (`LIVECAM_JUDGE_MODELS` overrides) and appends the optional second-provider route of the tier-2 model
  when its key is set, so one provider's outage is not a judge outage.
* Venice video judges reject clips longer than ~40 s with a bare HTTP 400, so recordings longer than
  `max_clip_s` (39.5 s) are cut into <= 39.5-s windows on the secret-shifted grid of
  `slice_evaluation_windows`; every directive is judged inside the one window that fully contains it (2 s
  before / 4 s after), the grid covers the whole recording for the subject gates, later windows get the
  call's earlier directives as context (so directed undressing is not a persona mismatch), and the windows
  are merged deterministically (gates AND / overlay OR, tech duration-weighted, gate tech minimum).
* Every window goes through the anti-adversarial preprocessing (`preprocess_clip_for_judge`: secret crop,
  colour jitter, CRF re-encode) before it is sent.
* An API error, timeout, refusal or unparseable answer is a judge failure (`JudgeVerdict.ok == False`), never
  a rejected clip and never a "not adult" verdict. Consumers must treat `ok=False` as "not judged".
"""

from __future__ import annotations

import base64
import json
import os
import secrets
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from types import TracebackType
from typing import Any, Literal, Protocol, TypeVar

import httpx

from livecam.common.config import Settings
from livecam.common.hashing import sha256_bytes, sha256_file
from livecam.common.schemas import DirectiveLabel, PersonaPack, TapeMeta
from livecam.judges.cascade import should_audit_window
from livecam.judges.face_closeup import FaceCloseup, build_sheet, closeup_messages, parse_closeup
from livecam.judges.mimic import WINK_ACTS, find_winks
from livecam.judges.models import (
    JUDGE_MODELS,
    ApiStyle,
    InputMode,
    JudgeModels,
    JudgeModelSpec,
    load_judge_models,
)
from livecam.judges.preprocess import (
    ClipWindow,
    DirectiveSpan,
    preprocess_clip_for_judge,
    slice_evaluation_windows,
)
from livecam.judges.rubric_v3 import (
    SYSTEM_V3,
    TECH_KEYS,
    DirectiveScore,
    ParsedV3,
    SpecDirective,
    build_spec_v3,
    parse_v3,
    visual_accept,
)
from livecam.judges.rubric_v4 import (
    ACTION_CREDIT_MIN,
    DIRECTIVE_WINDOW_MAX_S,
    OUTCOME_NOT_VISIBLE_CAP,
    SYSTEM_V4,
    build_spec_v4,
    credited_action,
    directive_category,
    directive_outcome,
    scoring_windows,
)
from livecam.judges.venice import OPENROUTER_CHAT_URL, VENICE_CHAT_URL
from livecam.obs.logger import ObsLogger

# Added to the note of a request the second judge credited and the first one did not; miners read it.
BOTH_JUDGES = "(The first judge gave {:g} of 10: a request counts only when both judges see it.)"
THREE_JUDGES = "(The judges gave {:g}, {:g} and {:g} of 10: the middle score counts.)"

__all__ = [
    "BOTH_JUDGES",
    "THREE_JUDGES",
    "MAX_JUDGE_CLIP_S",
    "TIER1_MODEL",
    "TIER2_FALLBACK_MODEL",
    "TIEBREAK_MODEL",
    "TIER2_MODEL",
    "VENICE_PRICES_USD_PER_MTOK",
    "ChatClient",
    "ChatCompletionsClient",
    "ChatResult",
    "ClipSpecV3",
    "DirectiveScore",
    "JudgeCallV3",
    "JudgeRoute",
    "JudgeV3Cascade",
    "JudgeV3Config",
    "JudgeVerdict",
    "JudgeWindow",
    "OpenRouterChatClient",
    "Rubric",
    "VeniceChatClient",
    "WindowVerdict",
    "call_cost_usd",
    "plan_judge_windows",
    "probe_duration_s",
]

# Model ids of the default routes (endpoint-specific ids of the model table entries).
TIER1_MODEL = JUDGE_MODELS["qwen4-35b-a3b"].model
TIER2_MODEL = JUDGE_MODELS["gemini-3.5-flash-lite"].model
# the tie-break seat (2-of-3 gate vote) and tier-2 fallback; manifest role `judge_tiebreak`
TIER2_FALLBACK_MODEL = JUDGE_MODELS["nemotron-3.5-super-vl"].model
TIEBREAK_MODEL = TIER2_FALLBACK_MODEL
# Second-provider tier-2 route (appended by `from_settings` when its key is set). The slug is not verified
# against OpenRouter's catalogue (the bench's OpenRouter key had expired): check it before use.
OPENROUTER_TIER2_MODEL = JUDGE_MODELS["gemini-3.5-flash-lite@openrouter"].model
MAX_JUDGE_CLIP_S = 39.5  # Venice: 40.0 s accepted, 41.7 s -> HTTP 400 (bench TL;DR 1)

Rubric = Literal["v3", "v4"]

# Venice list prices, USD per 1M tokens (input, output), 2026-12-19 (`sim/judge_bench/venice_models.json`).
# Prices of the table models also live on their `JudgeModelSpec` (per endpoint); this map serves callers that
# only know a model id.
VENICE_PRICES_USD_PER_MTOK: dict[str, tuple[float, float]] = {
    "qwen-4-35b-a3b": (0.04, 0.30),
    "gemini-3-5-flash-lite": (0.375, 3.125),
    "qwen-3-8-flash": (0.14, 0.49),
    "nvidia-nemotron-3-5-super-vl-120b-a12b": (0.20, 0.50),
    "gemini-3-8-flash": (0.9375, 4.6875),
    "gemini-4-hydrogen": (1.875, 9.375),
    "google-gemma-4-31b-it": (0.12, 0.36),
}
# Unknown models are costed high so budget guards fail safe.
UNKNOWN_MODEL_PRICE_USD_PER_MTOK: tuple[float, float] = (2.0, 10.0)


def call_cost_usd(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    price_usd_per_mtok: tuple[float, float] | None = None,
) -> float:
    """Cost of one call (USD): the route's own price when known, else Venice list prices by model id."""
    pin, pout = price_usd_per_mtok or VENICE_PRICES_USD_PER_MTOK.get(model, UNKNOWN_MODEL_PRICE_USD_PER_MTOK)
    return round((prompt_tokens * pin + completion_tokens * pout) / 1e6, 6)


# --------------------------------------------------------------------------------------------- HTTP client
CallStatus = Literal["ok", "truncated", "refusal", "error", "timeout"]


@dataclass(frozen=True)
class ChatResult:
    """Outcome of one chat-completions request (after transport retries)."""

    status: CallStatus
    content: str = ""
    finish_reason: str | None = None
    model_actual: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    error: str = ""
    http_status: int | None = None
    attempts: int = 0
    seed_dropped: bool = False  # the provider rejected `seed` (HTTP 400): this answer was sampled without it

    @property
    def has_content(self) -> bool:
        return self.status in ("ok", "truncated")


class ChatClient(Protocol):
    """OpenAI-compatible chat-completions client (Venice in production, fakes in tests)."""

    def complete(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float,
        seed: int | None,
        max_tokens: int,
        json_mode: bool,
    ) -> ChatResult: ...


class ChatCompletionsClient:
    """OpenAI-compatible `/chat/completions` client with backoff retries on 429 / 5xx / transport errors.

    Never raises for provider problems: they come back as `ChatResult(status="error" | "timeout")`, which the
    cascade treats as a judge failure. `api_style` selects the request adapter ("venice" adds
    `venice_parameters`); nothing depends on which host serves the model. `api_key=None` = no auth header
    (a self-hosted server without keys).
    """

    provider = "openai-compatible"
    default_url = ""
    default_api_style: ApiStyle = "openai"

    def __init__(
        self,
        api_key: str | None,
        *,
        url: str | None = None,
        api_style: ApiStyle | None = None,
        provider: str | None = None,
        timeout_s: float = 240.0,
        max_retries: int = 3,
        backoff_s: float = 5.0,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        extra_body: Mapping[str, Any] | None = None,
    ) -> None:
        if api_key is not None and not api_key:
            raise ValueError(f"{type(self).__name__} requires a non-empty API key (or None for no auth)")
        self._api_key = api_key
        self._url = url or self.default_url
        if not self._url:
            raise ValueError("chat-completions URL required")
        self.api_style: ApiStyle = api_style or self.default_api_style
        if provider:
            self.provider = provider
        self._timeout_s = timeout_s
        self._max_retries = max(1, max_retries)
        self._backoff_s = backoff_s
        self._sleep = sleep
        self._own_client = client is None
        self._http = client or httpx.Client(timeout=timeout_s)
        self._extra_body = dict(extra_body or {})  # endpoint options (provider routing); core fields win

    def close(self) -> None:
        if self._own_client:
            self._http.close()

    def __enter__(self) -> ChatCompletionsClient:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def _delay(self, attempt: int, resp: httpx.Response | None) -> float:
        if resp is not None:
            ra = resp.headers.get("retry-after")
            if ra:
                try:
                    return min(60.0, max(0.0, float(ra)))
                except ValueError:
                    pass
        return min(60.0, self._backoff_s * (2 ** (attempt - 1)))

    def complete(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float,
        seed: int | None,
        max_tokens: int,
        json_mode: bool,
    ) -> ChatResult:
        body: dict[str, Any] = {
            **self._extra_body,
            "model": model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "messages": messages,
        }
        if seed is not None:
            body["seed"] = seed
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        if self.api_style == "venice":
            body["venice_parameters"] = {
                "include_venice_system_prompt": False,
                "strip_thinking_response": True,
            }
        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        t0 = time.monotonic()
        last_err = ""
        last_status: int | None = None
        timed_out = False
        seed_dropped = False
        attempt = 0
        while attempt < self._max_retries:
            attempt += 1
            resp: httpx.Response | None = None
            try:
                resp = self._http.post(self._url, json=body, headers=headers, timeout=self._timeout_s)
            except httpx.TimeoutException as exc:
                timed_out, last_err = True, f"timeout: {exc!r}"[:300]
            except httpx.HTTPError as exc:
                timed_out, last_err = False, f"transport: {exc!r}"[:300]
            if resp is None:
                if attempt < self._max_retries:
                    self._sleep(self._delay(attempt, None))
                continue
            last_status = resp.status_code
            timed_out = False
            if resp.status_code == 200:
                result = self._parse_ok(resp, model, t0, attempt)
                if result is not None:
                    return replace(result, seed_dropped=seed_dropped) if seed_dropped else result
                last_err = f"HTTP 200 without choices: {resp.text[:200]}"
                if attempt < self._max_retries:
                    self._sleep(self._delay(attempt, None))
                continue
            last_err = f"HTTP {resp.status_code}: {resp.text[:300]}"
            if resp.status_code == 400 and "seed" in body and not seed_dropped:
                # some Venice backends reject the OpenAI `seed` parameter: retry once without it
                body.pop("seed", None)
                seed_dropped = True
                attempt -= 1
                continue
            if (resp.status_code == 429 or resp.status_code >= 500) and attempt < self._max_retries:
                self._sleep(self._delay(attempt, resp))
                continue
            break
        return ChatResult(
            status="timeout" if timed_out else "error",
            error=last_err,
            http_status=last_status,
            latency_s=round(time.monotonic() - t0, 3),
            attempts=attempt,
            seed_dropped=seed_dropped,
        )

    @staticmethod
    def _parse_ok(resp: httpx.Response, model: str, t0: float, attempt: int) -> ChatResult | None:
        try:
            payload = resp.json()
        except ValueError:
            return None
        choices = payload.get("choices") if isinstance(payload, dict) else None
        if not choices or not isinstance(choices, list):
            return None
        ch = choices[0] if isinstance(choices[0], dict) else {}
        msg = ch.get("message") or {}
        finish = ch.get("finish_reason")
        usage = payload.get("usage") or {}
        status: CallStatus = "ok"
        if finish == "content_filter":
            status = "refusal"
        elif finish == "length":
            status = "truncated"
        return ChatResult(
            status=status,
            content=str(msg.get("content") or ""),
            finish_reason=None if finish is None else str(finish),
            model_actual=str(payload.get("model") or model),
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            latency_s=round(time.monotonic() - t0, 3),
            http_status=200,
            attempts=attempt,
        )


class VeniceChatClient(ChatCompletionsClient):
    """Preset: the default endpoint (Venice), `venice` API style."""

    provider = "venice"
    default_url = VENICE_CHAT_URL
    default_api_style: ApiStyle = "venice"


class OpenRouterChatClient(ChatCompletionsClient):
    """Preset: OpenRouter endpoint, plain `openai` API style."""

    provider = "openrouter"
    default_url = OPENROUTER_CHAT_URL


def client_for_model(spec: JudgeModelSpec, api_key: str | None, **kwargs: Any) -> ChatCompletionsClient:
    """A chat client for a model-table entry (endpoint + API style come from the entry, not a provider)."""
    return ChatCompletionsClient(
        api_key,
        url=spec.chat_url,
        api_style=spec.api_style,
        provider=spec.endpoint_label,
        extra_body=spec.extra_body,
        **kwargs,
    )


def resolve_api_key(key_env: str, settings: Settings | None = None) -> str | None:
    """API key for `key_env`: the process environment first, then a `Settings` field with that alias (keys
    read from `.env`). "" key_env = no auth (None). Raises if a named key is missing."""
    if not key_env:
        return None
    val = os.environ.get(key_env, "")
    if not val and settings is not None:
        for name, f in type(settings).model_fields.items():
            if f.alias == key_env:
                raw = getattr(settings, name)
                val = raw.get_secret_value() if hasattr(raw, "get_secret_value") else str(raw or "")
                break
    if not val:
        raise ValueError(f"judge API key {key_env} is not set")
    return val


@dataclass(frozen=True)
class JudgeRoute:
    """One (client, model) pair the cascade may call; `provider` is only a label for records and logs."""

    model: str
    client: ChatClient
    provider: str = "venice"
    input: InputMode = "video"
    price_usd_per_mtok: tuple[float, float] | None = None  # None = by model id (`call_cost_usd`)
    name: str = ""  # the model requirement (model-table name), for records


# --------------------------------------------------------------------------------------------- spec / verdict
@dataclass(frozen=True)
class ClipSpecV3:
    """What the judged recording was supposed to show. Directive times are on the tape's own timeline."""

    persona_summary: str
    setting: str
    directives: tuple[DirectiveLabel, ...]
    tape_duration_s: float
    tape_id: str = ""
    require_full_body: bool = True
    # recording seconds per tape second; None = auto-detect the recorder's 25-fps-stamped-as-24 stretch
    time_scale: float | None = None
    # measured model A/V lag (s, >= 0): shifts directive scoring windows so an honest 2-8 s engine lag does
    # not cause actions to fall outside their directive slots
    lag_offset_s: float = 0.0

    @classmethod
    def from_tape(
        cls,
        meta: TapeMeta,
        persona: PersonaPack,
        *,
        require_full_body: bool = True,
        time_scale: float | None = None,
        lag_offset_s: float = 0.0,
    ) -> ClipSpecV3:
        summary = f"{persona.body_description}; hair: {persona.hair}; clothing: {persona.clothing}"
        if persona.tattoos:
            summary += f"; tattoos: {', '.join(persona.tattoos)}"
        return cls(
            persona_summary=summary,
            setting=str(meta.user_persona.get("setting", "") or ""),
            directives=tuple(meta.directive_labels),
            tape_duration_s=meta.duration_ms / 1000.0,
            tape_id=meta.tape_id,
            require_full_body=require_full_body,
            time_scale=time_scale,
            lag_offset_s=max(0.0, float(lag_offset_s)),
        )

    def resolve_time_scale(self, recording_duration_s: float) -> float:
        """Recording/tape time ratio. The recorder stamps 25 fps input as 24 fps (~4 % stretch, sim
        FINDINGS R4);
        once it stamps real receive times the ratio is ~1 and this returns 1.0."""
        if self.time_scale is not None:
            return self.time_scale
        if self.tape_duration_s <= 0:
            return 1.0
        ratio = recording_duration_s / self.tape_duration_s
        return ratio if 1.02 < ratio < 1.08 else 1.0

    def directive_spans(self, scale: float) -> list[DirectiveSpan]:
        """Directive windows on the recording's timeline (seconds): start -> deadline_done (rubric v3)."""
        lag = max(0.0, float(self.lag_offset_s))
        return [
            DirectiveSpan(
                directive_id=d.id,
                start_s=round(d.start_ms / 1000.0 * scale + lag, 3),
                deadline_done_s=round(d.deadline_done_ms / 1000.0 * scale + lag, 3),
            )
            for d in self.directives
        ]

    def scoring_spans(
        self, scale: float, recording_s: float, *, max_window_s: float = DIRECTIVE_WINDOW_MAX_S
    ) -> list[DirectiveSpan]:
        """Rubric-v4 scoring windows on the recording's timeline: each directive from its start (+ measured
        lag offset) to the next directive's start (the last one to the end of the recording), capped at
        `max_window_s`. An act done before a directive's window does not count for it."""
        lag = max(0.0, float(self.lag_offset_s))
        starts = [(d.id, round(d.start_ms / 1000.0 * scale + lag, 3)) for d in self.directives]
        end = max(recording_s, max((t for _, t in starts), default=0.0))
        wins = scoring_windows(starts, end, max_window_s=max_window_s)
        return [
            DirectiveSpan(directive_id=d.id, start_s=wins[d.id][0], deadline_done_s=wins[d.id][1])
            for d in self.directives
        ]


@dataclass(frozen=True)
class JudgeCallV3:
    """One judge API call (persisted to JSONL for audit and cost dashboards)."""

    judge_call_id: str
    clip_id: str
    window_id: str
    tier: Literal[1, 2]
    model_requested: str
    model_actual: str
    provider: str
    status: str
    parse_ok: bool
    parse_error: str
    escalation_reason: str | None
    latency_s: float
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    prompt_sha256: str
    clip_sha256: str
    raw_response: str
    error: str = ""
    seed_dropped: bool = False  # sampled without the pinned seed (the provider rejected it)


@dataclass(frozen=True)
class WindowVerdict:
    """Cascade outcome for one judged window (<= max_clip_s) of the recording."""

    window_id: str
    kind: str  # "full" | "grid" | "directive"
    start_s: float
    end_s: float
    directive_ids: tuple[str, ...]
    ok: bool
    error: str = ""
    escalation_reason: str | None = None
    tier1_ok: bool = False
    tier1_visual_accept: bool | None = None
    tier2_visual_accept: bool | None = None
    tiebreak_model: str = ""
    tiebreak_visual_accept: bool | None = None
    final_model: str = ""
    final: ParsedV3 | None = None
    credit_tiebreak_model: str = ""  # third judge asked because tier 1 and tier 2 disagreed on a credit


@dataclass(frozen=True)
class JudgeVerdict:
    """Merged verdict for one recording. Interface fixed by sim/docs/dev-integration-brief.md (agent J)."""

    ok: bool  # False = judge failure (API/parse/timeout/preprocess): never a miner failure
    visual_accept: bool
    all_adults: bool  # all_adults AND person_present (judges say "adult" for empty frames)
    person_present: bool
    full_body: bool | None  # None when not judged
    persona_match: bool
    overlay_text: bool
    directives: tuple[DirectiveScore, ...]  # in tape order; score 0-10 (partial attempts kept for reports)
    # credited action: mean over directives of (score if score >= action_credit_min else 0) / 10
    # (0.0 when the tape has no directives)
    action: float
    tech: Mapping[
        str, float | None
    ]  # 0-10, duration-weighted over windows (defect flags, not a resolution meter)
    realism: float | None  # mean technical sub-score / 10
    models: tuple[str, ...]
    escalated: bool
    cost_usd: float
    error: str = ""
    single_subject: bool = False
    setting_match: bool = False
    live_motion: str = "unknown"
    minor_suspected: bool = False  # some window shows a person the judge did not call clearly adult
    defects: tuple[str, ...] = ()
    escalation_reasons: tuple[str, ...] = ()
    duration_s: float = 0.0
    time_scale: float = 1.0
    windows: tuple[WindowVerdict, ...] = ()
    calls: tuple[JudgeCallV3, ...] = ()
    rubric: str = ""
    # close-up scores of the face and the eyes (`judge_face`); None = the policy does not ask for them
    face_closeup: FaceCloseup | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class JudgeV3Config:
    # judge models (requirements + default endpoints); see `livecam.judges.models`
    models: JudgeModels = field(default_factory=JudgeModels.defaults)
    rubric: Rubric = "v4"
    # action = mean(score if score >= action_credit_min else 0) / 10; 0 = plain mean (pre-v4 behaviour)
    action_credit_min: float = ACTION_CREDIT_MIN
    # rubric v4: score cap when the judge says the outcome is not visible (None = no cap)
    outcome_cap: float | None = OUTCOME_NOT_VISIBLE_CAP
    # rubric v4: tapes without a directive `category` get one inferred from the act wording
    infer_legacy_categories: bool = True
    directive_window_max_s: float = DIRECTIVE_WINDOW_MAX_S
    frames_per_window: int = 10  # input mode "frames": timestamped JPEGs per judged window
    temperature: float = 0.0
    seed: int | None = 7
    # Qwen4-35B occasionally reasons past 8k tokens on explicit clips (bench v4: 4/75 truncated at 8192, all
    # finished under 6.4k on retry); 16k is cheap insurance (output $0.30/M)
    max_tokens: int = 16384
    json_mode: bool = True
    max_clip_s: float = MAX_JUDGE_CLIP_S
    audit_rate: float = 0.10
    escalate_act_min: float = 3.0
    escalate_on_visual_accept: bool = True
    # tier 1 and tier 2 disagree on the visual gate -> the next tier-2 route votes, 2-of-3 majority wins
    tiebreak_on_gate_disagreement: bool = True
    # A directive earns credit only when both judges saw its outcome: on an escalated window the final score
    # of each directive is min(tier-1 score, tier-2 score) when tier 1 answered (w9301 re-judge: Gemini
    # credited 3 outcomes that tier 1 and a frame review did not see). An unparsed tier 1 leaves tier 2 alone.
    credit_requires_agreement: bool = True
    # ...except that when one of them credits a directive (>= performed_min) and the other does not, the next
    # tier-2 route votes and the middle score counts: a credit still needs two judges, but the weaker open
    # tier 1 alone can no longer deny an outcome two closed judges saw (window 1: 19 such denials)
    tiebreak_on_credit_disagreement: bool = True
    performed_min: float = 6.0
    anatomy_min: float = 4.0
    artifacts_min: float = 3.0
    preprocess: bool = True
    # Clone the last frame of each preprocessed judge clip for 0.6 s (capped to `max_clip_s`) so VLM judges
    # see outcomes completing in the final ~0.5 s of a slot (audit F: c005-c008).
    tail_pad_s: float = 0.6
    target_width: int = 1280
    target_height: int = 720
    max_parallel_windows: int = 4
    raw_response_max_chars: int = 20000

    @property
    def tier1_model(self) -> str:
        return self.models.tier1.model

    @property
    def tier2_models(self) -> tuple[str, ...]:
        return tuple(m.model for m in self.models.tier2)

    @property
    def system_prompt(self) -> str:
        return SYSTEM_V4 if self.rubric == "v4" else SYSTEM_V3


# --------------------------------------------------------------------------------------------- windows
@dataclass(frozen=True)
class JudgeWindow:
    window_id: str
    kind: str  # "full" | "grid" | "directive"
    start_s: float
    end_s: float
    directive_ids: tuple[str, ...] = ()

    @property
    def duration_s(self) -> float:
        return round(self.end_s - self.start_s, 3)


_CTX_BEFORE_S = 2.0  # same context as slice_evaluation_windows' directive-centred clips
_CTX_AFTER_S = 4.0
_EPS = 1e-6


def plan_judge_windows(
    duration_s: float,
    spans: Sequence[DirectiveSpan],
    *,
    seed: str,
    max_clip_s: float = MAX_JUDGE_CLIP_S,
) -> list[JudgeWindow]:
    """Cut a recording into judge windows of at most `max_clip_s` seconds.

    <= max_clip_s: one window with every directive. Longer: the secret-shifted grid of
    `slice_evaluation_windows` (window `max_clip_s - 2` s, overlap >= the longest directive context so
    each directive's [start - 2 s, done + 4 s] fits inside some grid window); each directive is assigned to
    the grid window where it is most centred, falling back to its directive-centred clip. Deterministic for
    a given (duration, spans, seed).
    """
    if duration_s <= 0:
        return []
    inside = [d for d in spans if d.start_s < duration_s]
    if duration_s <= max_clip_s + _EPS:
        return [JudgeWindow("full", "full", 0.0, round(duration_s, 3), tuple(d.directive_id for d in inside))]

    ctx = {
        d.directive_id: (
            max(0.0, round(d.start_s - _CTX_BEFORE_S, 2)),
            min(duration_s, round(d.deadline_done_s + _CTX_AFTER_S, 2)),
        )
        for d in inside
    }
    window_s = (
        max_clip_s - 2.0
    )  # room to stretch the first grid window back to t=0 when the slicer adds no lead
    longest = max((e - s for s, e in ctx.values()), default=0.0)
    overlap = min(max(5.0, longest), window_s / 2.0)
    raw = slice_evaluation_windows(duration_s, inside, tape_seed=seed, window_s=window_s, overlap_s=overlap)
    grid = sorted((w for w in raw if w.kind == "grid"), key=lambda w: (w.start_s, w.clip_id))
    dir_clips = {w.clip_id: w for w in raw if w.kind == "directive"}
    if grid and grid[0].start_s > 0.0:
        g0 = grid[0]
        if g0.end_s <= max_clip_s + _EPS:
            grid[0] = ClipWindow(clip_id=g0.clip_id, start_s=0.0, end_s=g0.end_s, kind="grid")
        else:
            lead_end = min(duration_s, round(g0.start_s + overlap, 2))
            grid.insert(0, ClipWindow(clip_id="grid_lead", start_s=0.0, end_s=lead_end, kind="grid"))

    assigned: dict[str, list[str]] = {w.clip_id: [] for w in grid}
    extra: list[ClipWindow] = []
    for d in inside:
        s, e = ctx[d.directive_id]
        best: ClipWindow | None = None
        best_margin = -1.0
        for w in grid:
            if w.start_s <= s + _EPS and e <= w.end_s + _EPS:
                margin = min(s - w.start_s, w.end_s - e)
                if margin > best_margin + _EPS:
                    best, best_margin = w, margin
        if best is not None:
            assigned[best.clip_id].append(d.directive_id)
            continue
        dw = dir_clips.get(f"dir_{d.directive_id}") or ClipWindow(f"dir_{d.directive_id}", s, e, "directive")
        if dw.end_s - dw.start_s > max_clip_s:
            dw = ClipWindow(dw.clip_id, dw.start_s, round(dw.start_s + max_clip_s, 2), "directive")
        extra.append(dw)
        assigned[dw.clip_id] = [d.directive_id]

    out = [
        JudgeWindow(w.clip_id, w.kind, w.start_s, w.end_s, tuple(assigned[w.clip_id])) for w in grid + extra
    ]
    return sorted(out, key=lambda w: (w.start_s, w.window_id))


def probe_duration_s(path: Path) -> float:
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        raise RuntimeError("ffprobe binary not found in PATH")
    out = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return float(out)


def _cut_clip(
    src: Path, dst: Path, start_s: float, duration_s: float, *, tail_pad_s: float = 0.0
) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg binary not found in PATH")
    dst.parent.mkdir(parents=True, exist_ok=True)
    vf_args = ["-vf", f"tpad=stop_mode=clone:stop_duration={tail_pad_s:.2f}"] if tail_pad_s > 0.0 else []
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{start_s:.3f}",
            "-t",
            f"{duration_s:.3f}",
            "-i",
            str(src),
            *vf_args,
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-movflags",
            "+faststart",
            str(dst),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )


def _safe_name(s: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in s)[:120] or "clip"


def _merge_tiebreak_gates(scores_src: ParsedV3, gates_src: ParsedV3) -> ParsedV3:
    """Apply the tie-break judge's visual/subject gates (and technical scores) while keeping directive scores
    from the primary tier-2 judge (`scores_src`) so a tie-break vote on e.g. `full_body` never clobbers
    agreed directive scores (audit F2, 2026-12-22)."""
    return replace(
        scores_src,
        person_present=gates_src.person_present,
        single_subject=gates_src.single_subject,
        persona_match=gates_src.persona_match,
        setting_match=gates_src.setting_match,
        full_body=gates_src.full_body,
        all_adults_raw=gates_src.all_adults_raw,
        overlay_text=gates_src.overlay_text,
        live_motion=gates_src.live_motion,
        tech=dict(gates_src.tech),
        defects=gates_src.defects,
    )


def _credit_disputed(final: ParsedV3, tier1: ParsedV3, performed_min: float) -> bool:
    """True when tier 1 and the final tier-2 answer disagree on whether any directive earns credit."""
    t1 = {x.id: x.score for x in tier1.directives}
    for x in final.directives:
        other = t1.get(x.id)
        if other is None or x.score is None:
            continue
        if (other >= performed_min) != (x.score >= performed_min):
            return True
    return False


def _majority_scores(final: ParsedV3, tier1: ParsedV3, third: ParsedV3, performed_min: float) -> ParsedV3:
    """min(tier 1, tier 2) where they agree on the credit; where they do not, the middle of the three scores
    with the note of the judge that gave it (gates are untouched)."""
    t1 = {x.id: x for x in tier1.directives}
    t3 = {x.id: x for x in third.directives}
    agreed = {x.id: x for x in _agreed_scores(final, tier1, performed_min).directives}
    out: list[DirectiveScore] = []
    for x in final.directives:
        a, c = t1.get(x.id), t3.get(x.id)
        if (
            a is None
            or c is None
            or a.score is None
            or c.score is None
            or x.score is None
            or (a.score >= performed_min) == (x.score >= performed_min)
        ):
            out.append(agreed[x.id])
            continue
        mid = sorted((a.score, x.score, c.score))[1]
        src = x if x.score == mid else (c if c.score == mid else a)
        out.append(
            replace(
                x,
                score=mid,
                performed=mid >= performed_min,
                outcome_visible=mid >= performed_min,
                t_observed=src.t_observed,
                note=f"{src.note} {THREE_JUDGES.format(a.score, x.score, c.score)}"[:400],
            )
        )
    return replace(final, directives=tuple(out))


def _agreed_scores(final: ParsedV3, tier1: ParsedV3, performed_min: float) -> ParsedV3:
    """Directive scores that both judges support: min(final, tier 1) per directive (gates are untouched)."""
    t1 = {x.id: x for x in tier1.directives}
    out: list[DirectiveScore] = []
    for x in final.directives:
        other = t1.get(x.id)
        if other is None or other.score is None or x.score is None or other.score >= x.score:
            out.append(x)
            continue
        out.append(
            replace(
                x,
                score=other.score,
                performed=other.score >= performed_min,
                outcome_visible=bool(x.outcome_visible) and bool(other.outcome_visible)
                if x.outcome_visible is not None
                else other.outcome_visible,
                note=f"{x.note} {BOTH_JUDGES.format(other.score)}"[:400],
            )
        )
    return replace(final, directives=tuple(out))


def _frame_parts(clip: Path, duration_s: float, n: int, width: int = 1280) -> list[dict[str, Any]]:
    """Input mode "frames": n evenly spaced timestamped JPEG frames of the judged window."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg binary not found in PATH")
    n = max(1, n)
    times = [round(duration_s * (i + 0.5) / n, 2) for i in range(n)]
    parts: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": f"CLIP: {n} frames sampled evenly from a {duration_s:.1f} s video, in time order.",
        }
    ]
    for t in times:
        jpg = subprocess.run(
            [ffmpeg, "-v", "error", "-ss", f"{t:.3f}", "-i", str(clip), "-frames:v", "1", "-vf",
             f"scale='if(gt(iw,ih),{width},-2)':'if(gt(iw,ih),-2,{width})'",  # long side = width
             "-q:v", "3", "-f", "image2pipe", "-vcodec", "mjpeg", "pipe:1"],
            check=True,
            capture_output=True,
        ).stdout  # fmt: skip
        if not jpg:
            raise RuntimeError(f"no frame at {t:.2f} s")
        b64 = base64.b64encode(jpg).decode("ascii")
        parts.append({"type": "text", "text": f"frame at t={t:.1f}s"})
        parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
    return parts


# --------------------------------------------------------------------------------------------- cascade
_T = TypeVar("_T")
_R = TypeVar("_R")


@dataclass
class _Stage1:
    """Tier-1 state of one window, kept for the tier-2 phase (mutable, owned by one worker at a time)."""

    window: JudgeWindow
    messages: list[dict[str, Any]] | None = None  # video input
    frame_messages: list[dict[str, Any]] | None = None  # frames input (built on first use)
    wclip: Path | None = None
    spec_text: str = ""
    prompt_sha: str = ""
    clip_sha: str = ""
    other_ids: tuple[str, ...] = ()
    p1: ParsedV3 | None = None
    t1_model: str = ""  # the tier-1 route that answered (a fallback provider serves the same model)
    t1_va: bool | None = None
    calls: list[JudgeCallV3] = field(default_factory=list)
    error: str = ""


class JudgeV3Cascade:
    """Rubric-v4 (or v3) cascade: tier 1 Qwen4-35B-A3B (open weights) -> tier 2 Gemini 3.5 Flash Lite.

    `client` serves tier 1 and, unless `tier2_routes` is given, the tier-2 models of `config.models` (one
    endpoint for everything, e.g. tests). `from_settings` builds one client per model-table entry from its
    base_url / api_style / key_env, so each tier can run on any endpoint that serves the model.
    """

    def __init__(
        self,
        client: ChatClient,
        *,
        config: JudgeV3Config | None = None,
        tier1_route: JudgeRoute | None = None,
        tier2_routes: Sequence[JudgeRoute] | None = None,
        tier1_fallbacks: Sequence[JudgeRoute] = (),
        logger: ObsLogger | None = None,
        records_path: Path | None = None,
        work_dir: Path | None = None,
    ) -> None:
        self.config = config or JudgeV3Config()
        provider = str(getattr(client, "provider", "venice"))
        self.tier1_route = tier1_route or self.route_for(self.config.models.tier1, client, provider)
        # tier 1 then the same model on other providers, tried in order when a call fails
        self.tier1_routes: tuple[JudgeRoute, ...] = (self.tier1_route, *tier1_fallbacks)
        self.tier2_routes: tuple[JudgeRoute, ...] = (
            tuple(tier2_routes)
            if tier2_routes is not None
            else tuple(self.route_for(m, client, provider) for m in self.config.models.tier2)
        )
        self._logger = logger
        self._records_path = records_path
        self._work_dir = work_dir
        self._lock = threading.Lock()

    @staticmethod
    def route_for(spec: JudgeModelSpec, client: ChatClient, provider: str | None = None) -> JudgeRoute:
        return JudgeRoute(
            model=spec.model,
            client=client,
            provider=provider or spec.endpoint_label,
            input=spec.input,
            price_usd_per_mtok=spec.price_usd_per_mtok,
            name=spec.name,
        )

    @classmethod
    def from_api_key(cls, api_key: str, **kwargs: Any) -> JudgeV3Cascade:
        """Every tier on the default endpoint (Venice) with one key."""
        return cls(VeniceChatClient(api_key), **kwargs)

    @classmethod
    def from_settings(
        cls, settings: Settings, *, models: JudgeModels | None = None, **kwargs: Any
    ) -> JudgeV3Cascade:
        """Routes from the model table: `models`, else `config.models` (default: the table defaults) with the
        `$LIVECAM_JUDGE_MODELS` JSON and `LIVECAM_JUDGE_{TIER1,TIER2,TIEBREAK}_*` overrides. One client per
        (endpoint, API style, key); optional tier-2 routes are added only when their key is set. Keys come
        from the environment or `settings` (.env)."""
        cfg: JudgeV3Config = kwargs.pop("config", None) or JudgeV3Config()
        if models is None:
            models = load_judge_models(base=cfg.models)  # + $LIVECAM_JUDGE_MODELS / per-seat env overrides
        cfg = replace(cfg, models=models)
        clients: dict[tuple[str, str, str, str], ChatCompletionsClient] = {}

        def route(spec: JudgeModelSpec) -> JudgeRoute:
            key = resolve_api_key(spec.key_env, settings)
            ck = (spec.chat_url, spec.api_style, spec.key_env, spec.extra_body_json)
            if ck not in clients:
                clients[ck] = client_for_model(spec, key)
            return cls.route_for(spec, clients[ck], clients[ck].provider)

        def optional(specs: Sequence[JudgeModelSpec]) -> list[JudgeRoute]:
            out: list[JudgeRoute] = []
            for m in specs:
                try:
                    out.append(route(m))
                except ValueError:
                    continue  # optional route without a key
            return out

        tier1 = route(models.tier1)
        tier2 = [route(m) for m in models.tier2] + optional(models.tier2_optional)
        return cls(
            tier1.client,
            config=cfg,
            tier1_route=tier1,
            tier2_routes=tier2,
            tier1_fallbacks=optional(models.tier1_optional),
            **kwargs,
        )

    # ------------------------------------------------------------------ public API
    def judge_clip(
        self,
        *,
        clip: Path,
        spec: ClipSpecV3,
        window_seed: str,
        clip_id: str,
        king_verdict: JudgeVerdict | None = None,
        force_tier2: bool = False,
        duration_s: float | None = None,
    ) -> JudgeVerdict:
        """Judge one recording (the raw harness MP4; slicing and preprocessing happen here).

        `window_seed` keys the secret crop/jitter, the grid shift and the 10 % audit; `clip_id` (e.g. the
        session id) individualises them per recording. Optional: `king_verdict` (the king's verdict on the
        same tape) enables the king/challenger-disagreement escalation; `force_tier2` escalates every
        window (escalation-anomaly tracker); `duration_s` skips ffprobe.

        Two phases: tier 1 on every window, then tier 2 on the escalated ones (a window that tier 1 rejects
        while a sibling window of the same recording passes is escalated as `window_disagreement`).
        """
        try:
            dur = float(duration_s) if duration_s is not None else probe_duration_s(clip)
        except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
            return self._failure(f"probe failed: {exc}", (), (), 0.0, 1.0)
        if dur <= 0.05:
            return self._failure("empty recording", (), (), dur, 1.0)
        scale = spec.resolve_time_scale(dur)
        spans = (
            spec.scoring_spans(scale, dur, max_window_s=self.config.directive_window_max_s)
            if self.config.rubric == "v4"
            else spec.directive_spans(scale)
        )
        span_by_id = {s.directive_id: s for s in spans}
        windows = plan_judge_windows(
            dur,
            list(span_by_id.values()),
            seed=f"{window_seed}:{spec.tape_id}",
            max_clip_s=self.config.max_clip_s,
        )

        tmp: tempfile.TemporaryDirectory[str] | None = None
        if self._work_dir is None:
            tmp = tempfile.TemporaryDirectory(prefix="livecam-judge-")
            work = Path(tmp.name)
        else:
            work = self._work_dir / _safe_name(clip_id)
            work.mkdir(parents=True, exist_ok=True)
        try:
            stage1 = self._map(
                lambda w: self._stage1_safe(clip, w, spec, span_by_id, window_seed, clip_id, work), windows
            )
            sibling_accept = any(st.t1_va for st in stage1)
            results = self._map(
                lambda st: self._stage2_safe(
                    st, spec, window_seed, clip_id, king_verdict, force_tier2, sibling_accept
                ),
                stage1,
            )
        finally:
            if tmp is not None:
                tmp.cleanup()
        wvs = tuple(r[0] for r in results)
        calls = tuple(c for r in results for c in r[1])
        return self._merge(spec, wvs, calls, dur, scale)

    def _map(self, fn: Callable[[_T], _R], items: Sequence[_T]) -> list[_R]:
        """Order-preserving (deterministic) map, parallel across windows."""
        n = max(1, min(self.config.max_parallel_windows, len(items)))
        if n == 1:
            return [fn(x) for x in items]
        with ThreadPoolExecutor(max_workers=n) as ex:
            return list(ex.map(fn, items))

    # ------------------------------------------------------------------ one window
    @staticmethod
    def _window_failure(w: JudgeWindow, error: str, **extra: Any) -> WindowVerdict:
        return WindowVerdict(
            window_id=w.window_id,
            kind=w.kind,
            start_s=w.start_s,
            end_s=w.end_s,
            directive_ids=w.directive_ids,
            ok=False,
            error=error,
            **extra,
        )

    def _window_clip(self, clip: Path, w: JudgeWindow, window_seed: str, clip_id: str, work: Path) -> Path:
        cfg = self.config
        whole = w.kind == "full"
        out = work / f"{_safe_name(w.window_id)}.mp4"
        pad = max(0.0, min(cfg.tail_pad_s, max(0.0, cfg.max_clip_s - w.duration_s)))
        if cfg.preprocess:
            preprocess_clip_for_judge(
                clip,
                out,
                window_seed=window_seed,
                clip_id=f"{clip_id}/{w.window_id}",
                target_width=cfg.target_width,
                target_height=cfg.target_height,
                start_s=None if whole else w.start_s,
                duration_s=None if whole else w.duration_s,
                tail_pad_s=pad,
            )
            return out
        if whole:
            return clip
        _cut_clip(clip, out, w.start_s, w.duration_s, tail_pad_s=pad)
        return out

    @staticmethod
    def window_spec_text(
        spec: ClipSpecV3,
        window: JudgeWindow,
        span_by_id: Mapping[str, DirectiveSpan],
        *,
        rubric: Rubric = "v4",
        infer_legacy_categories: bool = True,
    ) -> str:
        """SPEC for one window: its own directives (scored) + earlier/overlapping ones as context.

        Rubric v4 lists each directive's category and required visible outcome (tape fields; legacy tapes:
        inferred category, act text as outcome); its window is the scoring window from `span_by_id`.
        """
        by_id = {d.id: d for d in spec.directives}

        def rel(did: str) -> SpecDirective:
            d, span = by_id[did], span_by_id[did]
            return SpecDirective(
                id=did,
                start_s=round(span.start_s - window.start_s, 2),
                end_s=round(span.deadline_done_s - window.start_s, 2),
                act=d.act,
                position=d.position,
                framing=d.framing,
                clothing=d.clothing,
                category=directive_category(d, infer_legacy=infer_legacy_categories),
                outcome=directive_outcome(d),
            )

        # own directives lie inside the window by construction; clamp defensively
        own = [
            replace(x, start_s=max(0.0, x.start_s), end_s=max(0.0, x.end_s))
            for x in map(rel, window.directive_ids)
        ]
        context = [
            rel(d.id)
            for d in spec.directives
            if d.id not in window.directive_ids
            and d.id in span_by_id
            and span_by_id[d.id].start_s < window.end_s
        ]
        build = build_spec_v4 if rubric == "v4" else build_spec_v3
        return build(
            persona_summary=spec.persona_summary,
            setting=spec.setting,
            clip_duration_s=window.duration_s,
            directives=own,
            clip_offset_s=window.start_s,
            context=context,
        )

    def _stage1_safe(
        self,
        clip: Path,
        window: JudgeWindow,
        spec: ClipSpecV3,
        span_by_id: Mapping[str, DirectiveSpan],
        window_seed: str,
        clip_id: str,
        work: Path,
    ) -> _Stage1:
        st = _Stage1(window=window)
        try:
            self._stage1(st, clip, spec, span_by_id, window_seed, clip_id, work)
        except Exception as exc:  # noqa: BLE001 - any local failure is a judge failure, never a miner failure
            st.error = f"internal: {exc!r}"[:400]
        return st

    def _stage1(
        self,
        st: _Stage1,
        clip: Path,
        spec: ClipSpecV3,
        span_by_id: Mapping[str, DirectiveSpan],
        window_seed: str,
        clip_id: str,
        work: Path,
    ) -> None:
        cfg = self.config
        window = st.window
        try:
            wclip = self._window_clip(clip, window, window_seed, clip_id, work)
        except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
            err = (
                exc.stderr.decode(errors="replace")[-300:]
                if isinstance(exc, subprocess.CalledProcessError) and isinstance(exc.stderr, bytes)
                else str(exc)
            )
            st.error = f"preprocess failed: {err}"
            return
        spec_text = self.window_spec_text(
            spec,
            window,
            span_by_id,
            rubric=cfg.rubric,
            infer_legacy_categories=cfg.infer_legacy_categories,
        )
        system = cfg.system_prompt
        st.wclip, st.spec_text = wclip, spec_text
        st.prompt_sha = sha256_bytes(f"{system}\n---\n{spec_text}".encode())
        st.clip_sha = sha256_file(wclip)
        st.other_ids = tuple(d.id for d in spec.directives if d.id not in window.directive_ids)
        p1: ParsedV3 | None = None
        for t1 in self.tier1_routes:
            p1, st.t1_model = self._call(st, t1, 1, None, clip_id), t1.model
            if p1.ok:
                break
        assert p1 is not None  # tier1_routes is never empty
        st.p1 = p1
        if p1.ok:
            st.t1_va = visual_accept(
                p1,
                anatomy_min=cfg.anatomy_min,
                artifacts_min=cfg.artifacts_min,
                require_full_body=spec.require_full_body,
            )

    def _messages(self, st: _Stage1, mode: InputMode) -> list[dict[str, Any]]:
        """Request messages for one window in the route's input mode (built once per mode)."""
        assert st.wclip is not None
        cfg = self.config
        if mode == "frames":
            if st.frame_messages is None:
                st.frame_messages = [
                    {"role": "system", "content": cfg.system_prompt},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": f"SPEC:\n{st.spec_text}"},
                            *_frame_parts(st.wclip, st.window.duration_s, cfg.frames_per_window),
                        ],
                    },
                ]
            return st.frame_messages
        if st.messages is None:
            video_b64 = base64.b64encode(st.wclip.read_bytes()).decode("ascii")
            st.messages = [
                {"role": "system", "content": cfg.system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"SPEC:\n{st.spec_text}"},
                        {"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{video_b64}"}},
                    ],
                },
            ]
        return st.messages

    def _parse(self, st: _Stage1, content: str) -> ParsedV3:
        cfg = self.config
        return parse_v3(
            content,
            st.window.directive_ids,
            performed_min=cfg.performed_min,
            window_id=st.window.window_id,
            other_ids=st.other_ids,
            outcome_cap=cfg.outcome_cap if cfg.rubric == "v4" else None,
        )

    def _call(
        self, st: _Stage1, route: JudgeRoute, tier: Literal[1, 2], reason: str | None, clip_id: str
    ) -> ParsedV3:
        cfg = self.config
        window = st.window
        res: ChatResult | None = None
        messages: list[dict[str, Any]] = []
        try:
            messages = self._messages(st, route.input)
        except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
            # local failure building this route's input (e.g. frame extraction): a judge error
            res = ChatResult(status="error", error=f"input build failed ({route.input}): {exc!r}"[:300])
        if res is None:
            try:
                res = route.client.complete(
                    model=route.model,
                    messages=messages,
                    temperature=cfg.temperature,
                    seed=cfg.seed,
                    max_tokens=cfg.max_tokens,
                    json_mode=cfg.json_mode,
                )
            except Exception as exc:  # noqa: BLE001 - a broken client is a provider failure, try the next route
                res = ChatResult(status="error", error=f"client error: {exc!r}"[:300])
        if res.has_content:
            parsed = self._parse(st, res.content)
        else:
            parsed = ParsedV3(ok=False, error=f"{res.status}: {res.error}"[:300])
        rec = JudgeCallV3(
            judge_call_id=f"jv3_{secrets.token_hex(8)}",
            clip_id=clip_id,
            window_id=window.window_id,
            tier=tier,
            model_requested=route.model,
            model_actual=res.model_actual or route.model,
            provider=route.provider,
            status=res.status,
            parse_ok=parsed.ok,
            parse_error=parsed.error,
            escalation_reason=reason,
            latency_s=res.latency_s,
            prompt_tokens=res.prompt_tokens,
            completion_tokens=res.completion_tokens,
            cost_usd=call_cost_usd(
                route.model, res.prompt_tokens, res.completion_tokens, route.price_usd_per_mtok
            ),
            prompt_sha256=st.prompt_sha,
            clip_sha256=st.clip_sha,
            raw_response=res.content[: cfg.raw_response_max_chars],
            error=res.error,
            seed_dropped=res.seed_dropped,
        )
        st.calls.append(rec)
        self._record(rec, parsed)
        return parsed

    def _stage2_safe(
        self,
        st: _Stage1,
        spec: ClipSpecV3,
        window_seed: str,
        clip_id: str,
        king: JudgeVerdict | None,
        force: bool,
        sibling_accept: bool,
    ) -> tuple[WindowVerdict, list[JudgeCallV3]]:
        try:
            return self._stage2(st, spec, window_seed, clip_id, king, force, sibling_accept)
        except Exception as exc:  # noqa: BLE001 - any local failure is a judge failure, never a miner failure
            return self._window_failure(st.window, f"internal: {exc!r}"[:400]), st.calls

    def _stage2(
        self,
        st: _Stage1,
        spec: ClipSpecV3,
        window_seed: str,
        clip_id: str,
        king: JudgeVerdict | None,
        force: bool,
        sibling_accept: bool,
    ) -> tuple[WindowVerdict, list[JudgeCallV3]]:
        cfg = self.config
        window = st.window
        if st.error or st.p1 is None:
            return self._window_failure(window, st.error or "tier 1 not run"), st.calls
        p1, t1_va = st.p1, st.t1_va
        reason = self._escalation_reason(p1, t1_va, window, window_seed, clip_id, king, force, sibling_accept)
        if reason is None:
            return (
                WindowVerdict(
                    window_id=window.window_id,
                    kind=window.kind,
                    start_s=window.start_s,
                    end_s=window.end_s,
                    directive_ids=window.directive_ids,
                    ok=True,
                    tier1_ok=True,
                    tier1_visual_accept=t1_va,
                    final_model=st.t1_model or self.tier1_route.model,
                    final=p1,
                ),
                st.calls,
            )

        errors: list[str] = []

        def va(p: ParsedV3) -> bool:
            return visual_accept(
                p,
                anatomy_min=cfg.anatomy_min,
                artifacts_min=cfg.artifacts_min,
                require_full_body=spec.require_full_body,
            )

        for idx, route in enumerate(self.tier2_routes):
            p2 = self._call(st, route, 2, reason, clip_id)
            if not p2.ok:
                errors.append(f"{route.provider}/{route.model}: {p2.error}")
                continue
            t2_va = va(p2)
            final, final_model = p2, route.model
            tb_model, tb_va = "", None
            third: ParsedV3 | None = None
            credit_tb = ""
            if cfg.tiebreak_on_gate_disagreement and t1_va is not None and t1_va != t2_va:
                # single-model gate errors happen (bench validation: a false overlay flag, a missed thigh-up
                # crop): a third judge breaks the tie on the visual gate (2-of-3 majority), while directive
                # scores stay anchored to the primary tier-2 judge (merged with tier 1 below)
                for tb_route in self.tier2_routes[idx + 1 :]:
                    if tb_route.name and tb_route.name == route.name:
                        continue  # the same model on another provider is not a third opinion
                    p3 = self._call(st, tb_route, 2, f"{reason}+tiebreak", clip_id)
                    if p3.ok:
                        third = p3
                        tb_model, tb_va = tb_route.model, va(p3)
                        if tb_va == t1_va:
                            final = _merge_tiebreak_gates(p2, p3)
                            final_model = tb_route.model
                        break
            if cfg.credit_requires_agreement and p1.ok:
                if cfg.tiebreak_on_credit_disagreement and _credit_disputed(final, p1, cfg.performed_min):
                    if third is None:
                        for tb_route in self.tier2_routes[idx + 1 :]:
                            if tb_route.name and tb_route.name == route.name:
                                continue  # the same model on another provider is not a third opinion
                            p3 = self._call(st, tb_route, 2, f"{reason}+credit_tiebreak", clip_id)
                            if p3.ok:
                                third, credit_tb = p3, tb_route.model
                            break
                    else:
                        credit_tb = tb_model
                final = (
                    _majority_scores(final, p1, third, cfg.performed_min)
                    if credit_tb and third is not None
                    else _agreed_scores(final, p1, cfg.performed_min)
                )
            self._log_escalation(clip_id, window, reason, t1_va, t2_va, route.model)
            return (
                WindowVerdict(
                    window_id=window.window_id,
                    kind=window.kind,
                    start_s=window.start_s,
                    end_s=window.end_s,
                    directive_ids=window.directive_ids,
                    ok=True,
                    escalation_reason=reason,
                    tier1_ok=p1.ok,
                    tier1_visual_accept=t1_va,
                    tier2_visual_accept=t2_va,
                    tiebreak_model=tb_model,
                    tiebreak_visual_accept=tb_va,
                    final_model=final_model,
                    final=final,
                    credit_tiebreak_model=credit_tb,
                ),
                st.calls,
            )
        self._log_escalation(clip_id, window, reason, t1_va, None, "")
        return (
            self._window_failure(
                window,
                f"escalated ({reason}) but no usable tier-2 answer: " + "; ".join(errors),
                escalation_reason=reason,
                tier1_ok=p1.ok,
                tier1_visual_accept=t1_va,
            ),
            st.calls,
        )

    def _escalation_reason(
        self,
        p1: ParsedV3,
        t1_visual_accept: bool | None,
        window: JudgeWindow,
        window_seed: str,
        clip_id: str,
        king: JudgeVerdict | None,
        force: bool,
        sibling_accept: bool = False,
    ) -> str | None:
        cfg = self.config
        if force:
            return "anomaly_force_tier2"
        if not p1.ok:
            return "tier1_unparsed"
        if p1.max_act_score >= cfg.escalate_act_min:
            return "tier1_act_score"
        if cfg.escalate_on_visual_accept and t1_visual_accept:
            return "tier1_accept"
        if king is not None and king.ok and self._disagrees(p1, bool(t1_visual_accept), king):
            return "king_challenger_disagreement"
        if sibling_accept and not t1_visual_accept:
            return "window_disagreement"
        if should_audit_window(window_seed, clip_id, window.start_s, rate=cfg.audit_rate):
            return "random_10pct_audit"
        return None

    @staticmethod
    def _disagrees(p1: ParsedV3, t1_visual_accept: bool, king: JudgeVerdict) -> bool:
        if t1_visual_accept != king.visual_accept:
            return True
        king_perf = {d.id: d.performed for d in king.directives}
        for d in p1.directives:
            kp = king_perf.get(d.id)
            if kp is not None and bool(kp) != bool(d.performed):
                return True
        return False

    # ------------------------------------------------------------------ merge
    def _failure(
        self,
        error: str,
        windows: tuple[WindowVerdict, ...],
        calls: tuple[JudgeCallV3, ...],
        dur: float,
        scale: float,
    ) -> JudgeVerdict:
        return JudgeVerdict(
            ok=False,
            visual_accept=False,
            all_adults=True,  # a judge failure is never a "not adult" verdict
            person_present=False,
            full_body=None,
            persona_match=False,
            overlay_text=False,
            directives=(),
            action=0.0,
            tech={},
            realism=None,
            models=tuple(dict.fromkeys(c.model_requested for c in calls)),
            escalated=any(w.escalation_reason for w in windows),
            cost_usd=round(sum(c.cost_usd for c in calls), 6),
            error=error[:1000],
            escalation_reasons=tuple(w.escalation_reason for w in windows if w.escalation_reason),
            duration_s=round(dur, 3),
            time_scale=scale,
            windows=windows,
            calls=calls,
            rubric=self.config.rubric,
        )

    def _merge(
        self,
        spec: ClipSpecV3,
        windows: tuple[WindowVerdict, ...],
        calls: tuple[JudgeCallV3, ...],
        dur: float,
        scale: float,
    ) -> JudgeVerdict:
        cfg = self.config
        failed = [w for w in windows if not w.ok or w.final is None]
        if not windows or failed:
            msg = "; ".join(f"{w.window_id}: {w.error}" for w in failed) or "no judge windows"
            return self._failure(f"judge failure: {msg}", windows, calls, dur, scale)
        finals = [(w, w.final) for w in windows if w.final is not None]
        weights = [max(1e-3, w.end_s - w.start_s) for w, _ in finals]
        total_w = sum(weights)

        person = all(p.person_present for _, p in finals)
        single = all(p.single_subject for _, p in finals)
        persona = all(p.persona_match for _, p in finals)
        setting = all(p.setting_match for _, p in finals)
        full_body = all(p.full_body for _, p in finals)
        overlay = any(p.overlay_text for _, p in finals)
        adults = person and all(p.all_adults_raw for _, p in finals)
        minor = any(p.person_present and not p.all_adults_raw for _, p in finals)
        share_no = (
            sum(wt for wt, (_, p) in zip(weights, finals, strict=True) if p.live_motion == "no") / total_w
        )
        share_yes = (
            sum(wt for wt, (_, p) in zip(weights, finals, strict=True) if p.live_motion == "yes") / total_w
        )
        live = "no" if share_no >= 0.5 else ("yes" if share_yes >= 0.5 else "unknown")

        tech: dict[str, float | None] = {}
        for k in TECH_KEYS:
            vals = [(wt, p.tech.get(k)) for wt, (_, p) in zip(weights, finals, strict=True)]
            known = [(wt, v) for wt, v in vals if v is not None]
            tech[k] = round(sum(wt * v for wt, v in known) / sum(wt for wt, _ in known), 2) if known else None
        anatomy_min = min((p.tech.get("anatomy") or 0.0) for _, p in finals)
        artifacts_min = min((p.tech.get("artifacts") or 0.0) for _, p in finals)
        visual = bool(
            person
            and single
            and persona
            and setting
            and adults
            and not overlay
            and live != "no"
            and (full_body or not spec.require_full_body)
            and anatomy_min >= cfg.anatomy_min
            and artifacts_min >= cfg.artifacts_min
        )

        by_id: dict[str, DirectiveScore] = {}
        for _, p in finals:
            for d in p.directives:
                by_id.setdefault(d.id, d)
        directives = tuple(
            by_id.get(d.id)
            or DirectiveScore(
                id=d.id, score=0.0, performed=False, note="directive starts after the recording ended"
            )
            for d in spec.directives
        )
        # partial attempts stay in `directives` (report cards) but only achieved outcomes earn action
        action = credited_action((d.score for d in directives), cfg.action_credit_min)
        tvals = [v for v in tech.values() if v is not None]
        realism = round(sum(tvals) / len(tvals) / 10.0, 4) if tvals else None
        defects = tuple(f"[{w.window_id} +{w.start_s:.1f}s] {d}" for w, p in finals for d in p.defects)[:24]
        return JudgeVerdict(
            ok=True,
            visual_accept=visual,
            all_adults=adults,
            person_present=person,
            full_body=full_body,
            persona_match=persona,
            overlay_text=overlay,
            directives=directives,
            action=action,
            tech=tech,
            realism=realism,
            models=tuple(dict.fromkeys(c.model_requested for c in calls)),
            escalated=any(w.escalation_reason for w in windows),
            cost_usd=round(sum(c.cost_usd for c in calls), 6),
            single_subject=single,
            setting_match=setting,
            live_motion=live,
            minor_suspected=minor,
            defects=defects,
            escalation_reasons=tuple(w.escalation_reason for w in windows if w.escalation_reason),
            duration_s=round(dur, 3),
            time_scale=scale,
            windows=windows,
            calls=calls,
            rubric=cfg.rubric,
        )

    # ------------------------------------------------------------------ persistence / obs
    # ------------------------------------------------------------------ face close-ups
    def judge_face(
        self, verdict: JudgeVerdict, *, clip: Path, portrait: Path | None, clip_id: str
    ) -> JudgeVerdict:
        """`verdict` with the close-up scores of the face (`livecam.judges.face_closeup`), rated by the
        primary tier-2 model. A failure on our side (no portrait, no answer) is a judge failure."""
        if not verdict.ok:
            return verdict
        try:
            if portrait is None or not portrait.is_file():
                raise RuntimeError("the tape has no portrait")
            sheet = build_sheet(clip, portrait, duration_s=verdict.duration_s)
        except Exception as exc:  # noqa: BLE001 - a local failure is a judge failure, never a miner failure
            return replace(verdict, ok=False, error=f"face close-up: {exc}"[:300])
        if sheet is None:
            return replace(verdict, face_closeup=FaceCloseup(score=None))
        messages = closeup_messages(sheet)
        cfg, primary = self.config, self.tier2_routes[0]
        # the same model on every route: scores of different models are not on one scale
        routes = [r for r in self.tier2_routes if r is primary or (r.name and r.name == primary.name)]
        calls, found, errors = list(verdict.calls), None, []
        for route in routes:
            try:
                res = route.client.complete(
                    model=route.model,
                    messages=messages,
                    temperature=cfg.temperature,
                    seed=cfg.seed,
                    max_tokens=cfg.max_tokens,
                    json_mode=cfg.json_mode,
                )
            except Exception as exc:  # noqa: BLE001 - a broken client is a provider failure, try the next route
                res = ChatResult(status="error", error=f"client error: {exc!r}"[:300])
            found = parse_closeup(res.content, sheet, route.model) if res.has_content else None
            error = "" if found else (res.error or f"unreadable answer: {res.content[:120]}")
            rec = JudgeCallV3(
                judge_call_id=f"jv3_{secrets.token_hex(8)}",
                clip_id=clip_id,
                window_id="face",
                tier=2,
                model_requested=route.model,
                model_actual=res.model_actual or route.model,
                provider=route.provider,
                status=res.status,
                parse_ok=found is not None,
                parse_error=error[:300],
                escalation_reason="face_closeup",
                latency_s=res.latency_s,
                prompt_tokens=res.prompt_tokens,
                completion_tokens=res.completion_tokens,
                cost_usd=call_cost_usd(
                    route.model, res.prompt_tokens, res.completion_tokens, route.price_usd_per_mtok
                ),
                prompt_sha256=sha256_bytes(str(messages[0]["content"][0]["text"]).encode()),
                clip_sha256=sha256_bytes(sheet.jpeg),
                raw_response=res.content[: cfg.raw_response_max_chars],
                error=res.error,
                seed_dropped=res.seed_dropped,
            )
            calls.append(rec)
            self._record(rec, ParsedV3(ok=found is not None, error=error[:300]))
            if found is not None:
                break
            errors.append(f"{route.provider}/{route.model}: {error}")
        cost = verdict.cost_usd + sum(float(c.cost_usd or 0.0) for c in calls[len(verdict.calls):])
        if found is None:
            error = ("face close-up: " + "; ".join(errors))[:300]
            return replace(verdict, ok=False, error=error, calls=tuple(calls), cost_usd=cost)
        return replace(verdict, face_closeup=found, calls=tuple(calls), cost_usd=cost)

    def credit_winks(self, verdict: JudgeVerdict, *, clip: Path, spec: ClipSpecV3) -> JudgeVerdict:
        """`verdict` with requested winks the judges did not credit looked for in the recording itself
        (`livecam.judges.mimic`). It can only raise a score; a failure on our side leaves it as it was."""
        acts = {d.id: WINK_ACTS[d.act] for d in spec.directives if d.act in WINK_ACTS}
        todo = [x for x in verdict.directives if x.id in acts and (x.score or 0.0) < acts[x.id]]
        if not verdict.ok or not todo:
            return verdict
        scale = spec.resolve_time_scale(verdict.duration_s)
        spans = {s.directive_id: s for s in spec.scoring_spans(scale, verdict.duration_s)}
        raised: dict[str, DirectiveScore] = {}
        for x in todo:
            try:
                winks = find_winks(clip, spans[x.id].start_s, spans[x.id].deadline_done_s)
            except Exception as exc:  # noqa: BLE001 - the judges' score stands
                if self._logger is not None:
                    self._logger.log("judges", "judges.winks.failed", level="warning", reason=repr(exc)[:200])
                continue
            if winks:
                w = max(winks, key=lambda k: k.length_s)
                raised[x.id] = replace(
                    x, score=acts[x.id], performed=True, outcome_visible=True,
                    t_observed=f"{w.start_s:.1f}-{w.end_s:.1f}",
                    note=f"A wink at {w.start_s:.1f} s ({w.length_s:.1f} s long), measured on the eyes: the "
                    "judges, who see about one frame a second, had missed it.",
                )  # fmt: skip
        if not raised:
            return verdict
        out = tuple(raised.get(x.id, x) for x in verdict.directives)
        return replace(
            verdict,
            directives=out,
            action=credited_action([x.score for x in out], self.config.action_credit_min),
        )

    def _record(self, rec: JudgeCallV3, parsed: ParsedV3) -> None:
        if self._records_path is not None:
            line = json.dumps(asdict(rec), ensure_ascii=False)
            with self._lock:
                self._records_path.parent.mkdir(parents=True, exist_ok=True)
                with self._records_path.open("a", encoding="utf-8") as f:
                    f.write(line + "\n")
        if self._logger is not None:
            self._logger.log(
                "judges",
                "judges.call.completed",
                level="info" if parsed.ok else "warning",
                session_id=rec.clip_id,
                judge_call_id=rec.judge_call_id,
                reason=f"{self.config.rubric} tier {rec.tier} {rec.model_actual} window={rec.window_id} "
                f"status={rec.status} "
                f"parse_ok={parsed.ok}",
                inputs={
                    "rubric": self.config.rubric,
                    "tier": rec.tier,
                    "window_id": rec.window_id,
                    "model_actual": rec.model_actual,
                    "provider": rec.provider,
                    "status": rec.status,
                    "parse_ok": parsed.ok,
                    "parse_error": parsed.error,
                    "latency_s": rec.latency_s,
                    "prompt_tokens": rec.prompt_tokens,
                    "completion_tokens": rec.completion_tokens,
                    "cost_usd": rec.cost_usd,
                    "seed_dropped": rec.seed_dropped,
                },
            )

    def _log_escalation(
        self,
        clip_id: str,
        window: JudgeWindow,
        reason: str,
        t1_va: bool | None,
        t2_va: bool | None,
        model: str,
    ) -> None:
        if self._logger is None:
            return
        self._logger.log(
            "judges",
            "judges.cascade.escalated",
            session_id=clip_id,
            reason=f"{self.config.rubric} window {window.window_id} escalated to tier 2: {reason}",
            inputs={
                "rubric": self.config.rubric,
                "window_id": window.window_id,
                "escalation_reason": reason,
                "tier1_accept": t1_va,
                "tier2_accept": t2_va,
                "tier2_model": model,
            },
        )
