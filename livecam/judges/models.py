"""Judge model table: the validator requirement is a MODEL; the endpoint that serves it is configuration.

Every validator must judge with the same models (and, for open weights, the same precision) so verdicts are
comparable, but where a model runs is the validator's choice: our defaults call Venice, a validator may call
another provider of the same model or self-host the open-weight ones behind any OpenAI-compatible
`/chat/completions` server (vLLM, SGLang, ...). Nothing in the judge depends on a provider: a route is
`base_url` + `model` + an API key env var + an `api_style` adapter.

API styles (adapters, not providers):
* `openai` - plain OpenAI chat/completions (`messages`, `temperature`, `seed`, `response_format`).
* `venice` - the same plus `venice_parameters` (provider system prompt off, thinking stripped server-side).

Input modes: `video` (the judged window as an MP4 `video_url` part - bench-validated) or `frames`
(timestamped JPEG frames as `image_url` parts, for servers/models without video input; not bench-validated
with rubric v4 - the 2026-12-19 bench found frame judges miss short acts).

Determinism settings are global, not per model: temperature 0, seed 7, JSON mode (`JudgeV3Config`).

Overrides: set `LIVECAM_JUDGE_MODELS` to a JSON file path or inline JSON:
    {"tier1": {"base_url": "http://10.0.0.5:8000/v1", "model": "Qwen/Qwen4-35B-A3B-FP8",
               "api_style": "openai", "key_env": "", "price_usd_per_mtok": [0, 0]},
     "tier2": ["gemini-3.5-flash-lite",
               {"base": "nemotron-3.5-super-vl", "base_url": "...", "key_env": "..."}]}
A tier entry is a table key, or an object with field overrides on top of `base` (default: that tier's
default model). Overriding the endpoint keeps the model requirement (`name`, `open_weights`, `precision`).

Per-seat environment overrides (validator manifest `override_env`), applied after the JSON: for SEAT in TIER1,
TIER2 (first tier-2 route) and TIEBREAK (second tier-2 route: gate tie-break and tier-2 fallback):
`LIVECAM_JUDGE_<SEAT>_BASE_URL`, `LIVECAM_JUDGE_<SEAT>_MODEL` (the model id at that endpoint),
`LIVECAM_JUDGE_<SEAT>_API_KEY` (the key itself; unset = the seat's default key env) and optionally
`LIVECAM_JUDGE_<SEAT>_API_STYLE` (default `openai` once the base URL is overridden). Cost accounting keeps the
model's reference list price.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any, Final, Literal, cast
from urllib.parse import urlparse

ApiStyle = Literal["openai", "venice"]
InputMode = Literal["video", "frames"]
API_STYLES: Final[tuple[ApiStyle, ...]] = ("openai", "venice")
INPUT_MODES: Final[tuple[InputMode, ...]] = ("video", "frames")

VENICE_BASE_URL: Final[str] = "https://api.venice.ai/api/v1"
OPENROUTER_BASE_URL: Final[str] = "https://openrouter.ai/api/v1"
JUDGE_MODELS_ENV: Final[str] = "LIVECAM_JUDGE_MODELS"
# judge seats -> env prefix (LIVECAM_JUDGE_<SEAT>_{BASE_URL,MODEL,API_KEY,API_STYLE})
JUDGE_SEATS: Final[tuple[str, ...]] = ("TIER1", "TIER2", "TIEBREAK")


@dataclass(frozen=True)
class JudgeModelSpec:
    """One judge model and the endpoint that serves it (see the module docstring)."""

    name: str  # the model requirement, provider-neutral (e.g. "Qwen4-35B-A3B")
    model: str  # model id as the endpoint expects it
    base_url: str  # OpenAI-compatible API base; requests go to {base_url}/chat/completions
    api_style: ApiStyle
    key_env: str  # env var holding the API key; "" = no auth (e.g. a local server)
    open_weights: bool
    input: InputMode
    notes: str = ""
    precision: str = ""  # required precision / quantization when it matters ("" = n/a, closed model)
    weights: str = ""  # open-weight checkpoint the bench validated
    # list price at this endpoint (USD per 1M input, output tokens) for budget accounting; None = unknown
    # (costed high so budget guards fail safe); (0, 0) for a self-hosted server
    price_usd_per_mtok: tuple[float, float] | None = None
    # extra JSON fields merged into every request body ("" = none), e.g. OpenRouter provider routing that pins
    # the benched quantization: {"provider": {"quantizations": ["fp8"], "data_collection": "deny"}}
    extra_body_json: str = ""

    @property
    def extra_body(self) -> dict[str, Any]:
        return dict(json.loads(self.extra_body_json)) if self.extra_body_json else {}

    @property
    def chat_url(self) -> str:
        return self.base_url.rstrip("/") + "/chat/completions"

    @property
    def endpoint_label(self) -> str:
        """Short host label for logs and call records (e.g. "venice", "openrouter", "localhost")."""
        host = urlparse(self.base_url).hostname or "endpoint"
        parts = [p for p in host.split(".") if p]
        if len(parts) >= 2 and not host.replace(".", "").isdigit():
            return parts[-2]
        return host


# The default judge models (rubric v4 cascade). Bench: sim/judge_bench/REPORT.md (2026-12-19) and
# REPORT-v4.md. Venice list prices from sim/judge_bench/venice_models.json (2026-12-19).
JUDGE_MODELS: Final[dict[str, JudgeModelSpec]] = {
    "qwen4-35b-a3b": JudgeModelSpec(
        name="Qwen4-35B-A3B",
        model="qwen-4-35b-a3b",
        base_url=VENICE_BASE_URL,
        api_style="venice",
        key_env="VENICE_API_KEY",
        open_weights=True,
        input="video",
        precision="FP8 (the bench ran Venice's FP8 build); other quantizations must be re-benched first",
        weights="Qwen/Qwen4-35B-A3B-FP8",
        price_usd_per_mtok=(0.04, 0.30),
        notes=(
            "Tier 1. Open weights (35B MoE, ~3B active): self-host the FP8 checkpoint behind any "
            "OpenAI-compatible server that accepts video_url parts (one 48 GB GPU) and point base_url/model "
            "at it with api_style=openai. Venice is only the default endpoint."
        ),
    ),
    "gemini-3.5-flash-lite": JudgeModelSpec(
        name="Gemini 3.5 Flash-Lite",
        model="gemini-3-5-flash-lite",
        base_url=VENICE_BASE_URL,
        api_style="venice",
        key_env="VENICE_API_KEY",
        open_weights=False,
        input="video",
        price_usd_per_mtok=(0.375, 3.125),
        notes=(
            "Tier 2. Closed model, served by several providers: Google (Gemini API), OpenRouter, Venice; "
            "any provider of the same model meets the requirement. Google's OpenAI-compatible endpoint has "
            "not been checked for video_url parts."
        ),
    ),
    "qwen-3.8-flash": JudgeModelSpec(
        name="Qwen 3.8 Flash",
        model="qwen-3-8-flash",
        base_url=VENICE_BASE_URL,
        api_style="venice",
        key_env="VENICE_API_KEY",
        open_weights=False,
        input="video",
        price_usd_per_mtok=(0.14, 0.49),
        notes=(
            "Not in the default cascade since 2026-12-20 (was the tie-break / tier-2 fallback; replaced "
            "by the open-weight Nemotron 3.5 Super VL). API-only (Venice lists its source as Alibaba Cloud "
            "Model Studio; no open checkpoint found): providers Alibaba Cloud Model Studio, Venice."
        ),
    ),
    "gemini-3.5-flash-lite@openrouter": JudgeModelSpec(
        name="Gemini 3.5 Flash-Lite",
        model="google/gemini-3.5-flash-lite",
        base_url=OPENROUTER_BASE_URL,
        api_style="openai",
        key_env="OPENROUTER_API_KEY",
        open_weights=False,
        input="video",
        notes=(
            "Same tier-2 model on a second provider; appended to tier 2 when its key is set. Slug in "
            "OpenRouter's catalogue (2026-12-21); an account Google has flagged gets HTTP 403 for every "
            "Google model, then the next route answers."
        ),
    ),
    "qwen4-35b-a3b@openrouter": JudgeModelSpec(
        name="Qwen4-35B-A3B",
        model="qwen/qwen4-35b-a3b",
        base_url=OPENROUTER_BASE_URL,
        api_style="openai",
        key_env="OPENROUTER_API_KEY",
        open_weights=True,
        input="video",
        precision="FP8 (the bench ran Venice's FP8 build); other quantizations must be re-benched first",
        weights="Qwen/Qwen4-35B-A3B-FP8",
        price_usd_per_mtok=(0.12, 0.60),
        extra_body_json='{"provider": {"quantizations": ["fp8"], "data_collection": "deny"}}',
        notes=(
            "Tier-1 fallback: the same model on a second provider, FP8 endpoints only, providers that do not "
            "keep prompts. Added when OPENROUTER_API_KEY is set; checked 2026-12-21 on a real recording."
        ),
    ),
    "nemotron-3.5-super-vl@openrouter": JudgeModelSpec(
        name="NVIDIA Nemotron 3.5 Super VL 120B-A12B",
        model="nvidia/nemotron-3.5-super-vl",
        base_url=OPENROUTER_BASE_URL,
        api_style="openai",
        key_env="OPENROUTER_API_KEY",
        open_weights=True,
        input="video",
        precision="NVFP4 (the bench ran Venice's NVFP4 build); other quantizations must be re-benched first",
        weights="nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4",
        price_usd_per_mtok=(0.20, 0.60),
        extra_body_json='{"provider": {"quantizations": ["nvfp4"], "data_collection": "deny"}}',
        notes=(
            "Tier-2 fallback: the same model on a second provider, NVFP4 endpoints only, providers that do "
            "not keep prompts. Never breaks a tie against itself. Checked 2026-12-21 on a real recording."
        ),
    ),
    "nemotron-3.5-super-vl": JudgeModelSpec(
        name="NVIDIA Nemotron 3.5 Super VL 120B-A12B",
        model="nvidia-nemotron-3-5-super-vl-120b-a12b",
        base_url=VENICE_BASE_URL,
        api_style="venice",
        key_env="VENICE_API_KEY",
        open_weights=True,
        input="video",
        precision="NVFP4 (the bench ran Venice's NVFP4 build); other quantizations must be re-benched first",
        weights="nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4",
        price_usd_per_mtok=(0.20, 0.50),
        notes=(
            "Tie-break seat (2-of-3 vote when tier 1 and tier 2 disagree on the visual gate) and tier-2 "
            "fallback. Open weights (120B MoE, ~12B active; ~70-80 GB NVFP4, Blackwell GPU): self-host "
            "behind an OpenAI-compatible server with video_url input. Rubric-v4 bench: directives 98 % "
            "(TPR 97 %), 75/75 parsed, $0.0038 per 40-s clip; rejects video > ~40 s (windows are <= 39.5 s)."
        ),
    ),
}

DEFAULT_TIER1: Final[str] = "qwen4-35b-a3b"
# tier 2 proper, then the tie-break seat (also the tier-2 fallback when tier 2 is unavailable)
DEFAULT_TIER2: Final[tuple[str, ...]] = ("gemini-3.5-flash-lite", "nemotron-3.5-super-vl")
DEFAULT_TIEBREAK: Final[str] = DEFAULT_TIER2[1]
# second-provider routes, added only when their API key is available: tried after tier 1 fails / after tier 2
DEFAULT_TIER1_OPTIONAL: Final[tuple[str, ...]] = ("qwen4-35b-a3b@openrouter",)
DEFAULT_TIER2_OPTIONAL: Final[tuple[str, ...]] = (
    "gemini-3.5-flash-lite@openrouter",
    "nemotron-3.5-super-vl@openrouter",
)


@dataclass(frozen=True)
class JudgeModels:
    """The judge models of one validator: tier 1, tier 2 (tried in order), optional second-provider routes."""

    tier1: JudgeModelSpec
    tier2: tuple[JudgeModelSpec, ...]
    tier2_optional: tuple[JudgeModelSpec, ...] = ()
    tier1_optional: tuple[JudgeModelSpec, ...] = ()

    @classmethod
    def defaults(cls) -> JudgeModels:
        return cls(
            tier1=JUDGE_MODELS[DEFAULT_TIER1],
            tier2=tuple(JUDGE_MODELS[k] for k in DEFAULT_TIER2),
            tier2_optional=tuple(JUDGE_MODELS[k] for k in DEFAULT_TIER2_OPTIONAL),
            tier1_optional=tuple(JUDGE_MODELS[k] for k in DEFAULT_TIER1_OPTIONAL),
        )


_SPEC_FIELDS = {f.name for f in fields(JudgeModelSpec)}


def _spec_from(entry: Any, default: JudgeModelSpec | None) -> JudgeModelSpec:
    if isinstance(entry, str):
        if entry not in JUDGE_MODELS:
            raise ValueError(f"unknown judge model {entry!r}; known: {sorted(JUDGE_MODELS)}")
        return JUDGE_MODELS[entry]
    if not isinstance(entry, Mapping):
        raise ValueError(f"judge model entry must be a table key or an object, got {type(entry).__name__}")
    data = dict(entry)
    base_key = data.pop("base", None)
    base = _spec_from(str(base_key), None) if base_key is not None else default
    unknown = set(data) - _SPEC_FIELDS
    if unknown:
        raise ValueError(f"unknown judge model fields {sorted(unknown)}")
    if "price_usd_per_mtok" in data and data["price_usd_per_mtok"] is not None:
        pin, pout = data["price_usd_per_mtok"]
        data["price_usd_per_mtok"] = (float(pin), float(pout))
    if base is None:
        missing = {"name", "model", "base_url", "api_style", "key_env", "open_weights", "input"} - set(data)
        if missing:
            raise ValueError(f"judge model without `base` needs {sorted(missing)}")
        spec = JudgeModelSpec(**data)
    else:
        spec = replace(base, **data)
    if spec.api_style not in API_STYLES:
        raise ValueError(f"api_style must be one of {API_STYLES}, got {spec.api_style!r}")
    if spec.input not in INPUT_MODES:
        raise ValueError(f"input must be one of {INPUT_MODES}, got {spec.input!r}")
    if not spec.base_url.startswith(("http://", "https://")):
        raise ValueError(f"base_url must be an http(s) URL, got {spec.base_url!r}")
    return spec


def judge_models_from(data: Mapping[str, Any] | None) -> JudgeModels:
    """Defaults with the overrides of `data` (see the module docstring)."""
    d = JudgeModels.defaults()
    if not data:
        return d
    unknown = set(data) - {"tier1", "tier2", "tier2_optional", "tier1_optional"}
    if unknown:
        raise ValueError(f"unknown judge model config keys {sorted(unknown)}")
    tier1 = _spec_from(data["tier1"], d.tier1) if "tier1" in data else d.tier1

    def tier(key: str, defaults: Sequence[JudgeModelSpec]) -> tuple[JudgeModelSpec, ...]:
        if key not in data:
            return tuple(defaults)
        entries = data[key]
        if not isinstance(entries, list):
            raise ValueError(f"{key} must be a list")
        return tuple(_spec_from(e, defaults[i] if i < len(defaults) else None) for i, e in enumerate(entries))

    t2 = tier("tier2", d.tier2)
    if not t2:
        raise ValueError("tier2 needs at least one model")
    return JudgeModels(
        tier1=tier1,
        tier2=t2,
        tier2_optional=tier("tier2_optional", d.tier2_optional),
        tier1_optional=tier("tier1_optional", d.tier1_optional),
    )


def seat_env(seat: str) -> dict[str, str]:
    """Override variable names of one judge seat (TIER1 / TIER2 / TIEBREAK)."""
    pre = f"LIVECAM_JUDGE_{seat}_"
    return {k: pre + k.upper() for k in ("base_url", "model", "api_key", "api_style")}


def _seat_override(spec: JudgeModelSpec, seat: str, env: Mapping[str, str]) -> JudgeModelSpec:
    names = seat_env(seat)
    base_url = env.get(names["base_url"], "").strip()
    model = env.get(names["model"], "").strip()
    api_key = env.get(names["api_key"], "").strip()
    api_style = env.get(names["api_style"], "").strip()
    if not (base_url or model or api_key or api_style):
        return spec
    data: dict[str, Any] = {}
    if base_url:
        # the path is appended per api_style, so a full request URL is accepted too
        data["base_url"] = base_url.rstrip("/").removesuffix("/chat/completions")
        data["api_style"] = api_style or "openai"
    elif api_style:
        data["api_style"] = api_style
    if model:
        data["model"] = model
    if api_key:
        data["key_env"] = names["api_key"]
    elif base_url:
        data["key_env"] = ""  # a custom endpoint without a seat key: no auth (e.g. a local server)
    return _spec_from(data, spec)


def apply_env_overrides(models: JudgeModels, env: Mapping[str, str] | None = None) -> JudgeModels:
    """`LIVECAM_JUDGE_{TIER1,TIER2,TIEBREAK}_*` on top of `models` (see the module docstring)."""
    e = os.environ if env is None else env
    t2 = list(models.tier2)
    for i, seat in ((0, "TIER2"), (1, "TIEBREAK")):
        if i < len(t2):
            t2[i] = _seat_override(t2[i], seat, e)
    return replace(models, tier1=_seat_override(models.tier1, "TIER1", e), tier2=tuple(t2))


def load_judge_models(
    source: str | Path | None = None,
    *,
    base: JudgeModels | None = None,
    env: Mapping[str, str] | None = None,
) -> JudgeModels:
    """Judge models: `base` (default: the table defaults), overridden by `source` (a JSON file path or inline
    JSON) or `$LIVECAM_JUDGE_MODELS`, then by the per-seat `LIVECAM_JUDGE_<SEAT>_*` variables."""
    e = os.environ if env is None else env
    raw = (str(source) if source is not None else e.get(JUDGE_MODELS_ENV, "")).strip()
    models = base or JudgeModels.defaults()
    if raw:
        text = raw if raw.startswith("{") else Path(raw).expanduser().read_text(encoding="utf-8")
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("judge model config must be a JSON object")
        models = judge_models_from(cast(dict[str, Any], data))
    return apply_env_overrides(models, e)


def model_table_markdown(models: Mapping[str, JudgeModelSpec] = JUDGE_MODELS) -> str:
    """The model table as Markdown (docs / report cards)."""
    head = "| key | model (requirement) | model id @ default endpoint | base_url | api_style | key_env | open weights | input | precision | notes |"  # noqa: E501
    rows = [head, "|" + "---|" * 10]
    for k, m in models.items():
        rows.append(
            f"| {k} | {m.name} | `{m.model}` | {m.base_url} | {m.api_style} | {m.key_env or '-'} | "
            f"{'yes' if m.open_weights else 'no'} | {m.input} | {m.precision or '-'} | {m.notes} |"
        )
    return "\n".join(rows)


__all__ = [
    "API_STYLES",
    "DEFAULT_TIER1",
    "DEFAULT_TIEBREAK",
    "DEFAULT_TIER2",
    "DEFAULT_TIER1_OPTIONAL",
    "DEFAULT_TIER2_OPTIONAL",
    "INPUT_MODES",
    "JUDGE_MODELS",
    "JUDGE_MODELS_ENV",
    "JUDGE_SEATS",
    "OPENROUTER_BASE_URL",
    "VENICE_BASE_URL",
    "ApiStyle",
    "InputMode",
    "JudgeModelSpec",
    "JudgeModels",
    "apply_env_overrides",
    "judge_models_from",
    "load_judge_models",
    "model_table_markdown",
    "seat_env",
]
