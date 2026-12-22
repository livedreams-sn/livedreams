"""Models used by the tape factory, configured as MODEL + endpoint, never as a provider.

The validator standard is a model id per role (:data:`SCORING_STANDARD`). Where a validator reaches the model
is its own choice: every role is a :class:`ModelEndpoint` with

- ``model`` — the model id sent to the endpoint (the part the standard pins);
- ``base_url`` + ``api_style`` — any server that speaks that API style and serves that model;
- ``key_env`` — the environment variable holding the API key ("" = no auth, e.g. a local server);
- ``open_weights`` / ``notes`` — whether the model can be self-hosted at all, and how;
- ``extra_body`` — server dialect extensions merged into every request body (data, not code).

API styles:

- ``openai-chat`` — ``POST {base_url}/chat/completions`` (Bearer key), OpenAI chat body, JSON mode.
- ``openai-images`` — ``POST {base_url}/images/generations`` (Bearer key), body ``{model, prompt, n: 1,
  size: "WxH", response_format: "b64_json", seed, negative_prompt}``, answer ``data[0].b64_json``.
- ``image-generate`` — ``POST {base_url}/image/generate`` (Bearer key), body ``{model, prompt,
  negative_prompt, width, height, seed}``, answer ``{"images": [<base64>]}``.
- ``elevenlabs-tts`` — ``POST {base_url}/text-to-speech/{voice_id}?output_format=pcm_<rate>`` (``xi-api-key``
  header), body ``{text, model_id, voice_settings}``, answer raw s16le PCM.

Defaults (our choice of hosts, not a requirement) live in ``livecam/tapes/models.json``. Override them per
role with a JSON file of the same shape (``--models <file>`` or ``LIVECAM_TAPE_MODELS=<file>``) and/or with
the environment variables of ``livecam/validator-manifest.json`` (``override_env``, :data:`ENV_OVERRIDES`):
``LIVECAM_{DIALOGUE,PORTRAIT,TTS}_BASE_URL`` / ``_MODEL``, and the key in
``LIVECAM_{DIALOGUE,PORTRAIT}_API_KEY`` (default ``VENICE_API_KEY``) or ``ELEVENLABS_API_KEY``. Base URLs may
include the API path (``.../v1/chat/completions``); it is stripped. The manifest's api_style names are
accepted as aliases.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ApiStyle = Literal["openai-chat", "openai-images", "image-generate", "elevenlabs-tts"]
Role = Literal["dialogue", "portrait", "tts"]
ROLES: tuple[Role, ...] = ("dialogue", "portrait", "tts")

DEFAULT_MODELS_FILE = Path(__file__).resolve().parent / "models.json"
MODELS_ENV = "LIVECAM_TAPE_MODELS"

# API styles a role may use.
ROLE_STYLES: dict[Role, frozenset[str]] = {
    "dialogue": frozenset({"openai-chat"}),
    "portrait": frozenset({"openai-images", "image-generate"}),
    "tts": frozenset({"elevenlabs-tts"}),
}

# Environment overrides per role, the names of livecam/validator-manifest.json `override_env`. `api_key` names
# the variable holding the key; when it is set it replaces the role's default `key_env`.
ENV_OVERRIDES: dict[Role, dict[str, str]] = {
    "dialogue": {
        "base_url": "LIVECAM_DIALOGUE_BASE_URL",
        "model": "LIVECAM_DIALOGUE_MODEL",
        "api_key": "LIVECAM_DIALOGUE_API_KEY",
    },
    "portrait": {
        "base_url": "LIVECAM_PORTRAIT_BASE_URL",
        "model": "LIVECAM_PORTRAIT_MODEL",
        "api_key": "LIVECAM_PORTRAIT_API_KEY",
    },
    "tts": {
        "base_url": "LIVECAM_TTS_BASE_URL",
        "model": "LIVECAM_TTS_MODEL",
        "api_key": "ELEVENLABS_API_KEY",
    },
}

# api_style names used in livecam/validator-manifest.json -> ours
API_STYLE_ALIASES: dict[str, str] = {
    "openai-chat-completions": "openai-chat",
    "openai-images-generations": "openai-images",
    "venice-image-generate": "image-generate",
    "elevenlabs-text-to-speech": "elevenlabs-tts",
}
# API paths a base URL may carry (they are appended per api_style, so they are stripped)
_API_PATHS = ("/chat/completions", "/images/generations", "/image/generate", "/text-to-speech")

# `extra_body` fields only the default provider (Venice) understands
PROVIDER_FIELDS = ("venice_parameters", "safe_mode", "hide_watermark")

# The validator standard for scoring windows: the model per role (owner decision 2026-12-20). Every validator
# must make scoring tapes with exactly these models; where they are served is free.
SCORING_STANDARD: dict[Role, str] = {
    "dialogue": "deepseek-v4-1-flash",
    "portrait": "qwen-image-3",
    "tts": "eleven_v4_turbo",
}


class NonStandardModelError(ValueError):
    """A scoring window was asked to use a model that is not the validator standard."""


class ModelEndpoint(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str = Field(min_length=1)
    base_url: str
    api_style: ApiStyle
    key_env: str = ""
    open_weights: bool = False
    notes: str = ""
    extra_body: dict[str, Any] = Field(default_factory=dict)

    @field_validator("base_url")
    @classmethod
    def _url(cls, v: str) -> str:
        v = v.strip().rstrip("/")
        for path in _API_PATHS:
            v = v.removesuffix(path)
        if not v.startswith(("http://", "https://")):
            raise ValueError(f"base_url must be an http(s) URL, got {v!r}")
        return v

    @field_validator("api_style", mode="before")
    @classmethod
    def _style_alias(cls, v: Any) -> Any:
        return API_STYLE_ALIASES.get(v, v) if isinstance(v, str) else v

    @field_validator("key_env")
    @classmethod
    def _env_name(cls, v: str) -> str:
        v = v.strip()
        if v and not v.replace("_", "").isalnum():
            raise ValueError(f"key_env must be an environment variable name, got {v!r}")
        return v

    def url(self, path: str) -> str:
        return f"{self.base_url}/{path.lstrip('/')}"

    def describe(self) -> dict[str, Any]:
        """What a tape records about the model (no host, no key)."""
        return {"model": self.model, "api_style": self.api_style, "open_weights": self.open_weights}


class TapeModels(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    dialogue: ModelEndpoint
    portrait: ModelEndpoint
    tts: ModelEndpoint

    @model_validator(mode="after")
    def _styles(self) -> TapeModels:
        for role in ROLES:
            ep: ModelEndpoint = getattr(self, role)
            if ep.api_style not in ROLE_STYLES[role]:
                raise ValueError(
                    f"{role}: api_style {ep.api_style!r} not usable for this role "
                    f"(one of {sorted(ROLE_STYLES[role])})"
                )
        return self

    def endpoint(self, role: Role) -> ModelEndpoint:
        ep: ModelEndpoint = getattr(self, role)
        return ep

    def standard_problems(self) -> list[str]:
        """Roles whose configured model is not the scoring standard."""
        return [
            f"{role}: model {self.endpoint(role).model!r} is not the standard {SCORING_STANDARD[role]!r}"
            for role in ROLES
            if self.endpoint(role).model != SCORING_STANDARD[role]
        ]


def _read(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: tape model config must be a JSON object")
    return data


def parse_model_config(
    override: Mapping[str, Any] | None = None, *, base: Mapping[str, Any] | None = None
) -> TapeModels:
    """Defaults (``base`` or models.json) with a partial per-role override:
    ``{"dialogue": {"base_url": ...}}`` replaces only the given fields of that role (``extra_body`` is
    replaced as a whole)."""
    raw = dict(base) if base is not None else _read(DEFAULT_MODELS_FILE)
    merged: dict[str, Any] = {}
    for role in ROLES:
        fields = dict(raw.get(role) or {})
        if override and override.get(role) is not None:
            ov = override[role]
            if not isinstance(ov, Mapping):
                raise ValueError(f"override for {role!r} must be an object")
            home = str(fields.get("base_url", "")).rstrip("/")
            fields.update(ov)
            if "extra_body" not in ov and ModelEndpoint.model_validate(fields).base_url != home:
                # request fields of our default provider mean nothing (or an error) on another server
                fields["extra_body"] = {
                    k: v for k, v in (fields.get("extra_body") or {}).items() if k not in PROVIDER_FIELDS
                }
        merged[role] = fields
    if override:
        unknown = set(override) - {*ROLES, "version", "note"}
        if unknown:
            raise ValueError(f"unknown roles in tape model config: {sorted(unknown)}")
    return TapeModels.model_validate(merged)


@lru_cache(maxsize=1)
def default_models() -> TapeModels:
    return parse_model_config()


def env_overrides(environ: Mapping[str, str] | None = None) -> dict[str, dict[str, str]]:
    """Per-role field overrides from the manifest's environment variables (unset / empty ones ignored)."""
    env = os.environ if environ is None else environ
    out: dict[str, dict[str, str]] = {}
    for role, names in ENV_OVERRIDES.items():
        fields = {f: env[names[f]].strip() for f in ("base_url", "model") if env.get(names[f], "").strip()}
        if env.get(names["api_key"], "").strip():
            fields["key_env"] = names["api_key"]
        if fields:
            out[role] = fields
    return out


def load_model_config(
    path: Path | str | None = None, *, environ: Mapping[str, str] | None = None
) -> TapeModels:
    """Defaults, overridden by `path` (or the file named by LIVECAM_TAPE_MODELS), then by the manifest's
    environment variables (:data:`ENV_OVERRIDES`)."""
    env = os.environ if environ is None else environ
    src = path or env.get(MODELS_ENV, "")
    raw: dict[str, Any] = {}
    if src:
        raw = _read(Path(src))
    over = env_overrides(env)
    if not raw and not over:
        return default_models()
    merged: dict[str, Any] = {r: {**dict(raw.get(r) or {}), **over.get(r, {})} for r in ROLES}
    return parse_model_config(merged)


def resolve_api_key(endpoint: ModelEndpoint, explicit: Mapping[str, str] | None = None) -> str:
    """The endpoint's key: `explicit[key_env]`, else the environment, else `.env` in the working directory.
    "" when the endpoint needs no key."""
    name = endpoint.key_env
    if not name:
        return ""
    if explicit and explicit.get(name, "").strip():
        return explicit[name].strip()
    if os.environ.get(name, "").strip():
        return os.environ[name].strip()
    env_file = Path(".env")
    if env_file.is_file():
        from dotenv import dotenv_values

        value = dotenv_values(env_file).get(name) or ""
        if value.strip():
            return value.strip()
    return ""


def require_api_key(endpoint: ModelEndpoint, explicit: Mapping[str, str] | None = None) -> str:
    key = resolve_api_key(endpoint, explicit)
    if endpoint.key_env and not key:
        raise ValueError(f"model {endpoint.model!r} needs an API key in ${endpoint.key_env}")
    return key
