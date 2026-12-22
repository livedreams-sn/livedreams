"""What a full validator still has to configure before it can run a window: names only, never values.

Without this check a missing key shows up only when the first miner arrives, in the middle of a window, one
key at a time. Every key is looked up where the code will read it, so overridden models ask for their own key
and a self-hosted endpoint without authentication asks for none."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path


def read_environment(env_file: Path | None = None) -> dict[str, str]:
    """The process environment on top of `env_file` (default: `.env` in the working directory)."""
    from dotenv import dotenv_values

    path = env_file if env_file is not None else Path(".env")
    values = {k: v for k, v in dotenv_values(path).items() if v} if path.is_file() else {}
    return {**values, **{k: v for k, v in os.environ.items() if v.strip()}}


def missing_settings(env: Mapping[str, str]) -> list[str]:
    """Environment variables a full validator needs and `env` does not have, with what each is for."""

    def has(name: str) -> bool:
        return bool(env.get(name, "").strip())

    needed: dict[str, list[str]] = {}
    broken: list[str] = []

    def need(name: str, purpose: str) -> None:
        if name and not has(name) and purpose not in needed.setdefault(name, []):
            needed[name].append(purpose)

    if not has("LIVECAM_S3_ENDPOINT_URL"):
        need("R2_ACCOUNT_ID", "storage; or LIVECAM_S3_ENDPOINT_URL for another S3 store")
    need("R2_ACCESS_KEY_ID", "storage")
    need("R2_SECRET_ACCESS_KEY", "storage")
    need("R2_BUCKET_ARTIFACTS", "private bucket")
    need("R2_BUCKET_PUBLIC", "public bucket")
    need("LIUM_API_KEY", "GPU nodes")

    from livecam.tapes.models import ROLES, load_model_config

    try:
        tapes = load_model_config(environ=env)
        for role in ROLES:
            need(tapes.endpoint(role).key_env, f"tapes: {role}")
    except (OSError, ValueError) as exc:
        broken.append(f"tape models: {exc}")

    from livecam.judges.models import load_judge_models

    try:
        judges = load_judge_models(env=env)
        need(judges.tier1.key_env, "judge: tier 1")
        for i, spec in enumerate(judges.tier2):
            need(spec.key_env, "judge: tier 2" if i == 0 else "judge: tie-break")
    except (OSError, ValueError) as exc:
        broken.append(f"judge models: {exc}")
    return [f"{name} ({', '.join(purposes)})" for name, purposes in needed.items()] + broken
