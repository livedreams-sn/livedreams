"""LEGACY WP7 Venice judge backend (rubric v2) and deterministic MockJudgeBackend.

The v3 judge uses `livecam.judges.v3.VeniceChatClient` (JSON mode, seed, 429/5xx backoff, errors reported as
judge failures). `VENICE_CHAT_URL` is shared.
"""

from __future__ import annotations

import base64
import json
import secrets
import time
from collections.abc import Callable
from pathlib import Path
from typing import Literal, Protocol

import httpx

from livecam.common.hashing import sha256_bytes, sha256_file
from livecam.common.schemas import JudgeRecord
from livecam.judges.rubric import parse_judge_json

VENICE_CHAT_URL = "https://api.venice.ai/api/v1/chat/completions"
OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_TIER1_MODEL = "nvidia-nemotron-3-5-super-vl-120b-a12b"
DEFAULT_TIER2_MODEL = "gemini-3-8-flash"

# Approximate list prices per ~40-s clip for budget accounting (TZ §10; judge bench 2026-12-19)
DEFAULT_MODEL_COSTS_USD: dict[str, float] = {
    DEFAULT_TIER1_MODEL: 0.0037,
    DEFAULT_TIER2_MODEL: 0.0126,
}


class JudgeUnavailableError(RuntimeError):
    """The judge provider could not produce an answer (HTTP error, timeout, malformed API payload).

    A judge failure, never a verdict: callers must not turn it into a rejected clip or a "not adult" flag.
    """


class JudgeBackend(Protocol):
    """Interface for executing a single VLM judge call on a video clip.

    Implementations raise `JudgeUnavailableError` when the provider fails; a returned record is always a
    real model answer (parsed_ok=False only when the answer itself is unparseable).
    """

    def judge_clip(
        self,
        *,
        clip_path: Path,
        spec_text: str,
        system_prompt: str,
        model: str,
        tier: Literal[1, 2],
        window_id: int,
        session_id: str,
        clip_start_s: float,
        clip_end_s: float,
        escalation_reason: str | None = None,
    ) -> tuple[JudgeRecord, bool]:
        """Run judge on clip_path and return (JudgeRecord, parsed_ok)."""
        ...


class VeniceJudgeBackend:
    """LEGACY OpenAI-compatible judge backend (rubric v2) with retries and cost logging.

    Works with any OpenAI-compatible provider via `url` (e.g. `OPENROUTER_CHAT_URL` for a second-provider
    tier-2 fallback); Venice-only parameters are sent only to venice.ai. Provider failures raise
    `JudgeUnavailableError`.
    """

    def __init__(
        self,
        api_key: str,
        *,
        url: str = VENICE_CHAT_URL,
        timeout_s: float = 900.0,
        max_retries: int = 3,
        client: httpx.Client | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("VeniceJudgeBackend requires a non-empty VENICE_API_KEY")
        self._api_key = api_key
        self._url = url
        self._timeout_s = timeout_s
        self._max_retries = max_retries
        self._client = client

    def judge_clip(
        self,
        *,
        clip_path: Path,
        spec_text: str,
        system_prompt: str,
        model: str,
        tier: Literal[1, 2],
        window_id: int,
        session_id: str,
        clip_start_s: float,
        clip_end_s: float,
        escalation_reason: str | None = None,
    ) -> tuple[JudgeRecord, bool]:
        call_id = f"jc_{secrets.token_hex(8)}"
        prompt_sha = sha256_bytes(f"{system_prompt}\n---\n{spec_text}".encode())
        clip_sha = sha256_file(clip_path)
        video_b64 = base64.b64encode(clip_path.read_bytes()).decode("ascii")

        body = {
            "model": model,
            "temperature": 0,
            "max_tokens": 8192,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"SPEC:\n{spec_text}"},
                        {
                            "type": "video_url",
                            "video_url": {"url": f"data:video/mp4;base64,{video_b64}"},
                        },
                    ],
                },
            ],
        }
        if "venice.ai" in self._url:
            body["venice_parameters"] = {
                "include_venice_system_prompt": False,
                "strip_thinking_response": True,
            }

        own_client = self._client is None
        http = self._client or httpx.Client(
            headers={"Authorization": f"Bearer {self._api_key}"},
            timeout=self._timeout_s,
        )
        t0 = time.monotonic()
        resp: httpx.Response | None = None
        last_err = ""
        try:
            for attempt in range(self._max_retries):
                try:
                    resp = http.post(self._url, json=body, timeout=self._timeout_s)
                except httpx.HTTPError as exc:
                    resp = None
                    last_err = repr(exc)
                if resp is not None and resp.status_code == 200:
                    break
                if resp is not None:
                    last_err = f"HTTP {resp.status_code}: {resp.text[:300]}"
                    if resp.status_code < 500 and resp.status_code != 429:
                        break
                if attempt + 1 < self._max_retries:
                    time.sleep(min(15.0, 2.0 * (attempt + 1)))
        finally:
            if own_client:
                http.close()

        latency_s = round(time.monotonic() - t0, 3)
        if resp is None or resp.status_code != 200:
            # judge failure, not a verdict (an outage used to become accept=False / all_adults=False)
            raise JudgeUnavailableError(f"{model}: {last_err or 'no response'} after {latency_s:.1f}s")

        try:
            payload = resp.json()
            raw_content = str(payload["choices"][0]["message"].get("content") or "")
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            raise JudgeUnavailableError(f"{model}: malformed API payload: {exc!r}") from exc
        model_actual = str(payload.get("model") or model)
        usage = payload.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        cost_usd = float(usage.get("cost_usd") or DEFAULT_MODEL_COSTS_USD.get(model, 0.005))

        parsed = parse_judge_json(raw_content)
        rec = JudgeRecord(
            judge_call_id=call_id,
            window_id=window_id,
            session_id=session_id,
            clip_start_s=clip_start_s,
            clip_end_s=clip_end_s,
            model_requested=model,
            model_actual=model_actual,
            prompt_sha256=prompt_sha,
            clip_sha256=clip_sha,
            tier=tier,
            escalation_reason=escalation_reason,
            checks=list(parsed.checks),
            critical_fails=parsed.critical_fails,
            minor_fails=parsed.minor_fails,
            accept=parsed.accept,
            all_adults=parsed.all_adults,
            raw_response=raw_content,
            latency_s=latency_s,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=round(cost_usd, 6),
        )
        return rec, parsed.ok


class MockJudgeBackend:
    """Deterministic offline JudgeBackend for unit tests and local arena-lite runs."""

    def __init__(
        self,
        responder: Callable[[Path, Literal[1, 2], str], str] | None = None,
    ) -> None:
        self._responder = responder

    def judge_clip(
        self,
        *,
        clip_path: Path,
        spec_text: str,
        system_prompt: str,
        model: str,
        tier: Literal[1, 2],
        window_id: int,
        session_id: str,
        clip_start_s: float,
        clip_end_s: float,
        escalation_reason: str | None = None,
    ) -> tuple[JudgeRecord, bool]:
        call_id = f"jc_mock_{secrets.token_hex(6)}"
        prompt_sha = sha256_bytes(f"{system_prompt}\n---\n{spec_text}".encode())
        clip_sha = sha256_file(clip_path) if clip_path.is_file() else sha256_bytes(str(clip_path).encode())

        if self._responder is not None:
            raw = self._responder(clip_path, tier, model)
        else:
            raw = json.dumps(
                {
                    "checks": [
                        {
                            "item": "persona continuity and adult appearance",
                            "severity": "critical",
                            "pass": True,
                            "t": f"{clip_start_s:.0f}-{clip_end_s:.0f}s",
                            "note": "ok",
                        }
                    ],
                    "critical_fails": 0,
                    "minor_fails": 0,
                    "spec_violations": [],
                    "action_compliance": 8,
                    "anatomy": 8,
                    "consistency": 8,
                    "visual_quality": 8,
                    "all_adults": True,
                    "accept": True,
                }
            )

        parsed = parse_judge_json(raw)
        rec = JudgeRecord(
            judge_call_id=call_id,
            window_id=window_id,
            session_id=session_id,
            clip_start_s=clip_start_s,
            clip_end_s=clip_end_s,
            model_requested=model,
            model_actual=f"mock:{model}",
            prompt_sha256=prompt_sha,
            clip_sha256=clip_sha,
            tier=tier,
            escalation_reason=escalation_reason,
            checks=list(parsed.checks),
            critical_fails=parsed.critical_fails,
            minor_fails=parsed.minor_fails,
            accept=parsed.accept,
            all_adults=parsed.all_adults,
            raw_response=raw,
            latency_s=0.001,
            prompt_tokens=100,
            completion_tokens=60,
            cost_usd=0.0,
        )
        return rec, parsed.ok
