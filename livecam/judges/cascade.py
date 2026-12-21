"""LEGACY WP7 Tier 1 (Nemotron) -> Tier 2 (Gemini) rubric-v2 judge cascade with audit & JSONL logging.

Superseded by `livecam.judges.v3.JudgeV3Cascade` (judge bench 2026-12-19: rubric v2 reached 47-94 % directive
accuracy and let Gemini 3.5 Flash Lite be prompt-injected; Nemotron returns HTTP 400 for clips > 40 s, which
which used to be recorded as a critical fail). Kept only because the orchestrator still imports it.
Provider failures (`JudgeUnavailableError` from the backend) are judge failures: tier 2 / the configured
fallback providers are tried, and if no tier produced an answer `evaluate_window` raises
`JudgeUnavailableError` instead of returning a reject. `should_audit_window` and
`EscalationAnomalyTracker` are shared with v3.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from livecam.common.schemas import JudgeRecord
from livecam.judges.rubric import select_rubric_prompt
from livecam.judges.venice import (
    DEFAULT_TIER1_MODEL,
    DEFAULT_TIER2_MODEL,
    JudgeBackend,
    JudgeUnavailableError,
)
from livecam.obs.logger import ObsLogger

DEFAULT_AUDIT_RATE = 0.10


def should_audit_window(
    window_seed: str, session_id: str, clip_start_s: float, rate: float = DEFAULT_AUDIT_RATE
) -> bool:
    """Deterministic seeded 10% audit trigger (unknown before window close)."""
    key = f"{window_seed}:{session_id}:{clip_start_s:.2f}".encode()
    bucket = int.from_bytes(hashlib.sha256(key).digest()[:4], "big") / float(2**32)
    return bucket < rate


@dataclass
class EscalationAnomalyTracker:
    """Tracks per-artifact Tier 1 unparsed rate & T1/T2 disagreement to catch escalation gaming (#18)."""

    total_calls: dict[str, int] | None = None
    unparsed_calls: dict[str, int] | None = None
    audit_calls: dict[str, int] | None = None
    audit_disagreements: dict[str, int] | None = None

    def __post_init__(self) -> None:
        self.total_calls = {} if self.total_calls is None else self.total_calls
        self.unparsed_calls = {} if self.unparsed_calls is None else self.unparsed_calls
        self.audit_calls = {} if self.audit_calls is None else self.audit_calls
        self.audit_disagreements = {} if self.audit_disagreements is None else self.audit_disagreements

    def record(
        self,
        artifact_id: str,
        *,
        t1_ok: bool,
        t1_accept: bool,
        t2_accept: bool | None,
    ) -> None:
        assert self.total_calls is not None
        assert self.unparsed_calls is not None
        assert self.audit_calls is not None
        assert self.audit_disagreements is not None
        self.total_calls[artifact_id] = self.total_calls.get(artifact_id, 0) + 1
        if not t1_ok:
            self.unparsed_calls[artifact_id] = self.unparsed_calls.get(artifact_id, 0) + 1
        if t2_accept is not None:
            self.audit_calls[artifact_id] = self.audit_calls.get(artifact_id, 0) + 1
            if t1_accept != t2_accept:
                self.audit_disagreements[artifact_id] = self.audit_disagreements.get(artifact_id, 0) + 1

    def unparsed_rate(self, artifact_id: str) -> float:
        assert self.total_calls is not None and self.unparsed_calls is not None
        tot = self.total_calls.get(artifact_id, 0)
        return self.unparsed_calls.get(artifact_id, 0) / tot if tot > 0 else 0.0

    def disagreement_rate(self, artifact_id: str) -> float:
        assert self.audit_calls is not None and self.audit_disagreements is not None
        aud = self.audit_calls.get(artifact_id, 0)
        return self.audit_disagreements.get(artifact_id, 0) / aud if aud > 0 else 0.0

    def should_force_tier2(self, challenger_id: str, king_id: str, *, min_calls: int = 3) -> tuple[bool, str]:
        """Return (force_tier2, reason) if challenger exhibits anomalous Tier 1 behavior."""
        assert self.total_calls is not None and self.audit_calls is not None
        if self.total_calls.get(challenger_id, 0) < min_calls:
            return False, ""
        c_unp = self.unparsed_rate(challenger_id)
        k_unp = self.unparsed_rate(king_id)
        if c_unp > k_unp + 0.10:
            return True, f"unparsed_rate anomaly: challenger={c_unp:.2f} > king={k_unp:.2f}+0.10"
        if self.audit_calls.get(challenger_id, 0) >= min_calls:
            c_dis = self.disagreement_rate(challenger_id)
            k_dis = self.disagreement_rate(king_id)
            if c_dis > max(0.15, 2.0 * k_dis):
                return True, f"t1_t2_disagreement anomaly: challenger={c_dis:.2f} > 2*king({k_dis:.2f})"
        return False, ""


@dataclass(frozen=True)
class CascadeOutcome:
    """Final verdict for a clip window after Tier 1 and optional Tier 2 escalation.

    When tier 1 was unavailable (provider error) and tier 2 answered, `tier1_unavailable` is True and
    `tier1` holds the tier-2 record (kept non-optional for existing callers). `judge_errors` lists provider
    failures that were absorbed by fallbacks.
    """

    tier1: JudgeRecord
    tier2: JudgeRecord | None
    king_tier2: JudgeRecord | None
    final: JudgeRecord
    escalated: bool
    escalation_reason: str | None
    judge_errors: tuple[str, ...] = ()
    tier1_unavailable: bool = False


@dataclass(frozen=True)
class _ClipCall:
    clip_path: Path
    spec_text: str
    system_prompt: str
    window_id: int
    session_id: str
    clip_start_s: float
    clip_end_s: float


class JudgeCascade:
    """LEGACY: implements the 4 WP7 escalation rules and persists raw JudgeRecords to JSONL.

    Use `livecam.judges.v3.JudgeV3Cascade` for new code: this class sends the whole clip (no <= 40-s
    slicing). Tier 2 can run on another provider (`tier2_backend`, e.g. `VeniceJudgeBackend(key,
    url=OPENROUTER_CHAT_URL)`), with further `(backend, model)` fallbacks tried in order when a tier-2
    provider fails. If neither tier answers, `evaluate_window` raises `JudgeUnavailableError` (a judge
    failure the caller must not score as a reject).
    """

    def __init__(
        self,
        backend: JudgeBackend,
        *,
        tier1_model: str = DEFAULT_TIER1_MODEL,
        tier2_model: str = DEFAULT_TIER2_MODEL,
        audit_rate: float = DEFAULT_AUDIT_RATE,
        records_path: Path | None = None,
        logger: ObsLogger | None = None,
        tier2_backend: JudgeBackend | None = None,
        tier2_fallbacks: Sequence[tuple[JudgeBackend, str]] = (),
    ) -> None:
        self._backend = backend
        self.tier1_model = tier1_model
        self.tier2_model = tier2_model
        self.audit_rate = audit_rate
        self._records_path = records_path
        self._logger = logger
        self._tier2_routes: tuple[tuple[JudgeBackend, str], ...] = (
            (tier2_backend or backend, tier2_model),
            *tuple(tier2_fallbacks),
        )

    def _call(
        self,
        backend: JudgeBackend,
        model: str,
        tier: Literal[1, 2],
        c: _ClipCall,
        escalation_reason: str | None,
        errors: list[str],
    ) -> tuple[JudgeRecord, bool] | None:
        try:
            rec, ok = backend.judge_clip(
                clip_path=c.clip_path,
                spec_text=c.spec_text,
                system_prompt=c.system_prompt,
                model=model,
                tier=tier,
                window_id=c.window_id,
                session_id=c.session_id,
                clip_start_s=c.clip_start_s,
                clip_end_s=c.clip_end_s,
                escalation_reason=escalation_reason,
            )
        except JudgeUnavailableError as exc:
            errors.append(f"tier{tier} {exc}"[:400])
            if self._logger is not None:
                self._logger.log(
                    "judges",
                    "judges.call.completed",
                    level="warning",
                    window_id=c.window_id,
                    session_id=c.session_id,
                    reason=f"tier {tier} {model} unavailable (judge failure, not a verdict)",
                    inputs={
                        "tier": tier,
                        "model_actual": model,
                        "status": "unavailable",
                        "error": str(exc)[:300],
                    },
                )
            return None
        self._record(rec)
        return rec, ok

    def _tier2(self, c: _ClipCall, reason: str, errors: list[str]) -> tuple[JudgeRecord, bool] | None:
        for backend, model in self._tier2_routes:
            out = self._call(backend, model, 2, c, reason, errors)
            if out is not None:
                return out
        return None

    def evaluate_window(
        self,
        *,
        clip_path: Path,
        spec_text: str,
        window_id: int,
        window_seed: str,
        session_id: str,
        clip_start_s: float,
        clip_end_s: float,
        king_tier1_accept: bool | None = None,
        king_clip_path: Path | None = None,
        king_session_id: str | None = None,
        force_tier2: bool = False,
    ) -> CascadeOutcome:
        """Run Tier 1 and escalate to Tier 2 per WP7 rules (a/b/c/d + anomaly override).

        Raises `JudgeUnavailableError` when no tier produced an answer (provider outage).
        """
        c = _ClipCall(
            clip_path=clip_path,
            spec_text=spec_text,
            system_prompt=select_rubric_prompt(window_seed),
            window_id=window_id,
            session_id=session_id,
            clip_start_s=clip_start_s,
            clip_end_s=clip_end_s,
        )
        errors: list[str] = []
        t1 = self._call(self._backend, self.tier1_model, 1, c, None, errors)
        t1_rec, t1_ok = t1 if t1 is not None else (None, False)

        reason: str
        if force_tier2:
            reason = "anomaly_force_tier2"
        elif t1_rec is None:
            reason = "tier1_unavailable"
        elif not t1_ok:
            reason = "tier1_unparsed"
        elif not t1_rec.accept or t1_rec.critical_fails > 0:
            reason = "tier1_critical_fail"
        elif king_tier1_accept is not None and king_tier1_accept != t1_rec.accept:
            reason = "king_challenger_disagreement"
        elif should_audit_window(window_seed, session_id, clip_start_s, rate=self.audit_rate):
            reason = "random_10pct_audit"
        else:
            return CascadeOutcome(
                tier1=t1_rec,
                tier2=None,
                king_tier2=None,
                final=t1_rec,
                escalated=False,
                escalation_reason=None,
            )

        t2 = self._tier2(c, reason, errors)
        t2_rec, t2_ok = t2 if t2 is not None else (None, False)
        if t1_rec is None and t2_rec is None:
            raise JudgeUnavailableError(
                f"no judge answer for session {session_id} window {window_id}: " + "; ".join(errors)
            )

        # WP7 rule: escalation always re-judges BOTH sides when comparing against king
        king_t2_rec: JudgeRecord | None = None
        if king_clip_path is not None and king_session_id is not None:
            king_c = _ClipCall(
                clip_path=king_clip_path,
                spec_text=spec_text,
                system_prompt=c.system_prompt,
                window_id=window_id,
                session_id=king_session_id,
                clip_start_s=clip_start_s,
                clip_end_s=clip_end_s,
            )
            king_t2 = self._tier2(king_c, f"paired_rejudge:{reason}", errors)
            king_t2_rec = king_t2[0] if king_t2 is not None else None

        if t2_rec is not None and (t2_ok or t1_rec is None):
            final = t2_rec
        else:
            assert t1_rec is not None
            final = t1_rec  # tier 2 unparsed or unavailable: keep tier 1's real answer
        if self._logger is not None:
            self._logger.log(
                "judges",
                "judges.cascade.escalated",
                window_id=window_id,
                session_id=session_id,
                judge_call_id=final.judge_call_id,
                reason=f"escalated to tier 2: {reason}",
                inputs={
                    "escalation_reason": reason,
                    "tier1_accept": t1_rec.accept if t1_rec is not None else None,
                    "tier2_accept": t2_rec.accept if t2_rec is not None else None,
                    "judge_errors": errors,
                },
            )
        return CascadeOutcome(
            tier1=t1_rec if t1_rec is not None else final,
            tier2=t2_rec,
            king_tier2=king_t2_rec,
            final=final,
            escalated=True,
            escalation_reason=reason,
            judge_errors=tuple(errors),
            tier1_unavailable=t1_rec is None,
        )

    def _record(self, rec: JudgeRecord) -> None:
        if self._records_path is not None:
            self._records_path.parent.mkdir(parents=True, exist_ok=True)
            with self._records_path.open("a", encoding="utf-8") as f:
                f.write(rec.model_dump_json(by_alias=True) + "\n")
        if self._logger is not None:
            self._logger.log(
                "judges",
                "judges.call.completed",
                window_id=rec.window_id,
                session_id=rec.session_id,
                judge_call_id=rec.judge_call_id,
                reason=f"tier {rec.tier} {rec.model_actual} accept={rec.accept}",
                inputs={
                    "tier": rec.tier,
                    "model_actual": rec.model_actual,
                    "accept": rec.accept,
                    "critical_fails": rec.critical_fails,
                    "latency_s": rec.latency_s,
                    "cost_usd": rec.cost_usd,
                },
            )
