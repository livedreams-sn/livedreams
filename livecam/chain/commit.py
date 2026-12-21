"""WP1 Miner on-chain commitment builder & submitter (TZ §5.1, ADR-001)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from livecam.common.schemas import ChainCommitV2


@dataclass(frozen=True)
class CommitSubmissionResult:
    commit: ChainCommitV2
    payload_bytes: int
    planned_ok: bool
    executed: bool
    success: bool
    tx_hash: str | None = None
    reason: str = ""


def build_commit_intent(netuid: int, commit: ChainCommitV2, *, channel: int = 0) -> Any:
    """Create a Bittensor v11 SetChannelCommitment intent from a validated ChainCommitV2."""
    import bittensor as bt

    payload = commit.to_chain_bytes().decode("utf-8")
    return bt.SetChannelCommitment(
        netuid=netuid,
        mechid=0,
        channel=channel,
        data=payload,
        encoding="utf8",
    )


def submit_artifact_commit(
    subtensor: Any,
    wallet: Any,
    *,
    netuid: int,
    commit: ChainCommitV2,
    dry_run: bool = True,
) -> CommitSubmissionResult:
    """Validate, plan, and optionally submit a miner ChainCommitV2 on chain."""
    raw_bytes = commit.to_chain_bytes()
    intent = build_commit_intent(netuid, commit)
    plan = subtensor.plan(intent, wallet)
    plan_ok = bool(getattr(plan, "ok", True))

    if not plan_ok or dry_run:
        return CommitSubmissionResult(
            commit=commit,
            payload_bytes=len(raw_bytes),
            planned_ok=plan_ok,
            executed=False,
            success=plan_ok,
            reason="dry-run plan succeeded" if plan_ok else "plan failed",
        )

    res = subtensor.execute(intent, wallet)
    success = bool(getattr(res, "success", False))
    tx_hash = getattr(res, "tx_hash", None) or getattr(res, "extrinsic_hash", None)
    return CommitSubmissionResult(
        commit=commit,
        payload_bytes=len(raw_bytes),
        planned_ok=True,
        executed=True,
        success=success,
        tx_hash=str(tx_hash) if tx_hash else None,
        reason="commitment submitted" if success else str(getattr(res, "error", "execute failed")),
    )
