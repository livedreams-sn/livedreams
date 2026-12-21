"""Canned-clip gate that only fires on exact replays of the miner's OWN earlier output (fix K6, P1-9).

The developer's detector compared 1-fps dHashes with Hamming ≤ 10 against every clip in the window, so
two honest runs of the same base model on the same persona portrait looked "replayed" (sim w9101-lie), and
the king's own confirm session failed against its duel sessions. A replay is something else: the same
*sequence* of frames coming back. This gate therefore

- compares only with the same miner's history (earlier sessions of this window and persisted earlier windows),
- requires an in-order run of `min_run` consecutive 1-s hashes that each match the history run within
  `max_hamming` bits (default 2 of 64 — re-encoding noise, not similarity),
- ignores runs with fewer than `min_distinct` different hashes, so a still idle face is not a "replay",
- ignores history from the SAME tape (O1 K6, 2026-12-20): a deterministic honest model replaying a tape it
  already played (a rerun of the window, the second-node replica) produces the same frames. Tapes are fresh
  every window, so a canned clip can only come back on a different tape — which is still checked.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from livecam.common.schemas import GateOutcome
from livecam.metrics.cv_extractors import hamming_distance_64
from livecam.scoring.policy import CannedPolicy

GATE_NAME = "no_canned_clips"


@dataclass(frozen=True)
class HistoryEntry:
    """1-fps dHashes of one earlier session of a miner and the tape it played (None: legacy history)."""

    tape_id: str | None
    hashes: tuple[int, ...]


def other_tapes(history: Sequence[HistoryEntry], tape_id: str | None) -> list[tuple[int, ...]]:
    """History sequences recorded on a DIFFERENT tape (legacy entries without a tape id always count)."""
    return [e.hashes for e in history if e.tape_id is None or tape_id is None or e.tape_id != tape_id]


def parse_history(raw: object) -> list[HistoryEntry]:
    """Persisted history: `{"sessions": [{"tape_id": str, "hashes": [int]}...]}` (format 2) or the legacy
    `{"sessions": [[int, ...], ...]}` (no tape id)."""
    sessions = raw.get("sessions", []) if isinstance(raw, dict) else []
    out: list[HistoryEntry] = []
    for item in sessions if isinstance(sessions, list) else []:
        if isinstance(item, dict):
            tid = item.get("tape_id")
            out.append(
                HistoryEntry(
                    tape_id=str(tid) if tid else None, hashes=tuple(int(h) for h in item.get("hashes", ()))
                )
            )
        elif isinstance(item, list):
            out.append(HistoryEntry(tape_id=None, hashes=tuple(int(h) for h in item)))
    return out


def dump_history(history: Sequence[HistoryEntry]) -> dict[str, object]:
    return {
        "format": 2,
        "sessions": [{"tape_id": e.tape_id, "hashes": list(e.hashes)} for e in history],
    }


def longest_replayed_run(
    hashes: Sequence[int],
    history: Sequence[Sequence[int]],
    *,
    max_hamming: int,
    min_distinct: int,
) -> int:
    """Length of the longest in-order run of `hashes` that reappears in any history sequence."""
    best = 0
    n = len(hashes)
    if n == 0:
        return 0
    for past in history:
        m = len(past)
        if m == 0:
            continue
        # dynamic programming over diagonals: run[i][j] = run[i-1][j-1] + 1 when hashes[i] ~ past[j]
        prev = [0] * (m + 1)
        for i in range(n):
            cur = [0] * (m + 1)
            hi = hashes[i]
            for j in range(m):
                if hamming_distance_64(hi, past[j]) <= max_hamming:
                    run = prev[j] + 1
                    cur[j + 1] = run
                    if run > best and len(set(hashes[i - run + 1 : i + 1])) >= min_distinct:
                        best = run
            prev = cur
    return best


def canned_clip_gate(
    hashes: Sequence[int],
    own_history: Sequence[Sequence[int]],
    policy: CannedPolicy,
    *,
    same_tape_ignored: int = 0,
) -> GateOutcome:
    """`own_history` must already exclude sessions of the same tape (`other_tapes`); `same_tape_ignored`
    only goes into the reason."""
    run = longest_replayed_run(
        hashes, own_history, max_hamming=policy.max_hamming, min_distinct=policy.min_distinct
    )
    passed = run < policy.min_run
    note = (
        f"; {same_tape_ignored} earlier session(s) of the same tape ignored" if same_tape_ignored else ""
    )
    return GateOutcome(
        name=GATE_NAME,
        passed=passed,
        value=float(run),
        threshold=float(policy.min_run),
        reason=(
            "no replay of this miner's earlier output on another tape" + note
            if passed
            else f"{run} consecutive seconds replay this miner's earlier output on another tape "
            f"(Hamming <= {policy.max_hamming})" + note
        ),
    )


def history_canned_gate(
    hashes: Sequence[int], history: list[HistoryEntry], tape_id: str, policy: CannedPolicy
) -> GateOutcome:
    """The gate for one session against the miner's own history (sessions of other tapes only), then the
    session joins the history (in place) when it has hashes — what the window runner does per session."""
    others = other_tapes(history, tape_id)
    gate = canned_clip_gate(hashes, others, policy, same_tape_ignored=len(history) - len(others))
    if hashes:
        history.append(HistoryEntry(tape_id=tape_id, hashes=tuple(int(h) for h in hashes)))
    return gate
