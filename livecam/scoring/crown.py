"""Crown selection and 80 / 15 / 5 payout ladder engine (TZ §7.5 #4, §8.1)."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass, field

from livecam.obs.logger import ObsLogger

LADDER_SHARES: tuple[float, float, float] = (0.80, 0.15, 0.05)


@dataclass(frozen=True)
class LadderState:
    """Three-seat king-of-the-hill payout ladder."""

    king: str | None = None
    prev_king: str | None = None
    prev_prev_king: str | None = None
    king_crowned_window: int = 0
    unverified: dict[str, int] = field(default_factory=dict)  # launch policy: LadderRecord.unverified
    paid_windows: int | None = None  # launch policy: LadderRecord.paid_windows

    def advance(self, new_king: str, *, window_id: int) -> LadderState:
        """Crown a new king, shifting previous kings down the 80/15/5 ladder."""
        if new_king == self.king:
            return self
        return LadderState(
            king=new_king,
            prev_king=self.king,
            prev_prev_king=self.prev_king,
            king_crowned_window=window_id,
            paid_windows=self.paid_windows,
        )

    def reign_windows(self, current_window_id: int) -> int:
        if self.king is None:
            return 0
        return max(0, current_window_id - self.king_crowned_window)


@dataclass(frozen=True)
class ConfirmedWinner:
    """Challenger that passed duel, confirmation (8 fresh tapes + marathon), and soak."""

    hotkey: str
    artifact_hash: str
    confirmed_lcb: float
    commit_block: int
    win_path: str  # "win_quality" | "win_price"


@dataclass(frozen=True)
class CrownDecision:
    new_ladder: LadderState
    changed: bool
    crowned_hotkey: str | None
    runner_ups: tuple[str, ...]
    reason: str


def select_new_king(
    confirmed_winners: Sequence[ConfirmedWinner],
    current_ladder: LadderState,
    *,
    window_id: int,
    registered_at_close: Collection[str],
    logger: ObsLogger | None = None,
) -> CrownDecision:
    """Choose the window's crown winner from confirmed challengers (TZ §7.5 #4).

    Rules:
    - Only hotkeys still registered at window close may be crowned.
    - Highest confirmed LCB wins; exact tie with another challenger breaks by earlier commit_block.
    - If no eligible confirmed winner exists, the current king retains the crown.
    - Remaining confirmed winners become priority runner-ups for the next window.
    """
    reg_set = set(registered_at_close)
    eligible = [w for w in confirmed_winners if w.hotkey in reg_set]

    if not eligible:
        decision = CrownDecision(
            new_ladder=current_ladder,
            changed=False,
            crowned_hotkey=current_ladder.king,
            runner_ups=(),
            reason="no eligible confirmed challengers; current king retains crown",
        )
        _log_crown(logger, decision, current_ladder.king, window_id, len(confirmed_winners))
        return decision

    # Sort by highest confirmed_lcb, then earliest commit_block, then hotkey for determinism
    ranked = sorted(eligible, key=lambda w: (-w.confirmed_lcb, w.commit_block, w.hotkey))
    winner = ranked[0]
    runner_ups = tuple(w.hotkey for w in ranked[1:])
    new_ladder = current_ladder.advance(winner.hotkey, window_id=window_id)
    changed = new_ladder.king != current_ladder.king

    decision = CrownDecision(
        new_ladder=new_ladder,
        changed=changed,
        crowned_hotkey=winner.hotkey,
        runner_ups=runner_ups,
        reason=(f"crowned {winner.hotkey} via {winner.win_path} (confirmed_lcb={winner.confirmed_lcb:.4f})"),
    )
    _log_crown(logger, decision, current_ladder.king, window_id, len(eligible))
    return decision


def compute_ladder_weights(
    ladder: LadderState,
    *,
    registered_hotkeys: Collection[str],
    owner_hotkeys: Collection[str] = (),
    banned_hotkeys: Collection[str] = (),
    burn_hotkey: str | None = None,
) -> dict[str, float]:
    """Convert the 3-seat ladder into normalized hotkey weights (80/15/5).

    - Owner hotkeys never receive a miner share. Since runtime 505 weight on an owner-coldkey hotkey is simply
      burned (`MinerBurned` is observational and no longer cuts the subnet's TAO injection), so this is a
      policy rule, not a chain penalty: an owner hotkey in a seat is treated like an empty seat.
    - With `burn_hotkey` (SN136: UID 24, `SN136_BURN_HOTKEY`): every empty, deregistered, banned or owner seat
      sends its share to the burn hotkey, so the vector always sums to 1 and carries the burned share
      explicitly (launch policy). An empty ladder yields `{burn_hotkey: 1.0}`.
    - Without `burn_hotkey` (legacy behaviour): such seats collapse into the active king; an empty ladder
      yields `{}`.
    """
    owner_set = set(owner_hotkeys)
    banned_set = set(banned_hotkeys)
    reg_set = set(registered_hotkeys)
    if burn_hotkey is not None:
        owner_set.discard(burn_hotkey)

    def _active(hk: str | None) -> str | None:
        if hk is None or hk in owner_set or hk == burn_hotkey:
            return None
        if hk not in reg_set or hk in banned_set:
            return None
        return hk

    seats = [_active(ladder.king), _active(ladder.prev_king), _active(ladder.prev_prev_king)]

    if burn_hotkey is not None:
        burn_weights: dict[str, float] = {}
        for seat_hk, share in zip(seats, LADDER_SHARES, strict=True):
            target = seat_hk if seat_hk is not None else burn_hotkey
            burn_weights[target] = round(burn_weights.get(target, 0.0) + share, 6)
        return burn_weights

    active_king = seats[0]
    if active_king is None:
        # Fallback to first still-active seat if king deregistered/banned
        for candidate in seats[1:]:
            if candidate is not None:
                active_king = candidate
                break
    if active_king is None:
        return {}

    weights: dict[str, float] = {}
    for seat_hk, share in zip(seats, LADDER_SHARES, strict=True):
        target = seat_hk if seat_hk is not None else active_king
        weights[target] = round(weights.get(target, 0.0) + share, 6)

    total = sum(weights.values())
    if total > 0:
        weights = {hk: round(val / total, 6) for hk, val in weights.items()}
    return weights


def _log_crown(
    logger: ObsLogger | None,
    decision: CrownDecision,
    prev_king: str | None,
    window_id: int,
    confirmed_count: int,
) -> None:
    if logger is None:
        return
    logger.log(
        "scoring",
        "scoring.crown.decided",
        window_id=window_id,
        hotkey=decision.crowned_hotkey,
        reason=decision.reason,
        inputs={
            "new_king": decision.crowned_hotkey,
            "previous_king": prev_king,
            "changed": decision.changed,
            "confirmed_winners": confirmed_count,
        },
    )
