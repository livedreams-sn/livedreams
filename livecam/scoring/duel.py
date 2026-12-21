"""Screening, duel evaluation, early stop, and dual victory paths (TZ §7.5)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from livecam.obs.logger import ObsLogger
from livecam.scoring.axes import AXIS_WEIGHTS
from livecam.scoring.bootstrap import DEFAULT_RESAMPLES, BootstrapResult, paired_block_bootstrap

DELTA_QUALITY_DEFAULT = 0.02
DELTA_QUALITY_STALE = 0.01
STALE_KING_WINDOWS = 30  # 30 days (1 window = 24 h)
PRICE_PATH_MIN_E_RATIO = 1.05
PRICE_PATH_MIN_DQ_LCB = -0.01
PRICE_PATH_MIN_DS_LCB = 0.04
MAX_AXIS_REGRESSION = 0.05
EARLY_STOP_MIN_TAPES = 3

DuelOutcome = Literal[
    "win_quality",
    "win_price",
    "early_stop",
    "lose",
    "continue",
    "failed_gate",
    "axis_regression",
]


@dataclass(frozen=True)
class ScreenDecision:
    qualified: bool
    challenger_score: float
    king_score: float
    reason: str


@dataclass(frozen=True)
class DuelDecision:
    outcome: DuelOutcome
    won: bool
    delta_used: float
    dq: BootstrapResult | None
    ds: BootstrapResult | None
    worst_axis_diff: float | None
    worst_axis_name: str | None
    reason: str


def effective_quality_delta(king_reign_windows: int) -> float:
    """Return coronation quality margin: halves from 0.02 to 0.01 after 30 days of reign."""
    return DELTA_QUALITY_STALE if king_reign_windows >= STALE_KING_WINDOWS else DELTA_QUALITY_DEFAULT


def screen_qualifies(
    *,
    challenger_screen_score: float,
    king_screen_score: float,
    gates_passed: bool,
) -> ScreenDecision:
    """Screen qualification gate per TZ §7.5 #1: S_screen >= S_screen(king) and all gates pass."""
    if not gates_passed:
        return ScreenDecision(
            qualified=False,
            challenger_score=challenger_screen_score,
            king_score=king_screen_score,
            reason="challenger failed screening gate",
        )
    if challenger_screen_score + 1e-9 >= king_screen_score:
        return ScreenDecision(
            qualified=True,
            challenger_score=challenger_screen_score,
            king_score=king_screen_score,
            reason=(f"S_screen={challenger_screen_score:.4f} >= S_screen(king)={king_screen_score:.4f}"),
        )
    return ScreenDecision(
        qualified=False,
        challenger_score=challenger_screen_score,
        king_score=king_screen_score,
        reason=f"S_screen={challenger_screen_score:.4f} < S_screen(king)={king_screen_score:.4f}",
    )


def evaluate_duel(
    *,
    king_tape_segments: Sequence[Sequence[float]],
    challenger_tape_segments: Sequence[Sequence[float]],
    king_axes: Mapping[str, float],
    challenger_axes: Mapping[str, float],
    e_king: float,
    e_challenger: float,
    gates_passed: bool,
    seed: str,
    total_duel_tapes: int = 8,
    king_reign_windows: int = 0,
    num_duelists_in_window: int = 1,
    n_resamples: int = DEFAULT_RESAMPLES,
    logger: ObsLogger | None = None,
    window_id: int | None = None,
    hotkey: str | None = None,
    artifact_hash: str | None = None,
) -> DuelDecision:
    """Evaluate a partial (early-stop check) or full duel against the current king (TZ §7.5)."""
    delta = effective_quality_delta(king_reign_windows)
    n_tapes = len(challenger_tape_segments)

    if not gates_passed:
        decision = DuelDecision(
            outcome="failed_gate",
            won=False,
            delta_used=delta,
            dq=None,
            ds=None,
            worst_axis_diff=None,
            worst_axis_name=None,
            reason="challenger failed one or more duel gates",
        )
        _log_decision(
            logger, decision, window_id=window_id, hotkey=hotkey, artifact_hash=artifact_hash, tapes=n_tapes
        )
        return decision

    dq = paired_block_bootstrap(
        king_tape_segments,
        challenger_tape_segments,
        seed=f"{seed}:dq",
        n_resamples=n_resamples,
        num_hypotheses=num_duelists_in_window,
    )
    king_scaled = [[s * e_king for s in segs] for segs in king_tape_segments]
    challenger_scaled = [[s * e_challenger for s in segs] for segs in challenger_tape_segments]
    ds = paired_block_bootstrap(
        king_scaled,
        challenger_scaled,
        seed=f"{seed}:ds",
        n_resamples=n_resamples,
        num_hypotheses=num_duelists_in_window,
    )

    worst_name: str | None = None
    worst_diff: float | None = None
    for axis in AXIS_WEIGHTS:
        if axis in king_axes and axis in challenger_axes:
            diff = round(challenger_axes[axis] - king_axes[axis], 6)
            if worst_diff is None or diff < worst_diff:
                worst_diff = diff
                worst_name = axis

    price_eligible_e = e_challenger >= PRICE_PATH_MIN_E_RATIO * e_king - 1e-9

    # Partial duel -> check early stop after >= 3 tapes
    if n_tapes < total_duel_tapes:
        if n_tapes >= EARLY_STOP_MIN_TAPES:
            quality_hopeless = dq.ucb < delta
            price_hopeless = (
                not price_eligible_e or dq.ucb < PRICE_PATH_MIN_DQ_LCB or ds.ucb < PRICE_PATH_MIN_DS_LCB
            )
            if quality_hopeless and price_hopeless:
                decision = DuelDecision(
                    outcome="early_stop",
                    won=False,
                    delta_used=delta,
                    dq=dq,
                    ds=ds,
                    worst_axis_diff=worst_diff,
                    worst_axis_name=worst_name,
                    reason=(
                        f"UCB95(dQ)={dq.ucb:.4f} < delta={delta:.4f} after {n_tapes} tapes "
                        "and price path unreachable"
                    ),
                )
                _log_decision(
                    logger,
                    decision,
                    window_id=window_id,
                    hotkey=hotkey,
                    artifact_hash=artifact_hash,
                    tapes=n_tapes,
                )
                return decision
        decision = DuelDecision(
            outcome="continue",
            won=False,
            delta_used=delta,
            dq=dq,
            ds=ds,
            worst_axis_diff=worst_diff,
            worst_axis_name=worst_name,
            reason=f"continue duel after {n_tapes}/{total_duel_tapes} tapes",
        )
        _log_decision(
            logger, decision, window_id=window_id, hotkey=hotkey, artifact_hash=artifact_hash, tapes=n_tapes
        )
        return decision

    # Full duel -> enforce no axis regression > 0.05
    if worst_diff is not None and worst_diff < -MAX_AXIS_REGRESSION - 1e-9:
        decision = DuelDecision(
            outcome="axis_regression",
            won=False,
            delta_used=delta,
            dq=dq,
            ds=ds,
            worst_axis_diff=worst_diff,
            worst_axis_name=worst_name,
            reason=(f"axis {worst_name} regressed by {worst_diff:.4f} (limit -{MAX_AXIS_REGRESSION:.2f})"),
        )
        _log_decision(
            logger, decision, window_id=window_id, hotkey=hotkey, artifact_hash=artifact_hash, tapes=n_tapes
        )
        return decision

    # Path 1: Quality win
    if dq.lcb > delta:
        decision = DuelDecision(
            outcome="win_quality",
            won=True,
            delta_used=delta,
            dq=dq,
            ds=ds,
            worst_axis_diff=worst_diff,
            worst_axis_name=worst_name,
            reason=f"quality win: LCB95(dQ)={dq.lcb:.4f} > delta={delta:.4f}",
        )
        _log_decision(
            logger, decision, window_id=window_id, hotkey=hotkey, artifact_hash=artifact_hash, tapes=n_tapes
        )
        return decision

    # Path 2: Price efficiency win (cheaper setup at equivalent quality)
    if price_eligible_e and dq.lcb > PRICE_PATH_MIN_DQ_LCB and ds.lcb > PRICE_PATH_MIN_DS_LCB:
        decision = DuelDecision(
            outcome="win_price",
            won=True,
            delta_used=delta,
            dq=dq,
            ds=ds,
            worst_axis_diff=worst_diff,
            worst_axis_name=worst_name,
            reason=(
                f"price win: E_C/E_K={e_challenger / e_king:.3f} >= 1.05, "
                f"LCB95(dQ)={dq.lcb:.4f} > -0.01, LCB95(dS)={ds.lcb:.4f} > 0.04"
            ),
        )
        _log_decision(
            logger, decision, window_id=window_id, hotkey=hotkey, artifact_hash=artifact_hash, tapes=n_tapes
        )
        return decision

    decision = DuelDecision(
        outcome="lose",
        won=False,
        delta_used=delta,
        dq=dq,
        ds=ds,
        worst_axis_diff=worst_diff,
        worst_axis_name=worst_name,
        reason=(f"did not beat king: LCB95(dQ)={dq.lcb:.4f} (need >{delta:.4f}), LCB95(dS)={ds.lcb:.4f}"),
    )
    _log_decision(
        logger, decision, window_id=window_id, hotkey=hotkey, artifact_hash=artifact_hash, tapes=n_tapes
    )
    return decision


def _log_decision(
    logger: ObsLogger | None,
    decision: DuelDecision,
    *,
    window_id: int | None,
    hotkey: str | None,
    artifact_hash: str | None,
    tapes: int,
) -> None:
    if logger is None:
        return
    logger.log(
        "scoring",
        "scoring.duel.decision",
        window_id=window_id,
        hotkey=hotkey,
        artifact_hash=artifact_hash,
        reason=decision.reason,
        inputs={
            "lcb95": decision.dq.lcb if decision.dq is not None else None,
            "ucb95": decision.dq.ucb if decision.dq is not None else None,
            "ds_lcb95": decision.ds.lcb if decision.ds is not None else None,
            "tapes": tapes,
            "outcome": decision.outcome,
        },
    )
