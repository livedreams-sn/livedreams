"""WP9 Window state machine, budget-capped duel queue, carry-over, and coldkey cooldown."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from livecam.obs.logger import ObsLogger

WindowState = Literal[
    "OPEN",
    "CUT_OFF",
    "PRICES_FROZEN",
    "TAPES_READY",
    "KING_RUN",
    "SCREENING",
    "DUELS",
    "CONFIRM",
    "CLOSING",
    "CLOSED",
]

WINDOW_STATES: tuple[WindowState, ...] = (
    "OPEN",
    "CUT_OFF",
    "PRICES_FROZEN",
    "TAPES_READY",
    "KING_RUN",
    "SCREENING",
    "DUELS",
    "CONFIRM",
    "CLOSING",
    "CLOSED",
)

VALID_TRANSITIONS: dict[WindowState, WindowState] = {
    WINDOW_STATES[i]: WINDOW_STATES[i + 1] for i in range(len(WINDOW_STATES) - 1)
}

COOLDOWN_LOSSES_TRIGGER = 2
COOLDOWN_WINDOWS = 7  # 7 days (1 window = 24 h)
POLICY_BAN_WINDOWS = 30  # 30 days on safety/content-policy failure (TZ §9 #20)


@dataclass(frozen=True)
class WindowEntrant:
    """Screened candidate eligible for duel scheduling."""

    hotkey: str
    coldkey: str
    artifact_hash: str
    commit_block: int
    screen_score: float
    duel_cost_usd: float = 0.90
    is_carryover: bool = False
    priority_runner_up: bool = False


@dataclass(frozen=True)
class QueuePlan:
    selected: tuple[WindowEntrant, ...]
    carryover: tuple[WindowEntrant, ...]
    skipped_cooldown: tuple[WindowEntrant, ...]
    estimated_spend_usd: float


@dataclass
class ColdkeyCooldownTracker:
    """Tracks coldkeys losing 2 duels with LCB < 0 and enforces a 7-window cooldown (TZ WP9)."""

    consecutive_neg_losses: dict[str, int] = field(default_factory=dict)
    cooldown_until_window: dict[str, int] = field(default_factory=dict)

    def is_on_cooldown(self, coldkey: str, window_id: int) -> bool:
        return window_id < self.cooldown_until_window.get(coldkey, -1)

    def ban_coldkey(
        self,
        coldkey: str,
        *,
        window_id: int,
        duration_windows: int = POLICY_BAN_WINDOWS,
    ) -> int:
        """Immediately ban a coldkey (default 30 windows on policy failure, TZ §9 #20)."""
        until = max(self.cooldown_until_window.get(coldkey, -1), window_id + duration_windows)
        self.cooldown_until_window[coldkey] = until
        self.consecutive_neg_losses[coldkey] = 0
        return until

    def record_duel_result(self, coldkey: str, *, window_id: int, lcb: float, won: bool) -> bool:
        """Update tracker; returns True if coldkey was just placed on 7-window cooldown."""
        if won or lcb >= 0.0:
            self.consecutive_neg_losses[coldkey] = 0
            return False
        count = self.consecutive_neg_losses.get(coldkey, 0) + 1
        self.consecutive_neg_losses[coldkey] = count
        if count >= COOLDOWN_LOSSES_TRIGGER:
            self.cooldown_until_window[coldkey] = window_id + COOLDOWN_WINDOWS
            self.consecutive_neg_losses[coldkey] = 0
            return True
        return False


def schedule_duel_queue(
    entrants: Sequence[WindowEntrant],
    *,
    window_id: int,
    daily_budget_usd: float = 20.0,
    fixed_window_cost_usd: float = 5.5,
    cooldown: ColdkeyCooldownTracker | None = None,
) -> QueuePlan:
    """Order and budget-cap duels for a window per TZ WP9.

    Priority tiers:
    1. Priority runner-ups (confirmed winners from previous window who didn't take crown).
    2. Carry-over entrants from previous window overflow.
    3. New entrants from the current window.
    Within each tier: highest screen_score, tie-break by earliest commit_block, then hotkey.
    Max 1 duel per coldkey per window; remaining entrants carry over to the next window.
    """
    skipped: list[WindowEntrant] = []
    eligible: list[WindowEntrant] = []
    for e in entrants:
        if cooldown is not None and cooldown.is_on_cooldown(e.coldkey, window_id):
            skipped.append(e)
        else:
            eligible.append(e)

    ordered = sorted(
        eligible,
        key=lambda e: (
            0 if e.priority_runner_up else (1 if e.is_carryover else 2),
            -e.screen_score,
            e.commit_block,
            e.hotkey,
        ),
    )

    selected: list[WindowEntrant] = []
    carryover: list[WindowEntrant] = []
    used_coldkeys: set[str] = set()
    spent = fixed_window_cost_usd

    for e in ordered:
        if e.coldkey in used_coldkeys:
            carryover.append(e)
            continue
        if spent + e.duel_cost_usd > daily_budget_usd + 1e-9:
            carryover.append(e)
            continue
        selected.append(e)
        used_coldkeys.add(e.coldkey)
        spent += e.duel_cost_usd

    return QueuePlan(
        selected=tuple(selected),
        carryover=tuple(carryover),
        skipped_cooldown=tuple(skipped),
        estimated_spend_usd=round(spent, 4),
    )


@dataclass
class WindowStateMachine:
    """Crash-recoverable evaluation window state machine (TZ WP9)."""

    window_id: int
    cutoff_block: int
    state: WindowState = "OPEN"
    completed_screens: dict[str, float] = field(default_factory=dict)
    completed_duels: dict[str, dict[str, Any]] = field(default_factory=dict)
    queue_status: dict[str, Literal["queued", "evaluating", "done"]] = field(default_factory=dict)

    def transition(
        self,
        to_state: WindowState,
        *,
        reason: str = "",
        logger: ObsLogger | None = None,
    ) -> WindowState:
        expected = VALID_TRANSITIONS.get(self.state)
        if expected != to_state:
            raise ValueError(f"Illegal window transition {self.state} -> {to_state} (expected {expected})")
        prev = self.state
        self.state = to_state
        if logger is not None:
            logger.log(
                "scheduler",
                "scheduler.window.transition",
                window_id=self.window_id,
                block=self.cutoff_block,
                reason=reason or f"{prev} -> {to_state}",
                inputs={
                    "from_state": prev,
                    "to_state": to_state,
                    "queue_size": len(self.queue_status),
                },
            )
        return self.state

    def public_queue_snapshot(self) -> Mapping[str, str]:
        """Public mid-window view: ONLY queued | evaluating | done per hotkey (TZ WP9)."""
        return dict(self.queue_status)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self), indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> WindowStateMachine:
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            window_id=int(data["window_id"]),
            cutoff_block=int(data["cutoff_block"]),
            state=data["state"],
            completed_screens={str(k): float(v) for k, v in data.get("completed_screens", {}).items()},
            completed_duels=dict(data.get("completed_duels", {})),
            queue_status=dict(data.get("queue_status", {})),
        )
