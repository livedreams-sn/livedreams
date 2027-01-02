"""Window numbering, correlation IDs, and UTC timestamps."""

from __future__ import annotations

import secrets
from datetime import UTC, datetime

WINDOW_BLOCKS = 21_600  # 72 h at 12 s/block (owner, 2026-12-28; 24 h before that, TZ §2)
FIRST_WINDOW_BLOCK = 9_821_200  # window 1 opens with mining: 2026-12-28, about 11:54 UTC
# From this window on: one model per miner per window, the hotkey in model.json, a pause without progress, the
# idle stop (owner, 2026-12-29) and the judge's close-ups of the face (owner, 2026-12-31). Window 1
# keeps the rules its commitments were made under.
FAIR_QUEUE_FROM_WINDOW = 2
# From this window on a requested wink is also measured on the eyes, and the caller says the requests aloud
# (`livecam.tapes.profiles.PROFILE_SCHEDULE`) (owner, 2027-01-01).
WINKS_FROM_WINDOW = 3


def window_id_for_block(
    block: int, *, first_block: int = FIRST_WINDOW_BLOCK, window_blocks: int = WINDOW_BLOCKS
) -> int:
    """The evaluation window of a block: 1, 2, … from `first_block` on; 0 = before mining opened."""
    if block < 0:
        raise ValueError(f"block must be >= 0, got {block}")
    return 0 if block < first_block else (block - first_block) // window_blocks + 1


def window_cutoff(
    window_id: int, *, first_block: int = FIRST_WINDOW_BLOCK, window_blocks: int = WINDOW_BLOCKS
) -> int:
    """The last block of a window: commitments up to it take part."""
    if window_id < 0:
        raise ValueError(f"window_id must be >= 0, got {window_id}")
    return first_block + window_id * window_blocks - 1


_ANCHOR_BLOCK, _ANCHOR_TIME = 9_854_546, datetime(2027, 1, 2, 6, 50, 39, tzinfo=UTC)


def window_open_at(when: datetime | None = None) -> int:
    """The open window, from the clock instead of the chain (12 s a block): for a miner's local tools only."""
    passed = ((when or datetime.now(UTC)) - _ANCHOR_TIME).total_seconds()
    return max(1, window_id_for_block(max(0, _ANCHOR_BLOCK + int(passed // 12))))


def window_bounds(window_id: int) -> tuple[int, int]:
    """Return inclusive [start_block, cutoff_block] for a window."""
    return 0 if window_id == 0 else window_cutoff(window_id - 1) + 1, window_cutoff(window_id)


def new_trace_id() -> str:
    """Generate a 128-bit W3C-compatible trace ID."""
    return secrets.token_hex(16)


def new_span_id() -> str:
    """Generate a 64-bit W3C-compatible span ID."""
    return secrets.token_hex(8)


def new_session_id() -> str:
    """Generate a unique evaluation session ID."""
    return f"sess_{secrets.token_hex(8)}"


def utc_now_iso() -> str:
    """Return UTC ISO-8601 timestamp with millisecond precision."""
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")
