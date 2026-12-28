"""Window numbering, correlation IDs, and UTC timestamps."""

from __future__ import annotations

import secrets
from datetime import UTC, datetime

WINDOW_BLOCKS = 21_600  # 72 h at 12 s/block (owner, 2026-12-28; 24 h before that, TZ §2)


def window_id_for_block(block: int) -> int:
    """Map chain block height to its 72-hour evaluation window ID."""
    if block < 0:
        raise ValueError(f"block must be >= 0, got {block}")
    return block // WINDOW_BLOCKS


def window_bounds(window_id: int) -> tuple[int, int]:
    """Return inclusive [start_block, cutoff_block] for a window."""
    if window_id < 0:
        raise ValueError(f"window_id must be >= 0, got {window_id}")
    start = window_id * WINDOW_BLOCKS
    return start, start + WINDOW_BLOCKS - 1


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
