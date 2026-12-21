"""Cost multiplier E and setup eligibility checks (TZ §7.4)."""

from __future__ import annotations

import math
from dataclasses import dataclass

MAX_COST_FACTOR = 1.10
MIN_COST_FLOOR_USD = 0.15
COST_EXPONENT = 0.25
MAX_REF_MULTIPLE = 8.0
MAX_TOTAL_SETUP_USD_HR = 16.0
MIN_GPUS_LISTED = 32
DEFAULT_REF_MODEL = "RTX 5090"


@dataclass(frozen=True)
class QuoteResult:
    gpu_model: str
    gpu_count: int
    n_streams: int
    price_usd_hr: float
    ref_price_usd_hr: float
    cost_per_stream_hr: float
    total_setup_usd_hr: float
    eligible: bool
    e_factor: float | None
    reason: str


def floor_to_0_02(value: float) -> float:
    """Round down to nearest 0.02 increment without IEEE-754 underflow artifacts."""
    steps = math.floor((value + 1e-12) * 50.0)
    return round(steps * 0.02, 2)


def compute_e_factor(cost_per_stream_hr: float, ref_price_usd_hr: float) -> float:
    """Compute cost multiplier E = floor_to_0.02(min(1.10, (c_ref / max(c, 0.15)) ** 0.25))."""
    if cost_per_stream_hr <= 0 or ref_price_usd_hr <= 0:
        raise ValueError("Prices must be > 0")
    raw = (ref_price_usd_hr / max(cost_per_stream_hr, MIN_COST_FLOOR_USD)) ** COST_EXPONENT
    return floor_to_0_02(min(MAX_COST_FACTOR, raw))


def quote_setup(
    *,
    gpu_model: str,
    gpu_count: int,
    n_streams: int,
    price_usd_hr: float | None,
    ref_price_usd_hr: float,
    gpus_listed: int | None = None,
) -> QuoteResult:
    """Evaluate eligibility and cost multiplier E for a setup per TZ §7.4."""
    if not (1 <= gpu_count <= 8):
        return QuoteResult(
            gpu_model=gpu_model,
            gpu_count=gpu_count,
            n_streams=n_streams,
            price_usd_hr=price_usd_hr or 0.0,
            ref_price_usd_hr=ref_price_usd_hr,
            cost_per_stream_hr=0.0,
            total_setup_usd_hr=0.0,
            eligible=False,
            e_factor=None,
            reason="gpu_count must be between 1 and 8",
        )
    if not (1 <= n_streams <= 8):
        return QuoteResult(
            gpu_model=gpu_model,
            gpu_count=gpu_count,
            n_streams=n_streams,
            price_usd_hr=price_usd_hr or 0.0,
            ref_price_usd_hr=ref_price_usd_hr,
            cost_per_stream_hr=0.0,
            total_setup_usd_hr=0.0,
            eligible=False,
            e_factor=None,
            reason="n_streams must be between 1 and 8",
        )
    if price_usd_hr is None or price_usd_hr <= 0:
        return QuoteResult(
            gpu_model=gpu_model,
            gpu_count=gpu_count,
            n_streams=n_streams,
            price_usd_hr=0.0,
            ref_price_usd_hr=ref_price_usd_hr,
            cost_per_stream_hr=0.0,
            total_setup_usd_hr=0.0,
            eligible=False,
            e_factor=None,
            reason="median_price_30d unavailable (fewer than 10 rentals)",
        )
    if gpus_listed is not None and gpus_listed < MIN_GPUS_LISTED:
        return QuoteResult(
            gpu_model=gpu_model,
            gpu_count=gpu_count,
            n_streams=n_streams,
            price_usd_hr=price_usd_hr,
            ref_price_usd_hr=ref_price_usd_hr,
            cost_per_stream_hr=gpu_count * price_usd_hr / n_streams,
            total_setup_usd_hr=gpu_count * price_usd_hr,
            eligible=False,
            e_factor=None,
            reason=f"thin market: gpus_listed={gpus_listed} < {MIN_GPUS_LISTED}",
        )

    total_usd_hr = round(gpu_count * price_usd_hr, 4)
    cost_per_stream = round(total_usd_hr / n_streams, 4)

    if cost_per_stream > MAX_REF_MULTIPLE * ref_price_usd_hr + 1e-9:
        max_allowed = MAX_REF_MULTIPLE * ref_price_usd_hr
        return QuoteResult(
            gpu_model=gpu_model,
            gpu_count=gpu_count,
            n_streams=n_streams,
            price_usd_hr=price_usd_hr,
            ref_price_usd_hr=ref_price_usd_hr,
            cost_per_stream_hr=cost_per_stream,
            total_setup_usd_hr=total_usd_hr,
            eligible=False,
            e_factor=None,
            reason=f"cost/stream ${cost_per_stream:.2f} exceeds 8x ref (${max_allowed:.2f})",
        )
    if total_usd_hr > MAX_TOTAL_SETUP_USD_HR + 1e-9:
        return QuoteResult(
            gpu_model=gpu_model,
            gpu_count=gpu_count,
            n_streams=n_streams,
            price_usd_hr=price_usd_hr,
            ref_price_usd_hr=ref_price_usd_hr,
            cost_per_stream_hr=cost_per_stream,
            total_setup_usd_hr=total_usd_hr,
            eligible=False,
            e_factor=None,
            reason=f"total setup ${total_usd_hr:.2f}/hr exceeds ${MAX_TOTAL_SETUP_USD_HR:.2f}/hr cap",
        )

    e_val = compute_e_factor(cost_per_stream, ref_price_usd_hr)
    return QuoteResult(
        gpu_model=gpu_model,
        gpu_count=gpu_count,
        n_streams=n_streams,
        price_usd_hr=price_usd_hr,
        ref_price_usd_hr=ref_price_usd_hr,
        cost_per_stream_hr=cost_per_stream,
        total_setup_usd_hr=total_usd_hr,
        eligible=True,
        e_factor=e_val,
        reason="eligible",
    )
