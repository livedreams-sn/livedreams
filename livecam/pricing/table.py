"""Window PriceTable builder and 7d/14d Lium oracle verification (WP15, TZ §7.4)."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

from livecam.common.hashing import sha256_bytes
from livecam.common.ids import utc_now_iso
from livecam.common.schemas import ModelPriceEntry, PriceTable
from livecam.obs.logger import ObsLogger
from livecam.pricing.formula import DEFAULT_REF_MODEL, MIN_GPUS_LISTED
from livecam.pricing.models import LiumStatsFeed
from livecam.storage.store import ObjectStore

ASK_WINDOW_DAYS = 14
AVAILABILITY_WINDOW_DAYS = 7
MIN_ASK_SNAPSHOTS = 14 * 24  # 336 hourly snapshots (~14 days)
MAX_WINDOW_DRIFT = 0.05  # ±5% per window
ASK_DIVERGENCE_RATIO = 0.80  # P_lium < 0.8 * P_ask -> use P_ask + alert
MIN_RELIABILITY = 90.0
MAX_SINGLE_NODE_WEIGHT = 0.10
MIN_AVAIL_NODES = 3
MIN_AVAIL_COUNTRIES = 2
MIN_AVAIL_SNAPSHOT_RATIO = 0.50


def extract_nodes_list(raw_nodes: Any) -> list[dict[str, Any]]:
    """Normalize Lium nodes feed JSON into a list of node dicts."""
    if isinstance(raw_nodes, list):
        return [n for n in raw_nodes if isinstance(n, dict)]
    if isinstance(raw_nodes, dict):
        items = raw_nodes.get("nodes") or raw_nodes.get("items") or raw_nodes.get("data") or []
        if isinstance(items, list):
            return [n for n in items if isinstance(n, dict)]
    return []


def _weighted_median(items: Sequence[tuple[float, float]]) -> float | None:
    """Compute weighted median of (value, weight) pairs."""
    valid = [(v, w) for v, w in items if v > 0 and w > 0]
    if not valid:
        return None
    valid.sort(key=lambda pair: pair[0])
    total_w = sum(w for _, w in valid)
    half = total_w / 2.0
    acc = 0.0
    for val, w in valid:
        acc += w
        if acc >= half:
            return val
    return valid[-1][0]


def _node_hourly_price_per_gpu(node: Mapping[str, Any]) -> float | None:
    """Extract per-GPU hourly ask price from tolerant Lium node JSON."""
    for key in ("price_per_gpu_hr", "price_per_gpu", "gpu_price_usd_hr", "price_usd_hr"):
        val = node.get(key)
        if isinstance(val, (int, float)) and val > 0:
            return float(val)
    total = node.get("price") or node.get("hourly_price") or node.get("price_per_hour")
    count = node.get("gpu_count") or node.get("gpus") or 1
    if isinstance(total, (int, float)) and total > 0 and isinstance(count, (int, float)) and count > 0:
        return float(total) / float(count)
    return None


def _node_model(node: Mapping[str, Any]) -> str:
    return str(node.get("gpu_model") or node.get("gpu_name") or node.get("gpu") or "").strip()


def _node_reliability(node: Mapping[str, Any]) -> float:
    raw = node.get("reliability_score")
    if raw is None:
        raw = node.get("reliability", 100.0)
    try:
        val = float(raw)
        # Some feeds report 0..1 instead of 0..100
        return val * 100.0 if 0.0 < val <= 1.0 else val
    except (TypeError, ValueError):
        return 0.0


def compute_ask_medians(
    node_snapshots: Sequence[Sequence[Mapping[str, Any]]],
    *,
    min_reliability: float = MIN_RELIABILITY,
    max_node_weight: float = MAX_SINGLE_NODE_WEIGHT,
) -> dict[str, float]:
    """Compute per-model P_ask median across archived node snapshots with ≤10% per-node cap."""
    # Group observations by (gpu_model -> node_id -> list[price])
    per_model_nodes: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    for snap_idx, nodes in enumerate(node_snapshots):
        for n_idx, node in enumerate(nodes):
            if _node_reliability(node) < min_reliability:
                continue
            model = _node_model(node)
            price = _node_hourly_price_per_gpu(node)
            if not model or price is None:
                continue
            node_id = str(node.get("id") or node.get("node_id") or f"anon_{snap_idx}_{n_idx}")
            per_model_nodes[model][node_id].append(price)

    medians: dict[str, float] = {}
    for model, node_map in per_model_nodes.items():
        if not node_map:
            continue
        # Cap each unique node's weight at max_node_weight (10%) when enough nodes exist
        raw_obs: list[tuple[float, float]] = []
        total_obs = sum(len(prices) for prices in node_map.values())
        cap = max(1.0, total_obs * max_node_weight)
        for prices in node_map.values():
            w_total = min(float(len(prices)), cap)
            w_each = w_total / len(prices)
            for p in prices:
                raw_obs.append((p, w_each))
        med = _weighted_median(raw_obs)
        if med is not None:
            medians[model] = round(med, 4)
    return medians


def check_setup_availability(
    node_snapshots_7d: Sequence[Sequence[Mapping[str, Any]]],
    *,
    gpu_model: str,
    gpu_count: int,
    interconnect: str = "any",
) -> tuple[bool, str]:
    """Verify TZ §7.4 setup availability: ≥3 fitting nodes in ≥2 countries in ≥50% of 7d snapshots."""
    if not node_snapshots_7d:
        return True, "no node snapshots available (skipping availability check)"
    passing = 0
    for nodes in node_snapshots_7d:
        fitting_nodes = 0
        countries: set[str] = set()
        for node in nodes:
            if _node_model(node) != gpu_model:
                continue
            if _node_reliability(node) < MIN_RELIABILITY:
                continue
            n_gpus = int(node.get("gpu_count") or node.get("gpus") or 0)
            if n_gpus < gpu_count:
                continue
            if interconnect != "any":
                node_ic = str(node.get("interconnect") or "pcie").lower()
                if node_ic != interconnect.lower():
                    continue
            fitting_nodes += 1
            country = str(node.get("country") or node.get("location") or "unknown").strip()
            if country:
                countries.add(country)
        if fitting_nodes >= MIN_AVAIL_NODES and len(countries) >= MIN_AVAIL_COUNTRIES:
            passing += 1
    ratio = passing / len(node_snapshots_7d)
    if ratio >= MIN_AVAIL_SNAPSHOT_RATIO:
        return True, f"available in {passing}/{len(node_snapshots_7d)} snapshots"
    return (
        False,
        f"insufficient supply: only {passing}/{len(node_snapshots_7d)} snapshots had "
        f">={MIN_AVAIL_NODES} fitting nodes in >={MIN_AVAIL_COUNTRIES} countries",
    )


def _parse_prefix_timestamp(prefix: str) -> datetime | None:
    """Parse 'pricing/raw/YYYY/MM/DD/HH' into UTC datetime."""
    parts = prefix.strip("/").split("/")
    if len(parts) < 6:
        return None
    try:
        y, m, d, h = (int(parts[-4]), int(parts[-3]), int(parts[-2]), int(parts[-1]))
        return datetime(y, m, d, h, tzinfo=UTC)
    except ValueError:
        return None


def list_snapshot_prefixes(store: ObjectStore) -> list[tuple[datetime, str]]:
    """Return sorted (timestamp, prefix) pairs for archived Lium snapshots."""
    keys = store.list_prefix("pricing/raw/")
    prefixes: set[str] = set()
    for key in keys:
        if key.endswith("/stats.json"):
            prefixes.add(key.removesuffix("/stats.json"))
    parsed: list[tuple[datetime, str]] = []
    for p in prefixes:
        ts = _parse_prefix_timestamp(p)
        if ts is not None:
            parsed.append((ts, p))
    parsed.sort(key=lambda item: item[0])
    return parsed


def _smooth_price(raw_price: float, prev_price: float | None) -> float:
    """Apply ±5% per-window smoothing and round to $0.01 (TZ §7.4)."""
    if prev_price is not None and prev_price > 0:
        lo = prev_price * (1.0 - MAX_WINDOW_DRIFT)
        hi = prev_price * (1.0 + MAX_WINDOW_DRIFT)
        clamped = min(max(raw_price, lo), hi)
    else:
        clamped = raw_price
    return max(0.01, round(clamped + 1e-12, 2))


def build_price_table(
    store: ObjectStore,
    *,
    window_id: int,
    cutoff_block: int,
    prev_table: PriceTable | None = None,
    as_of: datetime | None = None,
    ref_model: str = DEFAULT_REF_MODEL,
    min_ask_snapshots: int = MIN_ASK_SNAPSHOTS,
    logger: ObsLogger | None = None,
) -> PriceTable:
    """Build and freeze the window PriceTable from archived Lium snapshots in ObjectStore."""
    all_snaps = list_snapshot_prefixes(store)
    if as_of is not None:
        cutoff_dt = as_of.astimezone(UTC)
        all_snaps = [(ts, p) for ts, p in all_snaps if ts <= cutoff_dt]
    if not all_snaps:
        raise ValueError("No archived Lium snapshots found in ObjectStore under pricing/raw/")

    latest_ts, latest_prefix = all_snaps[-1]
    stats_bytes = store.get_bytes(f"{latest_prefix}/stats.json")
    stats_feed = LiumStatsFeed.model_validate(json.loads(stats_bytes.decode("utf-8")))
    snapshot_hashes: dict[str, str] = {f"{latest_prefix}/stats.json": sha256_bytes(stats_bytes)}

    # Gather up to 14 days of node snapshots for P_ask reconciliation
    ask_cutoff = latest_ts - timedelta(days=ASK_WINDOW_DAYS)
    ask_prefixes = [p for ts, p in all_snaps if ts >= ask_cutoff]
    node_snapshots: list[list[dict[str, Any]]] = []
    for p in ask_prefixes:
        nodes_key = f"{p}/nodes.json"
        if store.exists(nodes_key):
            nb = store.get_bytes(nodes_key)
            if p == latest_prefix:
                snapshot_hashes[nodes_key] = sha256_bytes(nb)
            node_snapshots.append(extract_nodes_list(json.loads(nb.decode("utf-8"))))

    has_14d_archive = len(node_snapshots) >= min_ask_snapshots
    ask_medians = compute_ask_medians(node_snapshots) if has_14d_archive else {}

    models_out: dict[str, ModelPriceEntry] = {}
    eligible_count = 0

    for stat in stats_feed.models:
        model = stat.gpu_model
        p_lium = stat.median_price_30d
        p_ask = ask_medians.get(model)
        prev_entry = prev_table.models.get(model) if prev_table is not None else None
        prev_price = prev_entry.price_usd_hr if (prev_entry and prev_entry.eligible) else None

        if p_lium is None or p_lium <= 0 or math.isnan(p_lium):
            # Keep record with placeholder price=0.01? Schema requires gt=0.0; skip ineligible without price
            continue

        p_raw = float(p_lium)
        reason = "eligible"
        if has_14d_archive and p_ask is not None and p_lium < ASK_DIVERGENCE_RATIO * p_ask:
            p_raw = p_ask
            reason = f"ask-reconciled (p_lium=${p_lium:.2f} < 0.8 * p_ask=${p_ask:.2f})"
            if logger is not None:
                logger.log(
                    "pricing",
                    "pricing.oracle.ask_divergence",
                    level="warning",
                    window_id=window_id,
                    block=cutoff_block,
                    reason=f"{model}: {reason}",
                    inputs={
                        "gpu_model": model,
                        "p_lium": round(p_lium, 4),
                        "p_ask": round(p_ask, 4),
                        "snapshots_used": len(node_snapshots),
                    },
                )

        smoothed = _smooth_price(p_raw, prev_price)
        eligible = stat.gpus_listed >= MIN_GPUS_LISTED
        if not eligible:
            reason = f"thin market: gpus_listed={stat.gpus_listed} < {MIN_GPUS_LISTED}"
        else:
            eligible_count += 1

        models_out[model] = ModelPriceEntry(
            gpu_model=model,
            price_usd_hr=smoothed,
            p_lium=round(float(p_lium), 4),
            p_ask=round(float(p_ask), 4) if p_ask is not None else None,
            gpus_listed=stat.gpus_listed,
            eligible=eligible,
            reason=reason,
        )

    ref_entry = models_out.get(ref_model)
    if ref_entry is None or not ref_entry.eligible:
        raise ValueError(f"Reference model {ref_model!r} missing or ineligible in Lium snapshot")

    table = PriceTable(
        window_id=window_id,
        cutoff_block=cutoff_block,
        frozen_at=utc_now_iso(),
        ref_model=ref_model,
        ref_price_usd_hr=ref_entry.price_usd_hr,
        snapshot_hashes=snapshot_hashes,
        models=models_out,
    )

    if logger is not None:
        logger.log(
            "pricing",
            "pricing.table.frozen",
            window_id=window_id,
            block=cutoff_block,
            reason=f"froze PriceTable from {latest_prefix} ({eligible_count} eligible models)",
            inputs={
                "ref_price_usd_hr": table.ref_price_usd_hr,
                "eligible_models": eligible_count,
                "total_models": len(models_out),
                "snapshots_used": len(node_snapshots),
            },
        )
    return table
