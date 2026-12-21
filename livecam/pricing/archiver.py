"""Hourly Lium public feed archiver (WP15)."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import httpx

from livecam.common.hashing import canonical_json, sha256_bytes
from livecam.obs.logger import ObsLogger
from livecam.pricing.models import LiumStatsFeed, SnapshotMeta
from livecam.storage.store import ObjectStore

LIUM_STATS_URL = "https://lium.io/api/public/v1/stats"
LIUM_NODES_URL = "https://lium.io/api/public/v1/nodes?include_rented=true"


def archive_lium_snapshot(
    store: ObjectStore,
    *,
    client: httpx.Client | None = None,
    logger: ObsLogger | None = None,
    now: datetime | None = None,
    stats_url: str = LIUM_STATS_URL,
    nodes_url: str = LIUM_NODES_URL,
) -> SnapshotMeta:
    """Fetch public Lium stats and nodes feeds and archive raw bytes + hashes to ObjectStore."""
    ts = (now or datetime.now(UTC)).astimezone(UTC)
    prefix = f"pricing/raw/{ts:%Y/%m/%d/%H}"
    captured_at = ts.isoformat(timespec="seconds").replace("+00:00", "Z")

    own_client = client is None
    http = client or httpx.Client(timeout=30.0, follow_redirects=True)
    try:
        stats_raw = _fetch_feed(http, stats_url, feed_name="stats", logger=logger)
        nodes_raw = _fetch_feed(http, nodes_url, feed_name="nodes", logger=logger)
    finally:
        if own_client:
            http.close()

    stats_parsed = LiumStatsFeed.model_validate(json.loads(stats_raw.decode("utf-8")))
    nodes_json = json.loads(nodes_raw.decode("utf-8"))
    if isinstance(nodes_json, list):
        nodes_count = len(nodes_json)
    elif isinstance(nodes_json, dict):
        items = nodes_json.get("nodes") or nodes_json.get("items") or nodes_json.get("data") or []
        nodes_count = len(items) if isinstance(items, list) else 0
    else:
        nodes_count = 0

    stats_sha = sha256_bytes(stats_raw)
    nodes_sha = sha256_bytes(nodes_raw)

    store.put_bytes(f"{prefix}/stats.json", stats_raw, content_type="application/json")
    store.put_bytes(f"{prefix}/nodes.json", nodes_raw, content_type="application/json")

    meta = SnapshotMeta(
        captured_at=captured_at,
        prefix=prefix,
        stats_url=stats_url,
        nodes_url=nodes_url,
        stats_sha256=stats_sha,
        nodes_sha256=nodes_sha,
        stats_bytes=len(stats_raw),
        nodes_bytes=len(nodes_raw),
        models_count=len(stats_parsed.models),
        nodes_count=nodes_count,
    )
    meta_bytes = canonical_json(meta.model_dump(mode="json"))
    store.put_bytes(f"{prefix}/meta.json", meta_bytes, content_type="application/json")

    if logger is not None:
        logger.log(
            "pricing",
            "pricing.snapshot.saved",
            reason=f"archived Lium feeds under {prefix}",
            inputs={
                "stats_sha256": stats_sha,
                "nodes_sha256": nodes_sha,
                "models_count": meta.models_count,
                "nodes_count": meta.nodes_count,
            },
        )
    return meta


def _fetch_feed(
    client: httpx.Client,
    url: str,
    *,
    feed_name: str,
    logger: ObsLogger | None,
) -> bytes:
    try:
        resp = client.get(url)
    except httpx.HTTPError as exc:
        if logger is not None:
            logger.log(
                "pricing",
                "pricing.snapshot.failed",
                level="error",
                reason=f"HTTP error fetching Lium {feed_name}",
                inputs={"feed": feed_name, "status_code": 0, "error": str(exc)},
            )
        raise
    if resp.status_code != 200:
        if logger is not None:
            logger.log(
                "pricing",
                "pricing.snapshot.failed",
                level="error",
                reason=f"Non-200 response fetching Lium {feed_name}",
                inputs={
                    "feed": feed_name,
                    "status_code": resp.status_code,
                    "error": resp.text[:200],
                },
            )
        resp.raise_for_status()
    return resp.content
