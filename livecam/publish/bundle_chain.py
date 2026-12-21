"""Hash chain of published window bundles (validator-best-practices §0.8, checklist item 13).

Next to every `windows/<id>/window_bundle.json` the primary publishes `windows/<id>/bundle_link.json`:

    {"format": "livecam-bundle-link/1", "window_id": 9301, "bundle_sha256": "<hex>",
     "prev_window_id": 9300, "prev_bundle_sha256": "<hex>"}

The newest link is anchored on chain (`livecam.chain.bundle_commit`: the commitment carries the same window
id, bundle hash and previous hash); older links are checked by walking back: every link's `bundle_sha256` must
be the SHA-256 of the bundle bytes served for that window, and its `prev_bundle_sha256` must be the next older
link's `bundle_sha256`, until the walk reaches a bundle the follower has already verified. A rewritten history
(a different bundle served for an already anchored window, or a head that does not descend from what the
follower saw) breaks the chain and the follower fails closed.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from livecam.common.hashing import sha256_bytes
from livecam.publish.launch_bundle import window_prefix
from livecam.storage.store import ObjectStore

LINK_FORMAT = "livecam-bundle-link/1"
BUNDLE_FILE = "window_bundle.json"
AUDIT_FILE = "audit_inputs.json"
LINK_FILE = "bundle_link.json"
MAX_WALK_DEPTH = 64


def _hex64(v: str | None) -> str | None:
    if v is None:
        return None
    if len(v) != 64 or any(c not in "0123456789abcdef" for c in v):
        raise ValueError(f"expected 64 lowercase hex chars, got {v!r}")
    return v


class BundleLink(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    format: str = LINK_FORMAT
    window_id: int = Field(ge=0)
    bundle_sha256: str
    prev_window_id: int | None = None
    prev_bundle_sha256: str | None = None

    @field_validator("bundle_sha256", "prev_bundle_sha256")
    @classmethod
    def _check_hex(cls, v: str | None) -> str | None:
        return _hex64(v)

    def to_bytes(self) -> bytes:
        return json.dumps(self.model_dump(mode="json"), indent=2, sort_keys=True).encode("utf-8")


def link_key(window_id: int, namespace: str | None = None) -> str:
    return f"{window_prefix(window_id, namespace)}/{LINK_FILE}"


def bundle_key(window_id: int, namespace: str | None = None) -> str:
    return f"{window_prefix(window_id, namespace)}/{BUNDLE_FILE}"


def audit_key(window_id: int, namespace: str | None = None) -> str:
    return f"{window_prefix(window_id, namespace)}/{AUDIT_FILE}"


def published_bundle_sha256(store: ObjectStore, window_id: int, namespace: str | None = None) -> str:
    """SHA-256 of the exact bundle bytes in the public store (what followers download and hash)."""
    return sha256_bytes(store.get_bytes(bundle_key(window_id, namespace)))


def publish_bundle_link(
    store: ObjectStore,
    *,
    window_id: int,
    bundle_sha256: str,
    prev: BundleLink | None,
    namespace: str | None = None,
) -> BundleLink:
    """Write `windows/<id>/bundle_link.json` pointing to the previous anchored bundle (None: first)."""
    if prev is not None and prev.window_id >= window_id:
        raise ValueError(f"previous window {prev.window_id} is not older than window {window_id}")
    link = BundleLink(
        window_id=window_id,
        bundle_sha256=bundle_sha256,
        prev_window_id=prev.window_id if prev is not None else None,
        prev_bundle_sha256=prev.bundle_sha256 if prev is not None else None,
    )
    store.put_bytes(link_key(window_id, namespace), link.to_bytes(), content_type="application/json")
    return link


# ----------------------------------------------------------------------------------- follower-side walk

Fetch = Callable[[str], bytes]  # relative key (e.g. "windows/9301/window_bundle.json") -> bytes


@dataclass(frozen=True)
class ChainCheck:
    ok: bool
    reason: str
    walked: tuple[int, ...] = ()  # window ids checked, newest first


def parse_link(raw: bytes) -> BundleLink:
    data: Any = json.loads(raw.decode("utf-8"))
    link = BundleLink.model_validate(data)
    if link.format != LINK_FORMAT:
        raise ValueError(f"unknown bundle link format {link.format!r}")
    return link


def verify_chain(
    fetch: Fetch,
    *,
    head_window_id: int,
    head_bundle_sha256: str,
    head_prev_sha256: str | None,
    known: tuple[int, str] | None,
    namespace: str | None = None,
    max_depth: int = MAX_WALK_DEPTH,
) -> ChainCheck:
    """Check that the anchored head descends from `known` = (window id, bundle sha) verified before.

    * `known` None (first run): only the head link is checked against the commitment.
    * head == known window: the hashes must be identical (an anchored window never changes).
    * otherwise: walk back through the published links (each link's bundle bytes re-hashed) until `known`.
    """
    try:
        head = parse_link(fetch(link_key(head_window_id, namespace)))
    except Exception as exc:
        return ChainCheck(False, f"bundle link of window {head_window_id} unavailable: {exc}"[:300])
    if head.window_id != head_window_id or head.bundle_sha256 != head_bundle_sha256:
        return ChainCheck(
            False, f"bundle link of window {head_window_id} does not match the on-chain commitment"
        )
    if head.prev_bundle_sha256 != head_prev_sha256:
        return ChainCheck(
            False,
            f"bundle link of window {head_window_id}: previous hash differs from the on-chain commitment",
        )
    if known is None:
        return ChainCheck(
            True, "first verified window: chain anchored at the on-chain head", (head_window_id,)
        )
    known_wid, known_sha = known
    if head_window_id == known_wid:
        if head_bundle_sha256 != known_sha:
            return ChainCheck(
                False, f"window {known_wid} was re-anchored with a different bundle hash (history rewritten)"
            )
        return ChainCheck(True, "head unchanged since the last verified window", (head_window_id,))
    if head_window_id < known_wid:
        return ChainCheck(
            False, f"on-chain head window {head_window_id} is older than the verified window {known_wid}"
        )
    walked = [head_window_id]
    link = head
    for _ in range(max_depth):
        if link.prev_bundle_sha256 is None or link.prev_window_id is None:
            return ChainCheck(
                False,
                f"chain from window {head_window_id} ends at window {link.window_id} without reaching the "
                f"verified window {known_wid}",
                tuple(walked),
            )
        if link.prev_window_id == known_wid:
            if link.prev_bundle_sha256 != known_sha:
                return ChainCheck(
                    False,
                    f"window {known_wid} in the chain has a different hash than the one verified before "
                    "(history rewritten)",
                    tuple(walked),
                )
            return ChainCheck(
                True, f"chain links {len(walked)} window(s) back to window {known_wid}", tuple(walked)
            )
        if link.prev_window_id < known_wid:
            return ChainCheck(
                False,
                f"chain skips the verified window {known_wid} (jumps to {link.prev_window_id})",
                tuple(walked),
            )
        prev_wid, prev_sha = link.prev_window_id, link.prev_bundle_sha256
        try:
            got = sha256_bytes(fetch(bundle_key(prev_wid, namespace)))
            older = parse_link(fetch(link_key(prev_wid, namespace)))
        except Exception as exc:
            return ChainCheck(
                False, f"window {prev_wid} of the chain unavailable: {exc}"[:300], tuple(walked)
            )
        if got != prev_sha or older.bundle_sha256 != prev_sha or older.window_id != prev_wid:
            return ChainCheck(
                False,
                f"window {prev_wid}: served bundle or link does not match the chained hash",
                tuple(walked),
            )
        walked.append(prev_wid)
        link = older
    return ChainCheck(
        False, f"chain longer than {max_depth} windows without reaching {known_wid}", tuple(walked)
    )


__all__ = [
    "AUDIT_FILE",
    "BUNDLE_FILE",
    "LINK_FILE",
    "LINK_FORMAT",
    "BundleLink",
    "ChainCheck",
    "audit_key",
    "bundle_key",
    "link_key",
    "parse_link",
    "publish_bundle_link",
    "published_bundle_sha256",
    "verify_chain",
]
