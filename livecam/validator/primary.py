"""Primary validator side of the follower protocol: anchor a published window bundle on chain.

After `livecam window run` has published `windows/<id>/` (bundle last), `anchor_window`:

1. reads the published bundle and audit back from the public store and re-verifies them
   (`verify_launch_bundle`): a bundle that does not recompute is never anchored;
2. finds the previous anchor: our current on-chain commitment (source of truth), else the local state file;
   the same window with the same hash is a no-op, the same window with another hash or an older window is
   refused (an anchored window is immutable);
3. writes `windows/<id>/bundle_link.json` (window, hash, previous window, previous hash);
4. commits `lcb1|<id>|<sha256>|<prev sha256>` (dry run unless `execute`), then reads it back.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from livecam.chain.bundle_commit import (
    BUNDLE_CHANNEL,
    BundleCommitment,
    BundleCommitResult,
    CommitBackend,
    CommitmentReader,
    read_bundle_commitment,
    submit_bundle_commitment,
)
from livecam.common.hashing import sha256_bytes
from livecam.publish.bundle_chain import BundleLink, audit_key, bundle_key, link_key, publish_bundle_link
from livecam.storage.store import ObjectStore
from livecam.validator.follow import recompute_bundle

AnchorAction = Literal["anchored", "dry_run", "already_anchored", "refused", "failed"]


@dataclass
class AnchorResult:
    action: AnchorAction
    reason: str
    window_id: int
    bundle_sha256: str = ""
    prev: dict[str, Any] | None = None
    link_written: bool = False
    commit: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _load_state(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _save_state(path: Path, state: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True, default=str), encoding="utf-8")
    os.replace(tmp, path)


def anchor_window(
    store: ObjectStore,
    sub: Any,
    wallet: Any,
    *,
    window_id: int,
    netuid: int,
    validator_hotkey: str,
    reader: CommitmentReader,
    state_path: Path,
    namespace: str | None = None,
    backend: CommitBackend = "legacy",
    channel: int = BUNDLE_CHANNEL,
    execute: bool = False,
    proxy_for: str | None = None,
    signer: Literal["hotkey", "coldkey"] = "hotkey",
    submit: Any = None,
) -> AnchorResult:
    """Anchor window `window_id` of the public store on chain. Never raises on chain errors: reports them."""
    try:
        bundle_bytes = store.get_bytes(bundle_key(window_id, namespace))
        audit_bytes = store.get_bytes(audit_key(window_id, namespace))
    except FileNotFoundError as exc:
        return AnchorResult("refused", f"window {window_id} is not published: {exc}", window_id)
    sha = sha256_bytes(bundle_bytes)
    bundle, weights, errors = recompute_bundle(bundle_bytes, audit_bytes)
    if bundle is None or weights is None:
        return AnchorResult(
            "refused", f"published bundle does not recompute: {'; '.join(errors)[:300]}", window_id, sha
        )
    if bundle.window_id != window_id:
        return AnchorResult("refused", f"bundle says window {bundle.window_id}", window_id, sha)
    if bundle.validator_hotkey and bundle.validator_hotkey != validator_hotkey:
        return AnchorResult(
            "refused",
            f"bundle validator {bundle.validator_hotkey} != committing hotkey {validator_hotkey}",
            window_id,
            sha,
        )

    state = _load_state(state_path)
    try:
        head = read_bundle_commitment(reader, netuid, validator_hotkey)
    except Exception as exc:
        return AnchorResult("failed", f"cannot read our current commitment: {exc}"[:300], window_id, sha)
    prev: BundleLink | None = None
    if head is not None:
        if head.window_id == window_id:
            if head.bundle_sha256 == sha:
                return AnchorResult(
                    "already_anchored", "this bundle is already the on-chain head", window_id, sha
                )
            return AnchorResult(
                "refused",
                f"window {window_id} is already anchored with {head.bundle_sha256}: "
                "anchored windows are immutable",
                window_id,
                sha,
            )
        if head.window_id > window_id:
            return AnchorResult(
                "refused", f"on-chain head is window {head.window_id}, newer than {window_id}", window_id, sha
            )
        prev = BundleLink(window_id=head.window_id, bundle_sha256=head.bundle_sha256)
    else:
        la = state.get("last_anchored") or {}
        if la.get("window_id") is not None and la.get("bundle_sha256"):
            if int(la["window_id"]) >= window_id:
                return AnchorResult(
                    "refused", f"local state already anchored window {la['window_id']}", window_id, sha
                )
            prev = BundleLink(window_id=int(la["window_id"]), bundle_sha256=str(la["bundle_sha256"]))
    prev_d = {"window_id": prev.window_id, "bundle_sha256": prev.bundle_sha256} if prev is not None else None
    commitment = BundleCommitment(
        window_id=window_id,
        bundle_sha256=sha,
        prev_bundle_sha256=prev.bundle_sha256 if prev is not None else None,
    )

    if execute:
        publish_bundle_link(store, window_id=window_id, bundle_sha256=sha, prev=prev, namespace=namespace)
    do_submit = submit or submit_bundle_commitment
    try:
        res: BundleCommitResult = do_submit(
            sub,
            wallet,
            commitment,
            netuid=netuid,
            backend=backend,
            channel=channel,
            dry_run=not execute,
            proxy_for=proxy_for,
            signer=signer,
        )
    except Exception as exc:
        return AnchorResult(
            "failed", f"commitment failed: {exc}"[:300], window_id, sha, prev=prev_d, link_written=execute
        )
    commit_d = asdict(res)
    if not execute:
        return AnchorResult(
            "dry_run" if res.success else "failed",
            f"dry run: would write {link_key(window_id, namespace)} and commit {res.payload}; {res.reason}",
            window_id,
            sha,
            prev=prev_d,
            commit=commit_d,
        )
    if not res.success:
        return AnchorResult(
            "failed", res.reason, window_id, sha, prev=prev_d, link_written=True, commit=commit_d
        )
    state["last_anchored"] = {
        "window_id": window_id,
        "bundle_sha256": sha,
        "prev_bundle_sha256": commitment.prev_bundle_sha256,
        "tx_hash": res.tx_hash,
        "landed": res.landed,
        "t": time.time(),
    }
    _save_state(state_path, state)
    return AnchorResult(
        "anchored", res.reason, window_id, sha, prev=prev_d, link_written=True, commit=commit_d
    )


__all__ = ["AnchorResult", "anchor_window"]
