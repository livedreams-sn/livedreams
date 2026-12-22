"""The signer's check: verify a published window decision on CPU, then set the weights of the recomputation.

`livecam validator sign` runs it on the validator's own windows (the "primary" below is that validator), so a
broken or tampered evaluation server cannot make the signer send weights that its evidence does not support.

Pattern: SN56 G.O.D auditor + an on-chain bundle hash (SN64 chutes-audit, without its fail-open) + a hash
chain (SN20 Witness, Affine journal) — sim/docs/validator-best-practices.md §2.6, checklist items 13 and 26.

One pass (`follow_once`):

1. read the primary hotkey's commitment `lcb1|<window>|<bundle sha256>|<prev sha256>` from the chain;
2. download `windows/<window>/window_bundle.json` and `audit_inputs.json` over HTTP(S) from the public bucket;
3. check sha256(bundle bytes) == the committed hash, the bundle link and the chain of previous hashes back to
   the last bundle this signer verified, the bundle's window / validator hotkey, and that its policy hash is
   one this signer's manifest accepts;
4. recompute the whole decision from the audit inputs (`verify_launch_bundle`: gates, axes, duels, crown,
   payout, report cards, every session) and take the weights from the recomputation; the cut-off block hash
   behind the window seed must be the chain's; a window whose ladder, record or previous payout does not
   continue the previous anchored window is reported in `warnings`;
5. set weights with the shared weight setter (`livecam.chain.weights_cmd.run_weight_setter`): lock, timeout,
   inhibit file, version key, state before the chain call, landing check.

Fail closed: a missing or malformed commitment, an unavailable or oversized download, any hash or chain
mismatch, an unknown policy or a recompute mismatch → the signer re-submits ITS OWN last on-chain vector (or
sends nothing when it has none). It never zeroes weights and never copies the primary's weight row.

No GPU, no model API keys: the CV metrics and judge verdicts are inputs in the published audit; the signer
recomputes everything derived from them with the pinned policy.
"""

from __future__ import annotations

import contextlib
import json
import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import httpx

from livecam.chain.bundle_commit import (
    BundleCommitError,
    BundleCommitment,
    CommitmentReader,
    read_bundle_commitment,
)
from livecam.common.hashing import canonical_json, sha256_bytes
from livecam.common.schemas import WindowBundle
from livecam.publish.bundle_chain import (
    ChainCheck,
    audit_key,
    bundle_key,
    link_key,
    parse_link,
    verify_chain,
)

DEFAULT_BUNDLE_BASE_URL = "https://arena.livedreams.ai"
DEFAULT_MAX_BUNDLE_BYTES = 512 * 1024 * 1024
DEFAULT_HTTP_TIMEOUT_S = 60.0
FollowStatus = Literal["verified", "fail_closed"]


class FetchError(RuntimeError):
    """A published object could not be downloaded (missing, HTTP error, too large)."""


Fetch = Callable[[str], bytes]
BlockHash = Callable[[int], str | None]  # block number → hash on the signer's own node


class HttpFetcher:
    """GET `<base_url>/<key>` with a size cap. `file://` or a plain directory path reads a local mirror."""

    def __init__(
        self,
        base_url: str,
        *,
        max_bytes: int = DEFAULT_MAX_BUNDLE_BYTES,
        timeout_s: float = DEFAULT_HTTP_TIMEOUT_S,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.max_bytes = max_bytes
        self.timeout_s = timeout_s
        self._client = client
        self._local: Path | None = None
        if self.base_url.startswith("file://"):
            self._local = Path(self.base_url.removeprefix("file://"))
        elif not self.base_url.startswith(("http://", "https://")):
            self._local = Path(self.base_url)

    def __call__(self, key: str) -> bytes:
        if ".." in key.split("/") or key.startswith("/"):
            raise FetchError(f"unsafe key {key!r}")
        if self._local is not None:
            path = self._local / key
            if not path.is_file():
                raise FetchError(f"{path} not found")
            if path.stat().st_size > self.max_bytes:
                raise FetchError(f"{path} larger than {self.max_bytes} bytes")
            return path.read_bytes()
        url = f"{self.base_url}/{key}"
        own = self._client is None
        client = self._client or httpx.Client(timeout=self.timeout_s, follow_redirects=True)
        try:
            with client.stream("GET", url, headers={"Cache-Control": "no-cache"}) as resp:
                if resp.status_code != 200:
                    raise FetchError(f"GET {url}: HTTP {resp.status_code}")
                declared = resp.headers.get("content-length")
                if declared and declared.isdigit() and int(declared) > self.max_bytes:
                    raise FetchError(f"GET {url}: {declared} bytes > limit {self.max_bytes}")
                buf = bytearray()
                for chunk in resp.iter_bytes():
                    buf.extend(chunk)
                    if len(buf) > self.max_bytes:
                        raise FetchError(f"GET {url}: body larger than {self.max_bytes} bytes")
                return bytes(buf)
        except httpx.HTTPError as exc:
            raise FetchError(f"GET {url}: {exc}") from exc
        finally:
            if own:
                client.close()


@dataclass(frozen=True)
class FollowerConfig:
    netuid: int
    primary_hotkey: str
    accepted_policy_sha256: tuple[str, ...]
    state_dir: Path
    namespace: str | None = None
    max_chain_depth: int = 64

    @property
    def state_path(self) -> Path:
        return self.state_dir / "follower_state.json"

    @property
    def cache_dir(self) -> Path:
        return self.state_dir / "bundles"


@dataclass
class FollowDecision:
    """Outcome of verifying the on-chain head. `bundle` carries the RECOMPUTED weights when verified."""

    status: FollowStatus
    reason: str
    commitment: BundleCommitment | None = None
    bundle: WindowBundle | None = None
    errors: list[str] = field(default_factory=list)
    chain: ChainCheck | None = None
    from_cache: bool = False
    warnings: list[str] = field(default_factory=list)  # verified, but an operator should look at it

    @property
    def verified(self) -> bool:
        return self.status == "verified"

    def to_dict(self) -> dict[str, Any]:
        b = self.bundle
        return {
            "status": self.status,
            "reason": self.reason,
            "commitment": asdict(self.commitment) if self.commitment is not None else None,
            "window_id": b.window_id if b is not None else None,
            "outcome": b.outcome if b is not None else None,
            "king_hotkey": b.king_hotkey if b is not None else None,
            "recomputed_weights": dict(b.weights) if b is not None and self.verified else None,
            "policy_version": b.policy_version if b is not None else None,
            "policy_sha256": b.policy_sha256 if b is not None else None,
            "chain": asdict(self.chain) if self.chain is not None else None,
            "from_cache": self.from_cache,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }


# ----------------------------------------------------------------------------------------- state


def load_follower_state(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def save_follower_state(path: Path, state: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True, default=str), encoding="utf-8")
    os.replace(tmp, path)


def last_verified(state: Mapping[str, Any]) -> tuple[int, str] | None:
    lv = state.get("last_verified") or {}
    try:
        return int(lv["window_id"]), str(lv["bundle_sha256"])
    except (KeyError, TypeError, ValueError):
        return None


def record_verified(state: dict[str, Any], decision: FollowDecision, *, now: float, keep: int = 50) -> None:
    c = decision.commitment
    if c is None or not decision.verified:
        return
    state["last_verified"] = {
        "window_id": c.window_id,
        "bundle_sha256": c.bundle_sha256,
        "prev_bundle_sha256": c.prev_bundle_sha256,
        "commit_block": c.block,
        "verified_at": now,
    }
    hist = [h for h in state.get("history", []) if h.get("window_id") != c.window_id]
    hist.append({"window_id": c.window_id, "bundle_sha256": c.bundle_sha256, "commit_block": c.block})
    state["history"] = hist[-keep:]


# ----------------------------------------------------------------------------------------- verify


def _fail(reason: str, *, commitment: BundleCommitment | None = None, **kw: Any) -> FollowDecision:
    return FollowDecision(status="fail_closed", reason=reason, commitment=commitment, **kw)


def _cache_paths(cfg: FollowerConfig, c: BundleCommitment) -> tuple[Path, Path]:
    d = cfg.cache_dir / f"{c.window_id}-{c.bundle_sha256[:16]}"
    return d / "window_bundle.json", d / "audit_inputs.json"


def _download(fetch: Fetch, cfg: FollowerConfig, c: BundleCommitment) -> tuple[bytes, bytes, bool]:
    """Bundle and audit bytes, from the local cache when this exact bundle was downloaded before."""
    b_path, a_path = _cache_paths(cfg, c)
    if b_path.is_file() and a_path.is_file() and sha256_bytes(b_path.read_bytes()) == c.bundle_sha256:
        return b_path.read_bytes(), a_path.read_bytes(), True
    bundle_bytes = fetch(bundle_key(c.window_id, cfg.namespace))
    audit_bytes = fetch(audit_key(c.window_id, cfg.namespace))
    return bundle_bytes, audit_bytes, False


def _store_cache(cfg: FollowerConfig, c: BundleCommitment, bundle_bytes: bytes, audit_bytes: bytes) -> None:
    b_path, a_path = _cache_paths(cfg, c)
    b_path.parent.mkdir(parents=True, exist_ok=True)
    b_path.write_bytes(bundle_bytes)
    a_path.write_bytes(audit_bytes)
    # keep only the 8 newest windows
    dirs = sorted((p for p in cfg.cache_dir.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime)
    for old in dirs[:-8]:
        for f in old.iterdir():
            f.unlink(missing_ok=True)
        old.rmdir()


def recompute_bundle(
    bundle_bytes: bytes, audit_bytes: bytes
) -> tuple[WindowBundle | None, dict[str, float] | None, list[str]]:
    """Parse and recompute a launch-policy bundle. Returns (bundle, recomputed weights, errors)."""
    from livecam.publish.launch_bundle import LaunchAuditInputs, verify_launch_bundle

    try:
        raw_bundle = json.loads(bundle_bytes.decode("utf-8"))
        bundle = WindowBundle.model_validate(raw_bundle)
    except Exception as exc:
        return None, None, [f"window_bundle.json does not parse: {exc}"[:300]]
    try:
        raw = json.loads(audit_bytes.decode("utf-8"))
    except Exception as exc:
        return bundle, None, [f"audit_inputs.json does not parse: {exc}"[:300]]
    if not isinstance(raw, dict) or raw.get("format") != "launch-v1":
        return (
            bundle,
            None,
            ["audit inputs are not launch-v1: the signer only verifies launch-policy bundles"],
        )
    try:
        audit = LaunchAuditInputs.model_validate(raw)
    except Exception as exc:
        hint = " (written by a newer release: update this validator)" if "extra_forbidden" in str(exc) else ""
        return bundle, None, [f"audit inputs do not validate{hint}: {exc}"[:300]]
    res = verify_launch_bundle(bundle, audit, published=(raw_bundle, raw))
    if not res.ok:
        return bundle, None, list(res.errors)
    return bundle, dict(res.recomputed_weights), []


def chain_block_hash(sub: Any) -> BlockHash:
    """Block hashes from the signer's own node (None when it cannot tell)."""

    def read(block: int) -> str | None:
        try:
            return str(sub.block_info(block).hash) or None
        except Exception:
            return None

    return read


def continuity_warnings(fetch: Fetch, cfg: FollowerConfig, audit_bytes: bytes, window_id: int) -> list[str]:
    """Does this window start where the previous anchored one ended (ladder, record, payout)? The primary's
    state between windows is an input a recomputation alone cannot see."""
    from livecam.publish.launch_bundle import LaunchAuditInputs
    from livecam.scoring.launch import LadderRecord

    audit = LaunchAuditInputs.model_validate_json(audit_bytes)
    try:
        link = parse_link(fetch(link_key(window_id, cfg.namespace)))
        if link.prev_window_id is None:
            fresh = audit.ladder_before == LadderRecord() and audit.record_before is None
            return [] if fresh else ["first anchored window starts from an earlier ladder or record"]
        prev_bundle = fetch(bundle_key(link.prev_window_id, cfg.namespace))
        prev_audit = fetch(audit_key(link.prev_window_id, cfg.namespace))
        if sha256_bytes(prev_bundle) != link.prev_bundle_sha256:
            return [f"window {link.prev_window_id}: served bundle does not match the chained hash"]
        dec, errors = _recompute_decision(prev_bundle, prev_audit)
        if dec is None:
            return [f"previous window {link.prev_window_id} does not recompute: {errors[:2]}"]
    except Exception as exc:
        return [f"continuity with the previous window not checked: {exc}"[:300]]
    out = []
    if audit.ladder_before != dec.ladder_after:
        out.append(f"ladder does not continue window {link.prev_window_id}")
    if audit.record_before != dec.record_after:
        out.append(f"best consolation record does not continue window {link.prev_window_id}")
    if audit.previous_payout is None or audit.previous_payout.pay != dec.pay:
        out.append(f"previous payout is not the one of window {link.prev_window_id}")
    return out


def _recompute_decision(bundle_bytes: bytes, audit_bytes: bytes) -> tuple[Any, list[str]]:
    from livecam.publish.bundle import derive_window_seed
    from livecam.publish.launch_bundle import LaunchAuditInputs
    from livecam.scoring.launch import decide_window

    bundle = WindowBundle.model_validate_json(bundle_bytes)
    audit = LaunchAuditInputs.model_validate_json(audit_bytes)
    if bundle.audit_sha256 != sha256_bytes(canonical_json(json.loads(audit_bytes))):
        return None, ["audit_sha256 does not match the audit inputs"]
    seed = derive_window_seed(audit.cutoff_block_hash, bundle.revealed_secret)
    return decide_window(audit, bundle.price_table, seed), []


def evaluate_head(
    reader: CommitmentReader,
    fetch: Fetch,
    cfg: FollowerConfig,
    *,
    state: Mapping[str, Any] | None = None,
    block_hash: BlockHash | None = None,
) -> FollowDecision:
    """Verify the primary's current on-chain head. Never raises: every failure is a fail-closed decision."""
    st = state or {}
    try:
        c = read_bundle_commitment(reader, cfg.netuid, cfg.primary_hotkey)
    except BundleCommitError as exc:
        return _fail(f"primary commitment is malformed: {exc}")
    except Exception as exc:
        return _fail(f"cannot read the primary's commitment: {exc}"[:300])
    if c is None:
        return _fail(f"no bundle commitment by the primary {cfg.primary_hotkey} on netuid {cfg.netuid}")

    known = last_verified(st)
    if known is not None and c.window_id < known[0]:
        return _fail(
            f"on-chain head window {c.window_id} is older than the verified window {known[0]}", commitment=c
        )

    try:
        bundle_bytes, audit_bytes, cached = _download(fetch, cfg, c)
    except Exception as exc:
        return _fail(f"window {c.window_id} bundle download failed: {exc}"[:300], commitment=c)
    got = sha256_bytes(bundle_bytes)
    if got != c.bundle_sha256:
        return _fail(
            f"window {c.window_id}: sha256 of the served bundle {got} != committed {c.bundle_sha256}",
            commitment=c,
        )

    chain = verify_chain(
        fetch,
        head_window_id=c.window_id,
        head_bundle_sha256=c.bundle_sha256,
        head_prev_sha256=c.prev_bundle_sha256,
        known=known,
        namespace=cfg.namespace,
        max_depth=cfg.max_chain_depth,
    )
    if not chain.ok:
        return _fail(f"hash chain check failed: {chain.reason}", commitment=c, chain=chain)

    bundle, weights, errors = recompute_bundle(bundle_bytes, audit_bytes)
    if bundle is None or weights is None:
        return _fail(
            f"window {c.window_id}: recompute mismatch",
            commitment=c,
            chain=chain,
            errors=errors,
            bundle=bundle,
        )
    if bundle.window_id != c.window_id:
        return _fail(
            f"bundle window {bundle.window_id} != committed window {c.window_id}", commitment=c, chain=chain
        )
    if bundle.validator_hotkey and bundle.validator_hotkey != cfg.primary_hotkey:
        return _fail(
            f"bundle was produced by {bundle.validator_hotkey}, not the primary {cfg.primary_hotkey}",
            commitment=c,
            chain=chain,
        )
    if bundle.policy_sha256 not in cfg.accepted_policy_sha256:
        return _fail(
            f"policy {bundle.policy_version} ({bundle.policy_sha256[:12]}…) is not accepted by this "
            "signer's manifest: update the manifest after the announced policy change",
            commitment=c,
            chain=chain,
            bundle=bundle,
        )
    want = block_hash(bundle.cutoff_block) if block_hash is not None else None
    used = str(json.loads(audit_bytes).get("cutoff_block_hash", ""))
    if want is not None and want.lower() != used.lower():
        return _fail(
            f"window {c.window_id}: seed uses block hash {used[:18]}…, the chain has {want[:18]}… "
            f"at block {bundle.cutoff_block}",
            commitment=c,
            chain=chain,
        )
    warnings = continuity_warnings(fetch, cfg, audit_bytes, c.window_id)
    if not cached:
        with contextlib.suppress(OSError):  # a cache write failure never changes the decision
            _store_cache(cfg, c, bundle_bytes, audit_bytes)
    recomputed = bundle.model_copy(update={"weights": weights})
    return FollowDecision(
        status="verified",
        reason=(
            f"window {c.window_id} verified: hash, chain, policy and recomputed decision ({bundle.outcome})"
        ),
        commitment=c,
        bundle=recomputed,
        chain=chain,
        from_cache=cached,
        warnings=warnings,
    )


# ----------------------------------------------------------------------------------------- weights


@dataclass
class FollowOutcome:
    decision: FollowDecision
    weights_action: str
    weights_reason: str
    plan: dict[str, Any] | None = None
    landed: dict[str, Any] | None = None
    tx_hash: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision.to_dict(),
            "weights_action": self.weights_action,
            "weights_reason": self.weights_reason,
            "plan": self.plan,
            "landed": self.landed,
            "tx_hash": self.tx_hash,
        }


def follow_once(
    sub: Any,
    wallet: Any,
    *,
    reader: CommitmentReader,
    fetch: Fetch,
    cfg: FollowerConfig,
    setter_cfg: Any,
    hotkey_to_uid: Mapping[str, int] | None = None,
    set_weights: bool = True,
    now: float | None = None,
) -> FollowOutcome:
    """Verify the head and set the validator's weights (fail-closed → re-submit its own last vector)."""
    from livecam.chain.weights_cmd import run_weight_setter

    t = time.time() if now is None else now
    state = load_follower_state(cfg.state_path)
    decision = evaluate_head(reader, fetch, cfg, state=state, block_hash=chain_block_hash(sub))
    state["last_check"] = {"t": t, "status": decision.status, "reason": decision.reason[:300]}
    if decision.verified:
        record_verified(state, decision, now=t)
    save_follower_state(cfg.state_path, state)  # the verified head is recorded before any chain write
    if not set_weights:
        return FollowOutcome(decision, "verify_only", "weights not set (--verify-only)")
    h2u = dict(hotkey_to_uid) if hotkey_to_uid is not None else _hotkey_to_uid(sub, cfg.netuid)
    out = run_weight_setter(
        sub,
        wallet,
        bundle=decision.bundle if decision.verified else None,
        verified=decision.verified,
        hotkey_to_uid=h2u,
        cfg=setter_cfg,
        now=t,
    )
    return FollowOutcome(
        decision=decision,
        weights_action=out.action,
        weights_reason=out.reason,
        plan=asdict(out.plan) if out.plan is not None else None,
        landed=asdict(out.landed) if out.landed is not None else None,
        tx_hash=out.tx_hash,
    )


def _hotkey_to_uid(sub: Any, netuid: int) -> dict[str, int]:
    return {str(getattr(n, "hotkey", "")): int(getattr(n, "uid", -1)) for n in sub.neurons.all(netuid=netuid)}


__all__: Sequence[str] = (
    "DEFAULT_BUNDLE_BASE_URL",
    "FetchError",
    "FollowDecision",
    "FollowOutcome",
    "FollowerConfig",
    "HttpFetcher",
    "evaluate_head",
    "follow_once",
    "last_verified",
    "load_follower_state",
    "recompute_bundle",
    "record_verified",
    "save_follower_state",
)
