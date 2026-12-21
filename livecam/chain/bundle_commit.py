"""On-chain anchor of a published window bundle (validator-best-practices §2.6, checklist item 13).

After a window the primary validator publishes `windows/<id>/window_bundle.json` and commits

    lcb1|<window_id>|<sha256(window_bundle.json bytes)>|<prev_bundle_sha256 or "-">

as its Bittensor commitment on the subnet. Followers read that commitment, download the bundle over plain
HTTP(S), check the hash, recompute the decision on CPU and set their own weights (`livecam validator follow`).

Two write paths (SDK v11 has no intent for the legacy commitment, so the first one is a raw call):

* `legacy` (default): `Commitments.set_commitment`, signed by the validator **hotkey**, free (`Pays::No`),
  allowed through a `Validate` proxy (`Proxy.proxy(real=<validator hotkey>, Validate, ...)`), so an ops key on
  the server is enough and no coldkey is ever needed. Refused by the chain when commit burn is enabled on
  mechanism 0 / channel 0 (`FreeCommitmentDisabled`).
* `channel`: `SetChannelCommitment` intent on a dedicated channel. Coldkey-signed (and may pay a TAO burn),
  not covered by the `Validate` proxy: only for operators who sign from a separate signer host.

The payload is <= 512 bytes (`BigRaw`). Reads go through the SDK `commitment` / `channel_commitment` reads
with the same BigRaw fallback as `livecam.chain.client`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from livecam.chain.client import _decode_commitment_fields

BUNDLE_COMMIT_PREFIX = "lcb1"
GENESIS_PREV = "-"
BUNDLE_CHANNEL = 7  # channel used by the `channel` backend (miners use channel 0)
CommitBackend = Literal["legacy", "channel"]

_SHA_RE = re.compile(r"^[0-9a-f]{64}$")


class BundleCommitError(ValueError):
    """A commitment string is not a valid `lcb1` bundle anchor."""


@dataclass(frozen=True)
class BundleCommitment:
    """Decoded bundle anchor: window id, bundle hash, previous bundle hash (None for the first window)."""

    window_id: int
    bundle_sha256: str
    prev_bundle_sha256: str | None
    block: int | None = None  # block of the on-chain record (reads only)
    hotkey: str = ""

    def __post_init__(self) -> None:
        if self.window_id < 0:
            raise BundleCommitError(f"window_id must be >= 0, got {self.window_id}")
        if not _SHA_RE.match(self.bundle_sha256):
            raise BundleCommitError(f"bundle_sha256 must be 64 lowercase hex chars: {self.bundle_sha256!r}")
        if self.prev_bundle_sha256 is not None and not _SHA_RE.match(self.prev_bundle_sha256):
            raise BundleCommitError(
                f"prev_bundle_sha256 must be 64 lowercase hex chars or None: {self.prev_bundle_sha256!r}"
            )
        if self.prev_bundle_sha256 == self.bundle_sha256:
            raise BundleCommitError("prev_bundle_sha256 equals bundle_sha256: a bundle cannot follow itself")

    def encode(self) -> str:
        prev = self.prev_bundle_sha256 or GENESIS_PREV
        return f"{BUNDLE_COMMIT_PREFIX}|{self.window_id}|{self.bundle_sha256}|{prev}"


def is_bundle_commitment(data: str) -> bool:
    return data.startswith(BUNDLE_COMMIT_PREFIX + "|")


def decode_bundle_commitment(data: str, *, block: int | None = None, hotkey: str = "") -> BundleCommitment:
    """Parse an `lcb1|...` string. Raises BundleCommitError on anything else (fail closed)."""
    text = (data or "").strip()
    parts = text.split("|")
    if len(parts) != 4 or parts[0] != BUNDLE_COMMIT_PREFIX:
        raise BundleCommitError(f"not an {BUNDLE_COMMIT_PREFIX} bundle commitment: {text[:80]!r}")
    _, wid, sha, prev = parts
    if not wid.isdigit():
        raise BundleCommitError(f"window id is not a non-negative integer: {wid!r}")
    return BundleCommitment(
        window_id=int(wid),
        bundle_sha256=sha,
        prev_bundle_sha256=None if prev == GENESIS_PREV else prev,
        block=block,
        hotkey=hotkey,
    )


# ---------------------------------------------------------------------------------------------- reads


class CommitmentReader(Protocol):
    """What the follower needs from the chain (real SDK adapter below, fakes in tests)."""

    def read_commitment(self, netuid: int, hotkey: str) -> tuple[int, str] | None:
        """(block, utf-8 data) of `hotkey`'s commitment on `netuid`, or None."""
        ...


class SubtensorCommitmentReader:
    """Reads the legacy commitment (`CommitmentOf`) or a channel commitment with the SDK v11 sync client."""

    def __init__(self, sub: Any, *, backend: CommitBackend = "legacy", channel: int = BUNDLE_CHANNEL) -> None:
        self._sub = sub
        self._backend = backend
        self._channel = channel

    def read_commitment(self, netuid: int, hotkey: str) -> tuple[int, str] | None:
        if self._backend == "channel":
            from livecam.chain.client import _read_channel_commitment_safe

            return _read_channel_commitment_safe(
                self._sub, netuid=netuid, mechid=0, channel=self._channel, hotkey=hotkey
            )
        try:
            rec = self._sub.read("commitment", netuid=netuid, hotkey_ss58=hotkey)
            if rec is None:
                return None
            return int(getattr(rec, "block", 0) or 0), str(getattr(rec, "data", "") or "")
        except ValueError:
            # BigRaw decode workaround (see livecam.chain.client._read_channel_commitment_safe)
            import bittensor as bt

            raw = self._sub.query(bt.storage.Commitments.CommitmentOf, [netuid, hotkey])
            if not isinstance(raw, dict):
                return None
            fields = (raw.get("info") or {}).get("fields") or []
            return int(raw.get("block", 0) or 0), _decode_commitment_fields(list(fields))


def read_bundle_commitment(reader: CommitmentReader, netuid: int, hotkey: str) -> BundleCommitment | None:
    """The primary's current bundle anchor, or None when it has no (bundle) commitment.

    Raises BundleCommitError if the commitment exists but is malformed (callers fail closed either way).
    """
    rec = reader.read_commitment(netuid, hotkey)
    if rec is None:
        return None
    block, data = rec
    if not data or not is_bundle_commitment(data):
        return None
    return decode_bundle_commitment(data, block=block, hotkey=hotkey)


# ---------------------------------------------------------------------------------------------- writes


@dataclass(frozen=True)
class BundleCommitResult:
    commitment: BundleCommitment
    payload: str
    backend: CommitBackend
    executed: bool
    success: bool
    reason: str
    tx_hash: str | None = None
    landed: bool | None = None


def legacy_commitment_call(netuid: int, payload: str) -> Any:
    """Raw `Commitments.set_commitment(netuid, info)` builder (hotkey-signed, free)."""
    import bittensor as bt
    from bittensor.intents.commitments import commitment_info

    info, _ = commitment_info(payload, encoding="utf8")
    return bt.calls.Commitments.set_commitment(netuid=netuid, info=info)


def free_commitment_disabled(sub: Any, netuid: int) -> bool | None:
    """True when commit burn is enabled on mechanism 0 / channel 0 (legacy free commitments refused)."""
    try:
        rec = sub.read("commit_burn", netuid=netuid, mechid=0, channel=0)
    except Exception:
        return None
    if rec is None:
        return False
    enabled = rec.get("enabled") if isinstance(rec, dict) else getattr(rec, "enabled", None)
    return bool(enabled)


def submit_bundle_commitment(
    sub: Any,
    wallet: Any,
    commitment: BundleCommitment,
    *,
    netuid: int,
    backend: CommitBackend = "legacy",
    channel: int = BUNDLE_CHANNEL,
    dry_run: bool = True,
    proxy_for: str | None = None,
    proxy_type: str = "Validate",
    signer: Literal["hotkey", "coldkey"] = "hotkey",
    verify: bool = True,
) -> BundleCommitResult:
    """Commit a bundle anchor. Dry run (default) builds and validates the call without submitting it.

    `proxy_for`: the validator hotkey whose commitment this is, when `wallet` is a `Validate` proxy of it.
    After a real submission the commitment is read back (`landed`); a mismatch is reported, never raised.
    """
    payload = commitment.encode()
    if len(payload.encode("utf-8")) > 512:  # pragma: no cover - the format cannot exceed this
        raise BundleCommitError("bundle commitment payload exceeds 512 bytes")
    if backend == "channel":
        import bittensor as bt

        intent = bt.SetChannelCommitment(
            netuid=netuid, mechid=0, channel=channel, data=payload, encoding="utf8", hotkey_ss58=proxy_for
        )
        plan = sub.plan(intent, wallet)
        ok = bool(getattr(plan, "ok", True))
        if dry_run or not ok:
            return BundleCommitResult(
                commitment=commitment,
                payload=payload,
                backend=backend,
                executed=False,
                success=ok,
                reason="dry-run plan succeeded" if ok else f"plan failed: {getattr(plan, 'warnings', '')}",
            )
        res = sub.execute(intent, wallet)
    else:
        import bittensor as bt

        call = legacy_commitment_call(netuid, payload)
        if proxy_for is not None:
            call = bt.calls.Proxy.proxy(real=proxy_for, force_proxy_type=proxy_type, call=sub.compose(call))
        if dry_run:
            disabled = free_commitment_disabled(sub, netuid)
            sub.compose(call)  # validates the call against the live runtime metadata
            if disabled:
                return BundleCommitResult(
                    commitment=commitment,
                    payload=payload,
                    backend=backend,
                    executed=False,
                    success=False,
                    reason="commit burn is enabled on mechanism 0 / channel 0: the legacy free commitment "
                    "would be refused (FreeCommitmentDisabled); use --backend channel",
                )
            return BundleCommitResult(
                commitment=commitment,
                payload=payload,
                backend=backend,
                executed=False,
                success=True,
                reason="dry run: call composed, not submitted",
            )
        res = sub.submit_call(call, wallet, signer=signer, shielded=False)
    success = bool(getattr(res, "success", False))
    tx_hash = getattr(res, "tx_hash", None) or getattr(res, "extrinsic_hash", None)
    reason = "commitment submitted" if success else str(getattr(res, "error", None) or "submit failed")
    landed: bool | None = None
    if success and verify:
        owner = proxy_for or _wallet_hotkey(wallet)
        try:
            got = read_bundle_commitment(
                SubtensorCommitmentReader(sub, backend=backend, channel=channel), netuid, owner
            )
            landed = got is not None and got.encode() == payload
        except Exception as exc:  # a read failure is reported, never raised
            landed = False
            reason += f"; read-back failed: {exc}"[:200]
        if not landed:
            reason += "; commitment not visible on chain yet (check again after the next block)"
    return BundleCommitResult(
        commitment=commitment,
        payload=payload,
        backend=backend,
        executed=True,
        success=success,
        reason=reason,
        tx_hash=str(tx_hash) if tx_hash else None,
        landed=landed,
    )


def _wallet_hotkey(wallet: Any) -> str:
    try:
        return str(wallet.hotkey.ss58_address)
    except Exception:
        return ""


__all__ = [
    "BUNDLE_CHANNEL",
    "BUNDLE_COMMIT_PREFIX",
    "BundleCommitError",
    "BundleCommitResult",
    "BundleCommitment",
    "CommitBackend",
    "CommitmentReader",
    "SubtensorCommitmentReader",
    "decode_bundle_commitment",
    "free_commitment_disabled",
    "is_bundle_commitment",
    "legacy_commitment_call",
    "read_bundle_commitment",
    "submit_bundle_commitment",
]
