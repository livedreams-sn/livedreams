"""Bittensor v11 Subtensor adapter and ChainSource protocol (WP1)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from livecam.obs.indexer import IndexedNeuron


@dataclass(frozen=True)
class RawChainCommitment:
    """Normalized on-chain commitment row returned by ChainSource."""

    hotkey: str
    uid: int | None
    block: int
    data: str


class ChainSource(Protocol):
    """Read-only chain interface (real Bittensor v11 or fake for unit tests)."""

    def current_block(self) -> int: ...

    def list_neurons(self, netuid: int) -> list[IndexedNeuron]: ...

    def list_commitments(self, netuid: int) -> list[RawChainCommitment]: ...


def _decode_commitment_fields(fields: list[Any]) -> str:
    """Decode Commitments pallet Raw*/BigRaw fields whether hex-encoded or already UTF-8."""
    chunks: list[bytes] = []
    for entry in fields:
        items = entry.items() if isinstance(entry, dict) else []
        for variant, value in items:
            if not (str(variant).startswith("Raw") or str(variant) == "BigRaw"):
                continue
            if isinstance(value, (bytes, bytearray)):
                chunks.append(bytes(value))
            elif isinstance(value, str):
                if value.startswith("0x"):
                    try:
                        chunks.append(bytes.fromhex(value[2:]))
                        continue
                    except ValueError:
                        pass
                chunks.append(value.encode("utf-8"))
    raw = b"".join(chunks)
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return "0x" + raw.hex()


def _read_channel_commitment_safe(
    sub: Any, *, netuid: int, mechid: int, channel: int, hotkey: str
) -> tuple[int, str] | None:
    """Read v2 channel commitment, working around SDK 11.3.7 BigRaw UTF-8 ValueError."""
    try:
        cc = sub.read(
            "channel_commitment",
            netuid=netuid,
            mechid=mechid,
            channel=channel,
            hotkey_ss58=hotkey,
        )
        if cc is None:
            return None
        return int(getattr(cc, "block", 0)), str(getattr(cc, "data", "") or "")
    except ValueError:
        # SDK 11.3.7 bug: BigRaw (>128 B) is already decoded as UTF-8 by transport, causing
        # bytes.fromhex() to fail inside bittensor.reads.identity._decode_commitment_data.
        import bittensor as bt

        storage_index = mechid * 65536 + netuid
        rec = sub.query(bt.storage.Commitments.ChannelCommitmentOf, [storage_index, hotkey, channel])
        if not isinstance(rec, dict):
            return None
        info = rec.get("info") or {}
        fields = info.get("fields") or []
        return int(rec.get("block", 0)), _decode_commitment_fields(fields)


class BittensorChainSource:
    """Live Bittensor SDK v11 read-only chain client."""

    def __init__(self, network: str = "local") -> None:
        self.network = network
        self._sub: Any = None

    def __enter__(self) -> BittensorChainSource:
        import bittensor as bt

        self._sub = bt.Subtensor(self.network)
        self._sub.__enter__()
        return self

    def __exit__(self, *args: object) -> None:
        if self._sub is not None:
            self._sub.__exit__(*args)
            self._sub = None

    def _require_sub(self) -> Any:
        if self._sub is None:
            raise RuntimeError("BittensorChainSource must be used as a context manager")
        return self._sub

    def current_block(self) -> int:
        sub = self._require_sub()
        blk = sub.block
        return int(blk() if callable(blk) else blk)

    def list_neurons(self, netuid: int) -> list[IndexedNeuron]:
        sub = self._require_sub()
        raw_neurons = sub.neurons.all(netuid=netuid)
        out: list[IndexedNeuron] = []
        for n in raw_neurons:
            stake_raw = getattr(n, "total_stake", 0.0)
            if hasattr(stake_raw, "alpha") and getattr(stake_raw, "netuid", 0) != 0:
                stake_val = float(stake_raw.alpha)
            elif hasattr(stake_raw, "tao"):
                stake_val = float(stake_raw.tao)
            else:
                stake_val = float(stake_raw)
            out.append(
                IndexedNeuron(
                    uid=int(getattr(n, "uid", 0)),
                    hotkey=str(getattr(n, "hotkey", "")),
                    coldkey=str(getattr(n, "coldkey", "")),
                    stake_tao=stake_val,
                    incentive=float(getattr(n, "incentive", 0.0)),
                    dividends=float(getattr(n, "dividends", 0.0)),
                )
            )
        return out

    def list_commitments(self, netuid: int, *, mechid: int = 0, channel: int = 0) -> list[RawChainCommitment]:
        sub = self._require_sub()
        out: list[RawChainCommitment] = []
        seen_hotkeys: set[str] = set()

        # 1. Bittensor v11 independent channel commitments (written by SetChannelCommitment)
        neurons = self.list_neurons(netuid)
        for n in neurons:
            res = _read_channel_commitment_safe(
                sub, netuid=netuid, mechid=mechid, channel=channel, hotkey=n.hotkey
            )
            if res is None:
                continue
            block, data = res
            if data:
                seen_hotkeys.add(n.hotkey)
                out.append(
                    RawChainCommitment(
                        hotkey=n.hotkey,
                        uid=n.uid,
                        block=block,
                        data=data,
                    )
                )

        # 2. Fallback: legacy subnet commitments pallet entries
        rows = sub.identity.commitments(netuid=netuid)
        for row in rows:
            if isinstance(row, dict):
                hotkey = str(row.get("hotkey", ""))
                uid_val = row.get("uid")
                block = int(row.get("block", 0))
                data = row.get("commitment") or row.get("data") or ""
            else:
                hotkey = str(getattr(row, "hotkey", ""))
                uid_val = getattr(row, "uid", None)
                block = int(getattr(row, "block", 0))
                data = getattr(row, "data", None) or getattr(row, "commitment", "") or ""
            if not hotkey or not data or hotkey in seen_hotkeys:
                continue
            if str(data).startswith("lcb1|"):
                continue  # a validator's bundle anchor (livecam.chain.bundle_commit), not a miner commit
            out.append(
                RawChainCommitment(
                    hotkey=hotkey,
                    uid=int(uid_val) if uid_val is not None else None,
                    block=block,
                    data=str(data),
                )
            )
        return out
