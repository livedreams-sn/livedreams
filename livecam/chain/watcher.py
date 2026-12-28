"""WP1 on-chain commitment watcher enforcing TZ §5.1 / ADR-001 rules."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from livecam.chain.client import ChainSource, RawChainCommitment
from livecam.common.ids import new_trace_id, window_id_for_block
from livecam.common.schemas import MAX_COMMIT_BYTES, ChainCommitV2
from livecam.miner.adapter_repo import artifact_hash_for
from livecam.obs.indexer import ChainIndexerStore, IndexedCommitment
from livecam.obs.logger import ObsLogger


@dataclass(frozen=True)
class PollSummary:
    block: int
    netuid: int
    neurons_count: int
    commitments_seen: int
    accepted: list[IndexedCommitment]
    rejected_count: int
    # hotkey → why its current commitment is not taken (published in the window's intake.json)
    rejected: dict[str, str] = field(default_factory=dict)


class CommitWatcher:
    """Polls chain commitments, validates §5.1 rules, deduplicates, and indexes state."""

    def __init__(
        self,
        source: ChainSource,
        store: ChainIndexerStore,
        *,
        logger: ObsLogger | None = None,
    ) -> None:
        self._source = source
        self._store = store
        self._logger = logger
        self._seen_rejected: set[tuple[str, int, str]] = set()
        self._rejected_now: dict[str, str] = {}

    def poll_once(self, netuid: int, *, snapshot: bool = True) -> PollSummary:
        """`snapshot=False` skips the metagraph row per neuron (the frequent queue pass)."""
        block = self._source.current_block()
        neurons = self._source.list_neurons(netuid)
        raw_commits = self._source.list_commitments(netuid)

        hotkey_to_coldkey = {n.hotkey: n.coldkey for n in neurons}
        self._store.record_block(
            block=block,
            netuid=netuid,
            neurons=neurons if snapshot else [],
            commitments_count=len(raw_commits),
        )
        if self._logger is not None:
            self._logger.log(
                "obs",
                "chain.indexer.block_indexed",
                block=block,
                window_id=window_id_for_block(block),
                reason="indexed block metagraph and commitments",
                inputs={
                    "neurons_count": len(neurons),
                    "commitments_count": len(raw_commits),
                    "lag_blocks": 0,
                },
            )

        accepted: list[IndexedCommitment] = []
        rejected_count = 0
        self._rejected_now = {}

        # Deterministic ordering: earliest block first, then hotkey
        for raw in sorted(raw_commits, key=lambda r: (r.block, r.hotkey)):
            result = self._process_one(raw, netuid=netuid, hotkey_to_coldkey=hotkey_to_coldkey)
            if result is True:
                continue  # already processed previously
            if isinstance(result, IndexedCommitment):
                accepted.append(result)
            else:
                rejected_count += 1

        return PollSummary(
            block=block,
            netuid=netuid,
            neurons_count=len(neurons),
            commitments_seen=len(raw_commits),
            accepted=accepted,
            rejected_count=rejected_count,
            rejected=dict(self._rejected_now),
        )

    def _process_one(
        self,
        raw: RawChainCommitment,
        *,
        netuid: int,
        hotkey_to_coldkey: dict[str, str],
    ) -> IndexedCommitment | bool:
        trace_id = new_trace_id()
        coldkey = hotkey_to_coldkey.get(raw.hotkey)
        win_id = window_id_for_block(raw.block)

        # Already accepted for this hotkey?
        if self._store.has_hotkey(raw.hotkey):
            existing = next(
                (c for c in self._store.list_accepted_commitments() if c.hotkey == raw.hotkey),
                None,
            )
            if existing is not None and existing.raw_json == raw.data:
                return True  # idempotent re-read of same on-chain commitment
            self._emit_reject(
                raw=raw,
                coldkey=coldkey,
                window_id=win_id,
                trace_id=trace_id,
                error_code="duplicate_hotkey_commit",
                reason="one artifact per hotkey forever (TZ §5.1)",
            )
            return False

        if raw.hotkey not in hotkey_to_coldkey:
            self._emit_reject(
                raw=raw,
                coldkey=None,
                window_id=win_id,
                trace_id=trace_id,
                error_code="unregistered_hotkey",
                reason="hotkey not registered in subnet metagraph",
            )
            return False

        raw_bytes = raw.data.encode("utf-8")
        if len(raw_bytes) > MAX_COMMIT_BYTES:
            self._emit_reject(
                raw=raw,
                coldkey=coldkey,
                window_id=win_id,
                trace_id=trace_id,
                error_code="commit_too_large",
                reason=f"raw commitment size {len(raw_bytes)} exceeds {MAX_COMMIT_BYTES} bytes",
            )
            return False

        try:
            parsed = ChainCommitV2.model_validate(json.loads(raw.data))
        except Exception as exc:
            self._emit_reject(
                raw=raw,
                coldkey=coldkey,
                window_id=win_id,
                trace_id=trace_id,
                error_code="invalid_schema",
                reason=str(exc),
            )
            return False

        # The hash is what makes two commitments "the same artifact": it must be the one of this repository,
        # revision and manifest, or a copy would only need a made-up hash.
        expected = artifact_hash_for(parsed.hf_repo, parsed.hf_revision, parsed.manifest_sha256)
        if parsed.artifact_hash != expected:
            self._emit_reject(
                raw=raw,
                coldkey=coldkey,
                window_id=win_id,
                trace_id=trace_id,
                error_code="artifact_hash_mismatch",
                reason=f"artifact_hash {parsed.artifact_hash} != {expected} of the committed repository",
                artifact_hash=parsed.artifact_hash,
            )
            return False

        # repository names are case-insensitive on the Hub, the hash is not
        ref = (parsed.hf_repo.lower(), parsed.hf_revision)
        same_ref = any(
            (c.hf_repo.lower(), c.hf_revision) == ref for c in self._store.list_accepted_commitments()
        )
        if same_ref or self._store.has_artifact_hash(parsed.artifact_hash):
            self._emit_reject(
                raw=raw,
                coldkey=coldkey,
                window_id=win_id,
                trace_id=trace_id,
                error_code="duplicate_artifact_hash",
                reason=f"artifact_hash {parsed.artifact_hash} already committed globally",
                artifact_hash=parsed.artifact_hash,
            )
            return False

        record = IndexedCommitment(
            hotkey=raw.hotkey,
            netuid=netuid,
            block=raw.block,
            window_id=win_id,
            artifact_hash=parsed.artifact_hash,
            hf_repo=parsed.hf_repo,
            hf_revision=parsed.hf_revision,
            status="accepted",
            reason="valid ChainCommitV2",
            raw_json=raw.data,
        )
        self._store.record_accepted_commitment(record)

        if self._logger is not None:
            self._logger.log(
                "chain",
                "chain.artifact.committed",
                window_id=win_id,
                block=raw.block,
                hotkey=raw.hotkey,
                coldkey=coldkey,
                artifact_hash=parsed.artifact_hash,
                trace_id=trace_id,
                reason="accepted valid first-time artifact commitment",
                inputs={
                    "hf_repo": parsed.hf_repo,
                    "hf_revision": parsed.hf_revision,
                    "gpu_model": parsed.setup.gpu_model,
                    "gpu_count": parsed.setup.gpu_count,
                    "n_streams": parsed.n_streams,
                },
            )
        return record

    def _emit_reject(
        self,
        *,
        raw: RawChainCommitment,
        coldkey: str | None,
        window_id: int,
        trace_id: str,
        error_code: str,
        reason: str,
        artifact_hash: str | None = None,
    ) -> None:
        self._rejected_now[raw.hotkey] = f"{error_code}: {reason}"[:300]
        key = (raw.hotkey, raw.block, error_code)
        if key in self._seen_rejected:
            return
        self._seen_rejected.add(key)
        if self._logger is not None:
            self._logger.log(
                "chain",
                "chain.artifact.rejected",
                level="warning",
                window_id=window_id,
                block=raw.block,
                hotkey=raw.hotkey,
                coldkey=coldkey,
                artifact_hash=artifact_hash,
                trace_id=trace_id,
                reason=reason,
                inputs={
                    "error_code": error_code,
                    "raw_size_bytes": len(raw.data.encode("utf-8")),
                },
            )
