"""Versioned structured event schema and catalog (TZ WP16)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from livecam import HARNESS_VERSION, JUDGES_VERSION, METRICS_VERSION, SPEC_VERSION
from livecam.common.ids import utc_now_iso

LogLevel = Literal["debug", "info", "warning", "error", "critical"]

ComponentName = Literal[
    "chain",
    "artifact",
    "harness",
    "tapes",
    "nodes",
    "pricing",
    "metrics",
    "judges",
    "scoring",
    "scheduler",
    "publish",
    "obs",
]


@dataclass(frozen=True)
class EventSpec:
    """Metadata for one registered event type in the WP16 catalog."""

    name: str
    component: ComponentName
    description: str
    when: str
    key_inputs: tuple[str, ...]
    dashboards: tuple[str, ...] = ()
    alerts: tuple[str, ...] = ()


EVENT_CATALOG: dict[str, EventSpec] = {
    spec.name: spec
    for spec in [
        # Chain (WP1)
        # Launch pipeline / remote evaluation (registered after the VPS run found unregistered events
        # crashing `livecam window run`; tests/unit/test_obs_catalog_complete.py keeps this list complete)
        EventSpec(
            name="scheduler.prefetch.error",
            component="scheduler",
            description="Prefetching a candidate (rent, setup, serve) raised; measure() records the fault",
            when="Prefetch thread catches an exception for one candidate",
            key_inputs=("hotkey",),
            dashboards=("window-live",),
        ),
        EventSpec(
            name="scheduler.candidate.error",
            component="scheduler",
            description="Evaluating one candidate raised; the candidate is isolated, the window continues",
            when="Per-candidate isolation catches an exception",
            key_inputs=("hotkey", "phase"),
            dashboards=("window-live",),
        ),
        EventSpec(
            name="scheduler.candidate.idle",
            component="scheduler",
            description="A challenger that performs no request in its first judged calls is stopped",
            when="SCREENING: `eligibility.idle_stop_calls` judged calls show no performed request",
            key_inputs=("hotkey",),
            dashboards=("window-live",),
        ),
        EventSpec(
            name="scheduler.candidate.reclassified",
            component="scheduler",
            description="A miner fault whose failure also hit another artifact is reclassified as infra",
            when="CLOSING: the evaluator reports a shared cause for a candidate's adapter miner fault",
            key_inputs=("hotkey",),
            dashboards=("window-live",),
        ),
        EventSpec(
            name="scheduler.coldkey.banned",
            component="scheduler",
            description="Coldkey banned for a hard-ban content violation (e.g. minor_suspected)",
            when="Policy gate reports a hard-ban violation",
            key_inputs=("hotkey", "coldkey", "windows"),
            dashboards=("window-live", "safety"),
        ),
        EventSpec(
            name="scheduler.history.unreadable",
            component="scheduler",
            description="A miner's dHash history could not be read; canned-clip check uses an empty history",
            when="Private store read or JSON decode fails",
            key_inputs=("hotkey",),
            dashboards=("window-live",),
        ),
        EventSpec(
            name="scheduler.history.unwritable",
            component="scheduler",
            description="A miner's dHash history could not be written after the window",
            when="Private store write fails",
            key_inputs=("hotkey",),
            dashboards=("window-live",),
        ),
        EventSpec(
            name="scheduler.verdict.unwritable",
            component="scheduler",
            description="The full judge verdict of a session could not be kept in the private store",
            when="Private store write fails",
            key_inputs=("hotkey", "tape_id"),
            dashboards=("window-live",),
        ),
        EventSpec(
            name="nodes.eval.step",
            component="nodes",
            description="Remote evaluation step on a Lium node (rent, setup, serve, replay, fetch, stop)",
            when="LiumRemoteEvaluator finishes a step",
            key_inputs=("step", "pod_id", "seconds"),
            dashboards=("window-live", "nodes"),
        ),
        EventSpec(
            name="obs.event.unregistered",
            component="obs",
            description="Code emitted an event name missing from the catalog (logged instead of raising)",
            when="ObsLogger.log receives an unknown event",
            key_inputs=("original_event",),
            dashboards=("obs",),
        ),
        EventSpec(
            name="chain.artifact.committed",
            component="chain",
            description="Valid miner artifact commitment accepted from chain",
            when="Watcher sees a valid first-time ChainCommitV2 for a registered hotkey",
            key_inputs=("hf_repo", "hf_revision", "gpu_model", "gpu_count", "n_streams"),
            dashboards=("chain-consensus", "window-live"),
        ),
        EventSpec(
            name="chain.artifact.rejected",
            component="chain",
            description="On-chain commitment rejected by validation rules",
            when="Schema invalid, duplicate hotkey commit, or duplicate artifact_hash",
            key_inputs=("error_code", "raw_size_bytes"),
            dashboards=("chain-consensus",),
        ),
        EventSpec(
            name="chain.indexer.block_indexed",
            component="obs",
            description="Chain block snapshot persisted by indexer",
            when="Each new block processed by the chain indexer",
            key_inputs=("neurons_count", "commitments_count", "lag_blocks"),
            dashboards=("chain-consensus",),
            alerts=("indexer-lag-gt-2-blocks",),
        ),
        # Artifact / Storage (WP2)
        EventSpec(
            name="artifact.preflight.passed",
            component="artifact",
            description="Remote artifact passed pre-flight HF/manifest checks before GPU rental",
            when="Manifest hash, shard sizes, and DEK unwrap all succeed",
            key_inputs=("total_bytes", "shard_count", "hf_repo", "hf_revision"),
            dashboards=("window-live",),
        ),
        EventSpec(
            name="artifact.preflight.failed",
            component="artifact",
            description="Remote artifact rejected during pre-flight check at zero GPU cost",
            when="Unreachable repo, manifest hash mismatch, size > 150 GB, or invalid DEK",
            key_inputs=("error_code", "total_bytes"),
            dashboards=("window-live",),
        ),
        EventSpec(
            name="artifact.unsealed",
            component="artifact",
            description="Artifact decrypted with single-artifact DEK and payload_sig verified",
            when="Node finishes downloading and unsealing an artifact",
            key_inputs=("total_bytes", "duration_s"),
            dashboards=("lium-nodes",),
        ),
        # Pricing Oracle (WP15)
        EventSpec(
            name="pricing.snapshot.saved",
            component="pricing",
            description="Hourly Lium stats and nodes feeds archived to ObjectStore",
            when="Archiver fetches both feeds and verifies SHA-256 persistence",
            key_inputs=("stats_sha256", "nodes_sha256", "models_count", "nodes_count"),
            dashboards=("lium-nodes", "costs"),
            alerts=("pricing-oracle-stale-6h",),
        ),
        EventSpec(
            name="pricing.snapshot.failed",
            component="pricing",
            description="Failed to archive Lium public feeds",
            when="HTTP timeout, non-200 response, or storage failure",
            key_inputs=("feed", "status_code", "error"),
            dashboards=("lium-nodes",),
            alerts=("pricing-oracle-stale-6h",),
        ),
        EventSpec(
            name="pricing.quote.computed",
            component="pricing",
            description="Cost multiplier E calculated for a GPU setup",
            when="Quote requested via CLI or window price table freeze",
            key_inputs=("gpu_model", "gpu_count", "n_streams", "cost_per_stream_hr", "e_factor"),
            dashboards=("costs",),
        ),
        EventSpec(
            name="pricing.oracle.ask_divergence",
            component="pricing",
            description="Lium 30d median transaction price diverged >20% below 14d ask median",
            when="P_lium < 0.8 * P_ask during price table freeze",
            key_inputs=("gpu_model", "p_lium", "p_ask", "snapshots_used"),
            dashboards=("lium-nodes", "costs"),
            alerts=("pricing-ask-divergence",),
        ),
        EventSpec(
            name="pricing.table.frozen",
            component="pricing",
            description="Window PriceTable frozen at cutoff block",
            when="Window transitions to PRICES_FROZEN",
            key_inputs=("ref_price_usd_hr", "eligible_models", "total_models", "snapshots_used"),
            dashboards=("window-live", "costs"),
        ),
        # Chain weights & setup (WP1)
        EventSpec(
            name="chain.weights.planned",
            component="chain",
            description="On-chain weights vector computed and dry-run planned",
            when="Before executing CommitWeights or SetWeights for a tempo",
            key_inputs=("version_key", "uids_count", "king_uid", "mode"),
            dashboards=("chain-consensus",),
        ),
        EventSpec(
            name="chain.weights.submitted",
            component="chain",
            description="On-chain weights extrinsic submitted",
            when="CommitWeights/RevealWeights/SetWeights execution completes",
            key_inputs=("version_key", "mode", "success"),
            dashboards=("chain-consensus",),
            alerts=("weights-missed-2-tempos",),
        ),
        EventSpec(
            name="chain.weights.rejected",
            component="chain",
            description="Weights submission refused by local guard or rejected by chain",
            when="version_key < WeightsVersionKey, owner UID detected, or extrinsic error",
            key_inputs=("error_code", "version_key"),
            dashboards=("chain-consensus",),
            alerts=("weights-missed-2-tempos",),
        ),
        # Metrics & Gates (WP6)
        EventSpec(
            name="metrics.session.evaluated",
            component="metrics",
            description="Session recording evaluated through WP6 gates and open metrics",
            when="After harness recording finishes and metrics run",
            key_inputs=("gates_passed", "failed_gates", "effective_fps", "lip_sync_lag_ms"),
            dashboards=("metrics-gates",),
        ),
        # Judges (WP7)
        EventSpec(
            name="judges.call.completed",
            component="judges",
            description="VLM judge call completed for a clip window",
            when="Tier 1 or Tier 2 judge returns a parsed or unparsed response",
            key_inputs=("tier", "model_actual", "accept", "critical_fails", "latency_s", "cost_usd"),
            dashboards=("judges", "costs"),
        ),
        EventSpec(
            name="judges.cascade.escalated",
            component="judges",
            description="Clip window escalated from Tier 1 to Tier 2 judge",
            when="Critical fail, unparsed Tier 1, king/challenger disagreement, or 10% audit",
            key_inputs=("escalation_reason", "tier1_accept", "tier2_accept"),
            dashboards=("judges",),
        ),
        EventSpec(
            name="judges.winks.failed",
            component="judges",
            description="A requested wink could not be measured on the recording; the judges' score stands",
            when="The eye landmarks of a recording cannot be read",
            key_inputs=(),
            dashboards=("judges",),
        ),
        # Harness (WP3)
        EventSpec(
            name="harness.session.started",
            component="harness",
            description="Replay session started against artifact Unix WebSocket",
            when="Artifact returns ready after session_start handshake",
            key_inputs=("width", "height", "target_fps", "pixfmt", "duration_s"),
            dashboards=("window-live", "metrics-gates"),
        ),
        EventSpec(
            name="harness.session.completed",
            component="harness",
            description="Replay session finished and recorded Merkle root computed",
            when="Tape playback ends and session_result is finalized",
            key_inputs=("frames_received", "effective_fps", "max_gap_ms", "merkle_root"),
            dashboards=("window-live", "metrics-gates"),
        ),
        EventSpec(
            name="harness.session.failed",
            component="harness",
            description="Replay session aborted due to artifact error, timeout, or protocol violation",
            when="Artifact disconnects, times out, or breaks §5.3 schema",
            key_inputs=("error_code", "frames_received"),
            dashboards=("window-live", "metrics-gates"),
            alerts=("harness-crash",),
        ),
        # Scoring & Crown (WP8)
        EventSpec(
            name="scoring.duel.decision",
            component="scoring",
            description="Deterministic duel or early-stop decision emitted by WP8",
            when="After screening, early-stop checkpoint, or full duel bootstrap",
            key_inputs=("lcb95", "ucb95", "tapes", "outcome"),
            dashboards=("artifact-explain",),
        ),
        EventSpec(
            name="scoring.crown.decided",
            component="scoring",
            description="Window crown and 80/15/5 payout ladder decided",
            when="At window close after confirmation checks",
            key_inputs=("new_king", "previous_king", "changed", "confirmed_winners"),
            dashboards=("window-live", "artifact-explain"),
        ),
        # Scheduler & Publish (WP9, WP10)
        EventSpec(
            name="scheduler.window.transition",
            component="scheduler",
            description="Evaluation window state machine transitioned",
            when="Window moves between OPEN, CUT_OFF, PRICES_FROZEN, ..., CLOSED",
            key_inputs=("from_state", "to_state", "queue_size"),
            dashboards=("window-live",),
            alerts=("window-stalled",),
        ),
        EventSpec(
            name="publish.bundle.written",
            component="publish",
            description="Signed WindowBundle and ReportCards published at window close",
            when="Window closes and all public artifacts are committed to ObjectStore",
            key_inputs=("bundle_sha256", "report_cards_count", "king_hotkey"),
            dashboards=("window-live",),
        ),
        # Nodes / Lium Orchestrator (WP5)
        EventSpec(
            name="nodes.pod.rented",
            component="nodes",
            description="Lium GPU pod rented (or dry-run quoted) for evaluation",
            when="LiumClient.rent_by_spec succeeds",
            key_inputs=("pod_id", "gpu_type", "gpu_count", "price_per_gpu_hour", "dry_run"),
            dashboards=("lium-nodes", "costs"),
        ),
        EventSpec(
            name="nodes.pod.terminated",
            component="nodes",
            description="Lium GPU pod terminated after evaluation or failure cleanup",
            when="LiumClient.terminate_pod completes",
            key_inputs=("pod_id", "already_gone"),
            dashboards=("lium-nodes", "costs"),
        ),
        EventSpec(
            name="nodes.gpu.verified",
            component="nodes",
            description="Rented node GPU hardware matched declared GpuSetup via nvidia-smi",
            when="verify_gpu_against_setup succeeds on evaluation node",
            key_inputs=("gpu_model", "gpu_count", "interconnect", "driver_version"),
            dashboards=("lium-nodes",),
        ),
        EventSpec(
            name="nodes.gpu.mismatch",
            component="nodes",
            description="Rented node hardware failed declared GpuSetup verification",
            when="GPU model, count, VRAM, or interconnect does not match commit",
            key_inputs=("expected_model", "expected_count", "actual_models", "actual_count"),
            dashboards=("lium-nodes",),
            alerts=("node-gpu-mismatch",),
        ),
    ]
}


class VersionInfo(BaseModel):
    model_config = ConfigDict(frozen=True)

    harness: str = HARNESS_VERSION
    metrics: str = METRICS_VERSION
    judges: str = JUDGES_VERSION
    spec: str = SPEC_VERSION


class ObsEvent(BaseModel):
    """Canonical WP16 structured event emitted by every LiveCam component."""

    model_config = ConfigDict(extra="forbid")

    ts: str = Field(default_factory=utc_now_iso)
    level: LogLevel = "info"
    component: ComponentName
    event: str
    window_id: int | None = None
    block: int | None = None
    hotkey: str | None = None
    coldkey: str | None = None
    artifact_hash: str | None = None
    session_id: str | None = None
    tape_id: str | None = None
    stream: int | None = None
    node_id: str | None = None
    judge_call_id: str | None = None
    tx_hash: str | None = None
    trace_id: str | None = None
    span_id: str | None = None
    reason: str = ""
    inputs: dict[str, Any] = Field(default_factory=dict)
    version: VersionInfo = Field(default_factory=VersionInfo)

    @model_validator(mode="after")
    def _validate_catalog(self) -> ObsEvent:
        spec = EVENT_CATALOG.get(self.event)
        if spec is None:
            raise ValueError(
                f"Unregistered event '{self.event}'. Register it in livecam/obs/schema.py."
            )
        if spec.component != self.component:
            raise ValueError(
                f"Event '{self.event}' belongs to component '{spec.component}', "
                f"got '{self.component}'."
            )
        return self
