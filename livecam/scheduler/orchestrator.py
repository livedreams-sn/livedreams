"""End-to-end Window Orchestrator: closes WP9/WP5/WP10 and TZ §9 #5 (6-hour setup deferral).

Executes the full crash-recoverable window lifecycle:
  OPEN -> CUT_OFF -> PRICES_FROZEN -> TAPES_READY -> KING_RUN ->
  SCREENING -> DUELS -> CONFIRM -> CLOSING -> CLOSED

Integrates:
- Frozen PriceTable & 1.3x setup rental cap with 6-hour deferred retry (#5).
- WP4 private WindowTapeFactory (deterministic/Venice + synthetic/ElevenLabs).
- S5 hardened remote node runner (#8) / local evaluator (`livecam.scheduler.local_eval`: the node replay and
  the validator's recording analysis against an artifact server on this machine).
- S7 private rotated metric calibration (#15) + video dHash anti-canned checks.
- WP7 VLM judge cascade (MockJudgeBackend or live VeniceJudgeBackend).
- WP8 paired block-bootstrap duels, crown selection, and 80/15/5 ladder weights.
- WP10 signed WindowBundle publication to ObjectStore (local or R2) + immediate CPU audit verify.
"""

from __future__ import annotations

import secrets
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol

from livecam.common.hashing import canonical_json, sha256_bytes
from livecam.common.schemas import (
    GpuSetup,
    ModelPriceEntry,
    PriceTable,
    SessionResult,
    WindowBundle,
)
from livecam.metrics.cv_extractors import (
    PrivateMetricCalibration,
    blend_open_and_private_metric,
    load_private_metric_calibration,
)
from livecam.nodes.lium import LiumApiError, LiumClient, LiumPod, RentSpec
from livecam.obs.logger import ObsLogger
from livecam.publish.bundle import BundleVerificationResult, derive_window_seed
from livecam.publish.launch_bundle import (
    build_launch_bundle,
    publish_launch_window,
    sign_bundle,
    validate_namespace,
    verify_launch_bundle,
    window_prefix,
)
from livecam.publish.report_cards import Leaderboard, MinerReportCard, attach_notes
from livecam.scheduler.evaluation import JudgeClient, LegacyEvaluatorAdapter, SessionEvaluator
from livecam.scheduler.launch_window import LaunchRunInputs, LaunchWindowRunner
from livecam.scheduler.local_eval import LocalReferenceEvaluator as LocalReferenceEvaluator  # re-export
from livecam.scheduler.window import ColdkeyCooldownTracker, WindowStateMachine
from livecam.scoring.axes import session_quality
from livecam.scoring.crown import LadderState
from livecam.scoring.launch import LadderRecord, LaunchAuditInputs, PayoutRecord, WindowDecision
from livecam.scoring.policy import LAUNCH_POLICY, PolicyConfig
from livecam.storage.store import ObjectStore
from livecam.tapes.demo_builder import LoadedTape, load_tape_bundle
from livecam.tapes.factory import WindowTapeFactory, WindowTapeManifest

SETUP_PRICE_CAP_MULTIPLIER = 1.30
DEFAULT_SETUP_DEFERRAL_S = 6 * 3600.0  # 6-hour retry/deferral window for paper setups (#5)


@dataclass
class SetupDeferralRecord:
    hotkey: str
    gpu_model: str
    gpu_count: int
    max_price_usd_hr: float
    first_failed_ts: float
    last_attempt_ts: float
    attempts: int = 1
    deferred_until_ts: float = 0.0
    exhausted: bool = False
    last_error: str = ""


@dataclass
class SetupDeferralTracker:
    """Enforces 1.3x frozen-price rental cap and 6-hour deferred retry window (TZ §9 #5).

    If a miner's declared GPU setup is unavailable on Lium within `1.3 * frozen_price`,
    the orchestrator defers evaluation instead of overpaying or crashing. If the setup
    remains unavailable past the 6-hour deferral window, the entrant is marked exhausted
    (rejected/carried over) with a structured reason.
    """

    max_deferral_s: float = DEFAULT_SETUP_DEFERRAL_S
    retry_interval_s: float = 1800.0  # retry every 30 min during the 6h window
    records: dict[str, SetupDeferralRecord] = field(default_factory=dict)

    def max_allowed_price(self, frozen_price_usd_hr: float) -> float:
        return round(frozen_price_usd_hr * SETUP_PRICE_CAP_MULTIPLIER, 4)

    def record_unavailable(
        self,
        *,
        hotkey: str,
        gpu_model: str,
        gpu_count: int,
        frozen_price_usd_hr: float,
        error: str,
        now_ts: float | None = None,
    ) -> SetupDeferralRecord:
        now = time.time() if now_ts is None else now_ts
        cap = self.max_allowed_price(frozen_price_usd_hr)
        existing = self.records.get(hotkey)
        if existing is None:
            rec = SetupDeferralRecord(
                hotkey=hotkey,
                gpu_model=gpu_model,
                gpu_count=gpu_count,
                max_price_usd_hr=cap,
                first_failed_ts=now,
                last_attempt_ts=now,
                attempts=1,
                deferred_until_ts=now + self.retry_interval_s,
                exhausted=False,
                last_error=error,
            )
            self.records[hotkey] = rec
            return rec

        existing.attempts += 1
        existing.last_attempt_ts = now
        existing.last_error = error
        elapsed = now - existing.first_failed_ts
        if elapsed >= self.max_deferral_s:
            existing.exhausted = True
            existing.deferred_until_ts = now
        else:
            existing.deferred_until_ts = min(
                existing.first_failed_ts + self.max_deferral_s,
                now + self.retry_interval_s,
            )
        return existing

    def is_ready_to_retry(self, hotkey: str, *, now_ts: float | None = None) -> bool:
        rec = self.records.get(hotkey)
        if rec is None:
            return True
        if rec.exhausted:
            return False
        now = time.time() if now_ts is None else now_ts
        return now >= rec.deferred_until_ts

    def is_exhausted(self, hotkey: str) -> bool:
        rec = self.records.get(hotkey)
        return rec.exhausted if rec is not None else False


def rent_setup_with_cap(
    client: LiumClient,
    *,
    hotkey: str,
    setup: GpuSetup,
    frozen_price_usd_hr: float,
    user_public_key: str,
    tracker: SetupDeferralTracker,
    dry_run: bool = True,
    now_ts: float | None = None,
    logger: ObsLogger | None = None,
) -> tuple[LiumPod | None, SetupDeferralRecord | None]:
    """Attempt Lium rental strictly capped at <= 1.3 * frozen_price, tracking 6h deferral (#5)."""
    max_price = tracker.max_allowed_price(frozen_price_usd_hr)
    spec = RentSpec(
        gpu_type=setup.gpu_model,
        gpu_count=setup.gpu_count,
        max_price_per_gpu_hour=max_price,
        pod_name=f"livecam-{hotkey[:8]}",
        user_public_key=user_public_key,
        termination_hours=1,
    )
    try:
        pod = client.rent_by_spec(spec, dry_run=dry_run)
        return pod, None
    except (LiumApiError, RuntimeError) as exc:
        rec = tracker.record_unavailable(
            hotkey=hotkey,
            gpu_model=setup.gpu_model,
            gpu_count=setup.gpu_count,
            frozen_price_usd_hr=frozen_price_usd_hr,
            error=str(exc),
            now_ts=now_ts,
        )
        if logger is not None:
            logger.log(
                "nodes",
                "nodes.pod.rented",
                hotkey=hotkey,
                reason=(
                    "setup_unavailable_within_1.3x_price (6h deferral exhausted)"
                    if rec.exhausted
                    else f"setup unavailable <= ${max_price:.2f}/h; deferred (attempt {rec.attempts})"
                ),
                inputs={
                    "gpu_model": setup.gpu_model,
                    "gpu_count": setup.gpu_count,
                    "max_price_usd_hr": max_price,
                    "attempts": rec.attempts,
                    "exhausted": rec.exhausted,
                },
            )
        return None, rec


@dataclass(frozen=True)
class CandidateSubmission:
    """A candidate miner artifact participating in a window."""

    hotkey: str
    coldkey: str
    artifact_hash: str
    commit_block: int
    setup: GpuSetup = field(default_factory=lambda: GpuSetup(gpu_model="RTX 5090", gpu_count=1))
    n_streams: int = 1
    is_king: bool = False
    is_carryover: bool = False
    priority_runner_up: bool = False


@dataclass(frozen=True)
class ArtifactEvalResult:
    """Aggregated evaluation output for one artifact on a tape set."""

    hotkey: str
    artifact_hash: str
    gates_passed: bool
    axes: dict[str, float]
    tape_segments: list[list[float]]
    session_results: tuple[SessionResult, ...]
    canned_hashes: tuple[int, ...] = ()
    reason: str = ""


class ArtifactEvaluator(Protocol):
    """Evaluates an artifact on a sequence of loaded tapes."""

    def evaluate(
        self,
        *,
        candidate: CandidateSubmission,
        tapes: Sequence[LoadedTape],
        window_id: int,
        phase: Literal["king", "screen", "duel", "confirm"],
        calibration: PrivateMetricCalibration,
        historical_dhashes: Sequence[int],
    ) -> ArtifactEvalResult: ...


class SyntheticEvaluator:
    """Deterministic in-memory evaluator for unit tests and offline dry-runs."""

    def __init__(
        self,
        *,
        scores_by_hotkey: dict[str, dict[str, float]] | None = None,
        failing_hotkeys: set[str] | None = None,
        segments_per_tape: int = 4,
    ) -> None:
        self._scores = scores_by_hotkey or {}
        self._failing = failing_hotkeys or set()
        self._segments_per_tape = segments_per_tape

    def evaluate(
        self,
        *,
        candidate: CandidateSubmission,
        tapes: Sequence[LoadedTape],
        window_id: int,
        phase: Literal["king", "screen", "duel", "confirm"],
        calibration: PrivateMetricCalibration,
        historical_dhashes: Sequence[int],
    ) -> ArtifactEvalResult:
        del historical_dhashes
        passed = candidate.hotkey not in self._failing
        base_axes = self._scores.get(
            candidate.hotkey,
            {"A": 0.72, "B": 0.75, "C": 0.78, "D": 0.74, "E": 0.80, "F": 0.76},
        )
        bias_map = dict(calibration.axis_private_bias)
        blended_axes: dict[str, float] = {}
        for ax, open_val in base_axes.items():
            priv_val = max(0.0, min(1.0, open_val + bias_map.get(ax, 0.0)))
            blended_axes[ax] = blend_open_and_private_metric(
                open_val, priv_val, open_weight=calibration.open_weight
            )

        q = session_quality(blended_axes) if passed else 0.0
        tape_segments: list[list[float]] = []
        sessions: list[SessionResult] = []
        for idx, tape in enumerate(tapes):
            segs = [
                round(max(0.0, min(1.0, q + ((i - 1.5) * 0.005))), 4) for i in range(self._segments_per_tape)
            ]
            tape_segments.append(segs)
            sessions.append(
                SessionResult(
                    session_id=f"w{window_id}-{phase}-{candidate.hotkey[:8]}-{idx}",
                    window_id=window_id,
                    tape_id=tape.meta.tape_id,
                    artifact_hash=candidate.artifact_hash,
                    frames_received=int(round((tape.meta.duration_ms / 1000.0) * 24)),
                    duration_s=tape.meta.duration_ms / 1000.0,
                    effective_fps=24.0 if passed else 12.0,
                    max_gap_ms=42.0 if passed else 450.0,
                    first_frame_ms=80.0,
                    gates=[],
                    axes=blended_axes,
                    segment_scores=segs,
                    chunk_merkle_root=sha256_bytes(f"{candidate.artifact_hash}:{tape.meta.tape_id}".encode()),
                    node_info={"evaluator": "synthetic", "phase": phase},
                )
            )

        return ArtifactEvalResult(
            hotkey=candidate.hotkey,
            artifact_hash=candidate.artifact_hash,
            gates_passed=passed,
            axes=blended_axes,
            tape_segments=tape_segments,
            session_results=tuple(sessions),
            reason="passed" if passed else "failed_hard_gate",
        )


@dataclass(frozen=True)
class OrchestratedWindowResult:
    window_id: int
    bundle: WindowBundle
    audit_inputs: LaunchAuditInputs
    bundle_sha256: str
    verification: BundleVerificationResult
    tape_manifest: WindowTapeManifest
    deferred_hotkeys: tuple[str, ...] = ()
    decision: WindowDecision | None = None
    report_cards: tuple[MinerReportCard, ...] = ()
    leaderboard: Leaderboard | None = None
    published: bool = False
    duel_queue: dict[str, list[str]] = field(default_factory=dict)
    timings_s: dict[str, float] = field(default_factory=dict)
    publish_prefix: str = ""


def build_default_price_table(
    *,
    window_id: int,
    cutoff_block: int,
    ref_price_usd_hr: float = 0.50,
    frozen_at: str | None = None,
) -> PriceTable:
    """Build a standard frozen PriceTable for dev/pilot windows when no 30d archive exists yet.

    `frozen_at` defaults to a deterministic label so the same window inputs give a byte-identical bundle.
    """
    models = {
        "RTX 5090": ModelPriceEntry(
            gpu_model="RTX 5090",
            price_usd_hr=ref_price_usd_hr,
            p_lium=ref_price_usd_hr,
            p_ask=ref_price_usd_hr,
            gpus_listed=64,
            eligible=True,
            reason="pilot reference price",
        ),
        "RTX 4090": ModelPriceEntry(
            gpu_model="RTX 4090",
            price_usd_hr=0.40,
            p_lium=0.40,
            p_ask=0.40,
            gpus_listed=128,
            eligible=True,
            reason="pilot reference price",
        ),
        "H100 80GB HBM3": ModelPriceEntry(
            gpu_model="H100 80GB HBM3",
            price_usd_hr=1.85,
            p_lium=1.85,
            p_ask=1.85,
            gpus_listed=64,
            eligible=True,
            reason="pilot reference price",
        ),
    }
    return PriceTable(
        window_id=window_id,
        cutoff_block=cutoff_block,
        frozen_at=frozen_at or f"cutoff-block-{cutoff_block}",
        ref_model="RTX 5090",
        ref_price_usd_hr=ref_price_usd_hr,
        models=models,
    )


class WindowOrchestrator:
    """Drives a full crash-isolated evaluation window from CUT_OFF to a verified, published WindowBundle.

    Scoring follows the launch policy (`livecam.scoring.policy.LAUNCH_POLICY` unless another `PolicyConfig` is
    given). `evaluator` is either a `SessionEvaluator` (measurements: harness result + recording analysis +
    clip, judged here with retries) or the developer's `ArtifactEvaluator` (wrapped, axes taken as reported).
    """

    def __init__(
        self,
        *,
        public_store: ObjectStore,
        private_store: ObjectStore,
        evaluator: ArtifactEvaluator | SessionEvaluator,
        tape_factory: WindowTapeFactory | None = None,
        cooldown: ColdkeyCooldownTracker | None = None,
        setup_deferral: SetupDeferralTracker | None = None,
        logger: ObsLogger | None = None,
        judge: JudgeClient | None = None,
        policy: PolicyConfig | None = None,
    ) -> None:
        self._public_store = public_store
        self._private_store = private_store
        self._evaluator = evaluator
        self._tape_factory = tape_factory or WindowTapeFactory(logger=logger)
        self._cooldown = cooldown or ColdkeyCooldownTracker()
        self._setup_deferral = setup_deferral or SetupDeferralTracker()
        self._logger = logger
        self._judge = judge
        self._policy = policy or LAUNCH_POLICY

    @property
    def policy(self) -> PolicyConfig:
        return self._policy

    def run_window(
        self,
        *,
        window_id: int,
        cutoff_block: int,
        cutoff_block_hash: str,
        king: CandidateSubmission | None,
        challengers: Sequence[CandidateSubmission],
        registered_at_close: Sequence[str],
        work_dir: Path,
        price_table: PriceTable | None = None,
        revealed_secret: str | None = None,
        owner_hotkeys: Sequence[str] = (),
        validator_hotkey: str = "5ValidatorPilot",
        daily_budget_usd: float = 20.0,
        tape_duration_s: float = 2.0,
        n_resamples: int = 500,
        signer: Callable[[bytes], str] | None = None,
        verifier: Callable[[bytes, str], bool] | None = None,
        lium_client: LiumClient | None = None,
        lium_ssh_pubkey: str = "",
        ladder: LadderState | None = None,
        seat_holders: Sequence[CandidateSubmission] = (),
        banned_hotkeys: Sequence[str] = (),
        record_before: float | None = None,
        previous_payout: PayoutRecord | None = None,
        tape_counts: dict[str, int] | None = None,
        candidate_deadline_s: float | None = None,
        publish: bool = True,
        namespace: str | None = None,
    ) -> OrchestratedWindowResult:
        """Execute a complete window end-to-end; publish only a bundle whose own audit replay agrees.

        `namespace` (non-production runs only: staging, reruns, experiments) publishes under
        `<namespace>/windows/<id>/` and keeps the miners' dHash history under `<namespace>/miner_history/`, so
        reruns of a window id never overwrite each other or production. None = production paths.
        """
        namespace = validate_namespace(namespace)
        work_dir.mkdir(parents=True, exist_ok=True)
        state_path = work_dir / f"window_{window_id}_state.json"
        sm = WindowStateMachine(window_id=window_id, cutoff_block=cutoff_block)
        sm.save(state_path)

        secret = revealed_secret or secrets.token_hex(16)
        window_seed = derive_window_seed(cutoff_block_hash, secret)

        sm.transition("CUT_OFF", reason="cut-off block reached", logger=self._logger)
        pt = price_table or build_default_price_table(window_id=window_id, cutoff_block=cutoff_block)
        sm.transition("PRICES_FROZEN", reason="PriceTable frozen", logger=self._logger)
        sm.save(state_path)

        calibration = load_private_metric_calibration(self._private_store, window_id)
        tapes_dir = work_dir / f"window_{window_id}_tapes"
        counts = tape_counts or {"screen": 1, "duel": 2, "confirm": 1}
        tape_manifest = self._tape_factory.generate_window_tapes(
            tapes_dir,
            window_id=window_id,
            window_seed=window_seed,
            counts=counts,  # type: ignore[arg-type]
            duration_s=tape_duration_s,
            store=self._private_store,
        )
        loaded_by_kind: dict[str, list[LoadedTape]] = {"screen": [], "duel": [], "confirm": []}
        for child in sorted(tapes_dir.iterdir()):
            if child.is_dir() and (child / "tape.json").is_file():
                lt = load_tape_bundle(child)
                loaded_by_kind.setdefault(lt.meta.kind, []).append(lt)
        real_duration = max(
            (t.meta.duration_ms / 1000.0 for ts in loaded_by_kind.values() for t in ts),
            default=tape_duration_s,
        )
        sm.transition(
            "TAPES_READY", reason=f"{len(tape_manifest.tape_ids)} private tapes ready", logger=self._logger
        )
        sm.save(state_path)

        evaluator: SessionEvaluator
        if isinstance(self._evaluator, SessionEvaluator):
            evaluator = self._evaluator
        else:
            evaluator = LegacyEvaluatorAdapter(self._evaluator, calibration=calibration)
        bind = getattr(evaluator, "bind_window", None)
        if callable(bind):
            bind(tapes=loaded_by_kind, window_id=window_id, window_seed=window_seed, work_dir=work_dir)

        deferred: list[str] = []
        evaluated_challengers: list[CandidateSubmission] = []
        for cand in challengers:
            if lium_client is not None:
                entry = pt.models.get(cand.setup.gpu_model)
                if entry is not None:
                    pod, deferral = rent_setup_with_cap(
                        lium_client,
                        hotkey=cand.hotkey,
                        setup=cand.setup,
                        frozen_price_usd_hr=entry.price_usd_hr,
                        user_public_key=lium_ssh_pubkey,
                        tracker=self._setup_deferral,
                        dry_run=True,
                        logger=self._logger,
                    )
                    if pod is None and deferral is not None:
                        deferred.append(cand.hotkey)
                        continue
            evaluated_challengers.append(cand)

        lad = ladder or LadderState(
            king=king.hotkey if king is not None else None, king_crowned_window=max(0, window_id - 1)
        )
        ladder_rec = LadderRecord(
            king=lad.king,
            prev_king=lad.prev_king,
            prev_prev_king=lad.prev_prev_king,
            king_crowned_window=lad.king_crowned_window,
            unverified=dict(lad.unverified),
            paid_windows=lad.paid_windows,
        )
        state_names = {
            "KING_RUN": "KING_RUN",
            "SCREENING": "SCREENING",
            "DUELS": "DUELS",
            "CONFIRM": "CONFIRM",
            "CLOSING": "CLOSING",
        }

        def _on_phase(phase: str) -> None:
            target = state_names.get(phase)
            if target is not None:
                sm.transition(target, reason=phase.lower(), logger=self._logger)  # type: ignore[arg-type]
                sm.save(state_path)

        runner = LaunchWindowRunner(
            evaluator=evaluator,
            judge=self._judge,
            private_store=self._private_store,
            cooldown=self._cooldown,
            logger=self._logger,
            on_phase=_on_phase,
            namespace=namespace,
        )
        out = runner.run(
            LaunchRunInputs(
                window_id=window_id,
                window_seed=window_seed,
                cutoff_block_hash=cutoff_block_hash,
                policy=self._policy,
                price_table=pt,
                tapes=loaded_by_kind,
                king=king,
                challengers=evaluated_challengers,
                seat_holders=seat_holders,
                ladder_before=ladder_rec,
                registered_at_close=registered_at_close,
                owner_hotkeys=owner_hotkeys,
                banned_hotkeys=banned_hotkeys,
                record_before=record_before,
                previous_payout=previous_payout,
                n_resamples=n_resamples,
                daily_budget_usd=daily_budget_usd,
                tape_duration_s=real_duration,
                candidate_deadline_s=candidate_deadline_s,
            )
        )
        for hk, rec in ((r.hotkey, r) for r in out.audit.candidates):
            sm.queue_status[hk] = "done"
            if rec.sessions:
                sm.completed_screens[hk] = 0.0
        bundle, cards, board = build_launch_bundle(
            window_id=window_id,
            cutoff_block=cutoff_block,
            revealed_secret=secret,
            price_table=pt,
            audit=out.audit,
            decision=out.decision,
            raw_session_results=out.session_results,
            validator_hotkey=validator_hotkey,
        )
        cards = attach_notes(cards, out.session_notes)
        signed = sign_bundle(bundle, signer)
        verification = verify_launch_bundle(signed, out.audit, verifier=verifier)
        bundle_sha = sha256_bytes(canonical_json(signed.model_dump(mode="json")))
        published = False
        if publish and verification.ok:
            bundle_sha = publish_launch_window(
                self._public_store, signed, out.audit, cards, board, logger=self._logger, namespace=namespace
            )
            published = True
        elif not verification.ok and self._logger is not None:
            self._logger.log(
                "publish",
                "publish.bundle.written",
                level="error",
                window_id=window_id,
                reason="refusing to publish: own audit replay disagrees",
                inputs={"errors": list(verification.errors)},
            )
        if sm.state != "CLOSING":
            while sm.state != "CLOSING":
                nxt = {
                    "TAPES_READY": "KING_RUN",
                    "KING_RUN": "SCREENING",
                    "SCREENING": "DUELS",
                    "DUELS": "CONFIRM",
                    "CONFIRM": "CLOSING",
                }[sm.state]
                sm.transition(nxt, reason="phase skipped", logger=self._logger)  # type: ignore[arg-type]
        sm.transition("CLOSED", reason=f"window closed (audit_ok={verification.ok})", logger=self._logger)
        sm.save(state_path)
        return OrchestratedWindowResult(
            window_id=window_id,
            bundle=signed,
            audit_inputs=out.audit,
            bundle_sha256=bundle_sha,
            verification=verification,
            tape_manifest=tape_manifest,
            deferred_hotkeys=tuple(deferred),
            decision=out.decision,
            report_cards=tuple(cards),
            leaderboard=board,
            published=published,
            duel_queue=out.duel_queue,
            timings_s=out.timings_s,
            publish_prefix=window_prefix(window_id, namespace),
        )
