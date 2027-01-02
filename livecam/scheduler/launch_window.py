"""Launch-policy window run: KING_RUN → SCREENING → DUELS → CONFIRM → CLOSING, candidates isolated.

Every evaluator call is isolated (try/except + deadline + up to 3 free infra retries), so one
crashing, hanging or protocol-breaking miner never stops the window (P0-3). All in-flight decisions
(king re-gate, screening, duels, confirmation) use `livecam.scoring.launch.DecisionContext`; the close
calls `decide_window` on the full evidence, which is exactly what verify-bundle recomputes from the
published audit inputs.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, is_dataclass
from typing import TYPE_CHECKING, Any

from livecam.common.hashing import sha256_bytes
from livecam.common.schemas import GateOutcome, PriceTable, SessionResult
from livecam.obs.logger import ObsLogger
from livecam.publish.report_cards import SessionNotes, session_notes
from livecam.scheduler.evaluation import (
    EvalPhase,
    JudgeClient,
    SessionEvaluator,
    SessionMeasurement,
    judge_with_retry,
    run_with_deadline,
)
from livecam.scheduler.faults import MAX_INFRA_ATTEMPTS, FaultKind, InfraFault, classify_exception
from livecam.scheduler.window import ColdkeyCooldownTracker, WindowEntrant, schedule_duel_queue
from livecam.scoring.canned import (
    HistoryEntry,
    dump_history,
    history_canned_gate,
    parse_history,
)
from livecam.scoring.inputs import AnalysisRecord, JudgeRecord
from livecam.scoring.launch import (
    CandidateRecord,
    DecisionContext,
    DuelRecord,
    LadderRecord,
    LaunchAuditInputs,
    PayoutRecord,
    Role,
    StreamCheck,
    WindowDecision,
    decide_window,
)
from livecam.scoring.policy import PolicyConfig
from livecam.scoring.session_score import SessionEvidence
from livecam.storage.store import ObjectStore
from livecam.tapes.demo_builder import LoadedTape
from livecam.tapes.profiles import explicit_requests

if TYPE_CHECKING:  # avoid the import cycle with orchestrator.py at runtime
    from livecam.scheduler.orchestrator import CandidateSubmission

HISTORY_KEY = "miner_history/{hotkey}.json"
# full judge verdicts (every call, raw answers), next to the window's recordings in the private bucket
VERDICT_KEY = "windows-private/{window_id}/judge/{hotkey}/{phase}-{tape_id}.json"


PREFETCH_ATTEMPTS = 10  # nodes tried for one candidate while the others start in parallel


def history_key(hotkey: str, namespace: str | None = None) -> str:
    """Private-store key of a miner's dHash history (`<namespace>/` prefix for non-production runs)."""
    key = HISTORY_KEY.format(hotkey=hotkey)
    return f"{namespace}/{key}" if namespace else key


def measurement_session_id(hotkey: str, phase: str, tape: LoadedTape, m: SessionMeasurement) -> str:
    """The harness session id, or a stable id for a session that produced no result."""
    if m.result is not None:
        return m.result.session_id
    return "missing-" + sha256_bytes(f"{hotkey}:{phase}:{tape.meta.tape_id}".encode())[:16]


def measured_lag_s(analysis: Any, policy: PolicyConfig) -> float:
    """Measured A/V lag in seconds for shifting judge directive windows (clamped to [0, av_lag_max_ms])."""
    if analysis is None:
        return 0.0
    if policy.gates.lip_sync_mode == "closure":
        score = getattr(analysis, "lip_closure_score", None)
        lag_ms = getattr(analysis, "lip_closure_lag_ms", None)
    else:
        score = getattr(analysis, "lip_sync_score", None)
        lag_ms = getattr(analysis, "av_lag_ms", None)
    if score is None or lag_ms is None:
        return 0.0
    try:
        sc, lm = float(score), float(lag_ms)
    except (TypeError, ValueError):
        return 0.0
    if not (math.isfinite(sc) and math.isfinite(lm)) or sc <= 0.0 or lm <= 0.0:
        return 0.0
    return round(min(policy.gates.av_lag_max_ms, lm) / 1000.0, 3)


def _node_float(info: dict[str, Any], key: str) -> float | None:
    v = info.get(key)
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def session_evidence(
    *,
    hotkey: str,
    phase: EvalPhase,
    tape: LoadedTape,
    m: SessionMeasurement,
    judge: JudgeRecord | None,
    canned: GateOutcome | None,
) -> SessionEvidence:
    """The auditable evidence of one measured session: what `score_session` (gates, axes) and verify-bundle
    read. Shared by the window runner and local evaluation (arena-lite), so both score the same inputs."""
    res = m.result
    analysis_rec = AnalysisRecord.from_analysis(m.analysis) if m.analysis is not None else None
    if analysis_rec is not None and res is not None and res.node_info:
        updates: dict[str, Any] = {}
        for fld in ("raw_dup_ratio", "raw_unique_fps", "raw_longest_freeze_s"):
            if getattr(analysis_rec, fld) is None:
                val = _node_float(res.node_info, fld)
                if val is not None:
                    updates[fld] = min(1.0, max(0.0, val)) if fld == "raw_dup_ratio" else val
        if updates:
            analysis_rec = analysis_rec.model_copy(update=updates)
    return SessionEvidence(
        session_id=measurement_session_id(hotkey, phase, tape, m),
        hotkey=hotkey,
        phase=phase,
        tape_id=tape.meta.tape_id,
        stream=m.stream,
        duration_ms=tape.meta.duration_ms,
        directive_starts_ms={d.id: d.start_ms for d in tape.meta.directive_labels},
        completed=res is not None and not m.failure,
        error=m.error[:500],
        failure=m.failure,
        host=m.host,
        frames_received=res.frames_received if res is not None else 0,
        duration_s=res.duration_s if res is not None else 0.0,
        recording_sha256=res.recording_sha256 if res is not None else None,
        harness_gates=list(res.gates) if res is not None else [],
        analysis=analysis_rec,
        judge=judge,
        canned=canned,
        legacy_axes=m.legacy_axes,
        legacy_segment_mult=m.legacy_segment_mult,
    )


@dataclass
class LaunchRunInputs:
    window_id: int
    window_seed: str
    cutoff_block_hash: str
    policy: PolicyConfig
    price_table: PriceTable
    tapes: dict[str, list[LoadedTape]]
    king: CandidateSubmission | None
    challengers: Sequence[CandidateSubmission]
    seat_holders: Sequence[CandidateSubmission]
    ladder_before: LadderRecord
    registered_at_close: Sequence[str]
    owner_hotkeys: Sequence[str] = ()
    banned_hotkeys: Sequence[str] = ()
    record_before: float | None = None
    previous_payout: PayoutRecord | None = None
    n_resamples: int = 2000
    daily_budget_usd: float = 20.0
    tape_duration_s: float = 40.0
    candidate_deadline_s: float | None = None
    max_parallel_prefetch: int = 4


@dataclass
class LaunchRunOutput:
    audit: LaunchAuditInputs
    decision: WindowDecision
    session_results: list[SessionResult]
    duel_queue: dict[str, list[str]] = field(default_factory=dict)
    timings_s: dict[str, float] = field(default_factory=dict)
    session_notes: dict[str, SessionNotes] = field(default_factory=dict)  # session id → explanations


class LaunchWindowRunner:
    def __init__(
        self,
        *,
        evaluator: SessionEvaluator,
        judge: JudgeClient | None,
        private_store: ObjectStore,
        cooldown: ColdkeyCooldownTracker,
        logger: ObsLogger | None = None,
        on_phase: Callable[[str], None] | None = None,
        namespace: str | None = None,
    ) -> None:
        self._ev = evaluator
        self._judge = judge
        self._private = private_store
        self._cooldown = cooldown
        self._logger = logger
        self._on_phase = on_phase or (lambda _p: None)
        self._namespace = namespace
        self._history: dict[str, list[HistoryEntry]] = {}
        self._session_results: list[SessionResult] = []
        self._king_verdicts: dict[str, Any] = {}
        self._notes: dict[str, SessionNotes] = {}
        self._roles: dict[str, tuple[str, ...]] = {}

    # ------------------------------------------------------------------ helpers
    def _log(self, event: str, reason: str, **inputs: Any) -> None:
        if self._logger is not None:
            self._logger.log("scheduler", event, reason=reason, inputs=inputs)

    def _load_history(self, hotkey: str, policy: PolicyConfig) -> list[HistoryEntry]:
        if hotkey in self._history:
            return self._history[hotkey]
        hist: list[HistoryEntry] = []
        key = history_key(hotkey, self._namespace)
        try:
            if self._private.exists(key):
                raw = json.loads(self._private.get_bytes(key).decode("utf-8"))
                hist = parse_history(raw)[-policy.canned.history_sessions :]
        except Exception as exc:  # corrupt history is our problem, never the miner's
            self._log("scheduler.history.unreadable", str(exc), hotkey=hotkey)
        self._history[hotkey] = hist
        return hist

    def save_history(self, policy: PolicyConfig) -> None:
        for hotkey, hist in sorted(self._history.items()):
            keep = hist[-policy.canned.history_sessions :] if policy.canned.history_sessions else []
            try:
                self._private.put_bytes(
                    history_key(hotkey, self._namespace),
                    json.dumps(dump_history(keep), separators=(",", ":")).encode("utf-8"),
                    content_type="application/json",
                )
            except Exception as exc:
                self._log("scheduler.history.unwritable", str(exc), hotkey=hotkey)

    def _save_verdict(
        self, window_id: int, hotkey: str, phase: str, tape_id: str, session_id: str, verdict: Any
    ) -> None:
        """Keep the judge's whole answer: the audit inputs carry only the numbers the decision reads."""
        if not is_dataclass(verdict) or isinstance(verdict, type):
            return
        key = VERDICT_KEY.format(window_id=window_id, hotkey=hotkey, phase=phase, tape_id=tape_id)
        try:
            self._private.put_bytes(
                f"{self._namespace}/{key}" if self._namespace else key,
                json.dumps({"session_id": session_id, **asdict(verdict)}, default=str).encode("utf-8"),
                content_type="application/json",
            )
        except Exception as exc:  # a lost copy never costs a miner the session
            self._log("scheduler.verdict.unwritable", str(exc), hotkey=hotkey, tape_id=tape_id)

    def _prefetch_one(
        self, prefetch: Callable[[list[CandidateSubmission]], Any], c: CandidateSubmission
    ) -> None:
        """Start one candidate's node run. A bad node is replaced here, while the other candidates run in
        parallel: the measure() calls that follow are serial, and most rented nodes can fail the checks on
        a bad day (2026-12-28: the first five of five). Those calls record the last failure."""
        for attempt in range(1, PREFETCH_ATTEMPTS + 1):
            try:
                prefetch([c])
                return
            except Exception as exc:
                why = f"{type(exc).__name__}: {exc}"[:300]
                self._log("scheduler.prefetch.error", why, hotkey=c.hotkey, attempt=attempt)
                if not isinstance(exc, InfraFault):
                    return

    def _deadline(self, inp: LaunchRunInputs, n_tapes: int) -> float:
        hint = getattr(self._ev, "deadline_s", None)
        if callable(hint):
            return float(hint(n_tapes, inp.tape_duration_s))
        if inp.candidate_deadline_s is not None:
            return inp.candidate_deadline_s
        return max(60.0, n_tapes * (inp.tape_duration_s * 4.0 + 60.0))

    def _measure(
        self,
        inp: LaunchRunInputs,
        cand: CandidateSubmission,
        rec: CandidateRecord,
        tapes: Sequence[LoadedTape],
        phase: EvalPhase,
    ) -> list[SessionEvidence]:
        """One isolated evaluator call → evidence appended to `rec`. Never raises."""
        if not tapes:
            return []
        deadline = self._deadline(inp, len(tapes))
        last_err = ""
        kind: FaultKind = "miner"
        measurements: list[SessionMeasurement] | None = None
        for attempt in range(1, MAX_INFRA_ATTEMPTS + 1):
            try:
                measurements = run_with_deadline(
                    lambda: self._ev.measure(
                        candidate=cand,
                        tapes=tapes,
                        window_id=inp.window_id,
                        phase=phase,
                        window_seed=inp.window_seed,
                    ),
                    deadline,
                    name=f"{phase}-{cand.hotkey[:12]}",
                )
                break
            except Exception as exc:
                kind = classify_exception(exc, untyped=getattr(self._ev, "untyped_fault_kind", "miner"))
                if kind == "miner" and getattr(self._ev, "deadline_fault_kind", "miner") == "infra":
                    kind = "infra" if "deadline" in str(exc) else kind
                last_err = f"{type(exc).__name__}: {exc}"[:500]
                self._log(
                    "scheduler.candidate.error",
                    last_err,
                    hotkey=cand.hotkey,
                    phase=phase,
                    attempt=attempt,
                    fault=kind,
                )
                if kind != "infra":
                    break
        if measurements is None:
            fail_kind: FaultKind = kind
            measurements = [
                SessionMeasurement(tape_id=t.meta.tape_id, result=None, error=last_err, failure=fail_kind)
                for t in tapes
            ]
            if not rec.error:
                rec.error = f"{phase}: {last_err}"
                rec.error_kind = "infra" if fail_kind in ("infra", "no_capacity") else "miner"
        by_tape = {m.tape_id: m for m in measurements}
        out: list[SessionEvidence] = []
        for tape in tapes:
            m = by_tape.get(tape.meta.tape_id) or SessionMeasurement(
                tape_id=tape.meta.tape_id, result=None, error="evaluator returned no result", failure="miner"
            )
            ev = self._evidence(inp, cand, tape, m, phase)
            rec.sessions.append(ev)
            out.append(ev)
        return out

    def _evidence(
        self,
        inp: LaunchRunInputs,
        cand: CandidateSubmission,
        tape: LoadedTape,
        m: SessionMeasurement,
        phase: EvalPhase,
    ) -> SessionEvidence:
        policy = inp.policy
        res = m.result
        session_id = measurement_session_id(cand.hotkey, phase, tape, m)
        completed = res is not None and not m.failure
        judge_rec: JudgeRecord | None = None
        raw_verdict: Any = None
        if completed and m.legacy_axes is None:
            if m.verdict is not None:
                judge_rec = JudgeRecord.from_verdict(
                    m.verdict, attempts=max(1, m.judge_attempts), explicit=explicit_requests(tape.meta)
                )
                raw_verdict = m.verdict
            if (judge_rec is None or not judge_rec.ok) and self._judge is not None and m.clip is not None:
                # duels/confirm: the king's verdict on the same tape enables disagreement escalation
                king_v = self._king_verdicts.get(tape.meta.tape_id) if phase in ("duel", "confirm") else None
                judge_rec, raw_verdict = judge_with_retry(
                    self._judge,
                    clip=m.clip,
                    tape=tape,
                    window_seed=inp.window_seed,
                    clip_id=session_id,
                    retries=policy.judge.retries,
                    artifact_id=cand.artifact_hash,
                    king_verdict=None if "king" in self._roles.get(cand.hotkey, ()) else king_v,
                    av_lag_s=measured_lag_s(m.analysis, policy),
                )
            if raw_verdict is not None and "king" in self._roles.get(cand.hotkey, ()):
                self._king_verdicts[tape.meta.tape_id] = raw_verdict
        if raw_verdict is not None:
            self._notes[session_id] = session_notes(tape.meta.directive_labels, raw_verdict)
            self._save_verdict(inp.window_id, cand.hotkey, phase, tape.meta.tape_id, session_id, raw_verdict)
        canned: GateOutcome | None = None
        if completed:
            hist = self._load_history(cand.hotkey, policy)
            canned = history_canned_gate(m.dhashes, hist, tape.meta.tape_id, policy.canned)
        ev = session_evidence(hotkey=cand.hotkey, phase=phase, tape=tape, m=m, judge=judge_rec, canned=canned)
        self._remember_result(inp, cand, tape, ev, res, phase)
        if (
            judge_rec is not None
            and judge_rec.ok
            and judge_rec.minor_suspected
            and policy.gate_enabled("judge_all_adults")
        ):
            until = self._cooldown.ban_coldkey(cand.coldkey, window_id=inp.window_id)
            self._log(
                "scheduler.coldkey.banned",
                "judge: not all performers are adults (content policy hard ban)",
                hotkey=cand.hotkey,
                coldkey=cand.coldkey,
                until_window=until,
            )
        return ev

    def _remember_result(
        self,
        inp: LaunchRunInputs,
        cand: CandidateSubmission,
        tape: LoadedTape,
        ev: SessionEvidence,
        res: SessionResult | None,
        phase: EvalPhase,
    ) -> None:
        base = res or SessionResult(
            session_id=ev.session_id,
            window_id=inp.window_id,
            tape_id=tape.meta.tape_id,
            artifact_hash=cand.artifact_hash,
            frames_received=0,
            duration_s=0.0,
            effective_fps=0.0,
            max_gap_ms=float(tape.meta.duration_ms),
            chunk_merkle_root="0" * 64,
        )
        self._session_results.append(
            base.model_copy(
                update={
                    "window_id": inp.window_id,
                    "artifact_hash": cand.artifact_hash,
                    "node_info": {
                        **{k: v for k, v in base.node_info.items() if isinstance(v, (str, int, float, bool))},
                        "hotkey": cand.hotkey,
                        "phase": phase,
                    },
                }
            )
        )

    def _stop_idle(
        self, inp: LaunchRunInputs, ctx: DecisionContext, cand: CandidateSubmission, rec: CandidateRecord
    ) -> bool:
        """Idle stop: a challenger that performed nothing on the screen tapes plays duel tapes one at a time
        until it performs a request or `idle_stop_calls` judged calls show none. The rest is not measured:
        most of a window's time goes into measuring and judging recordings, one call after another."""
        need = inp.policy.eligibility.idle_stop_calls
        if need is None:
            return False
        for tape in list(inp.tapes.get("duel", []))[:need]:
            if not 0 < ctx.idle_calls(rec) < need or rec.error_kind == "infra":
                break
            self._measure(inp, cand, rec, [tape], "duel")
        return bool(ctx.idle_stop_reason(rec))

    def _stream_check(self, cand: CandidateSubmission, tapes: Sequence[LoadedTape]) -> StreamCheck | None:
        if cand.n_streams <= 1:
            return None
        fn = getattr(self._ev, "verify_streams", None)
        if not callable(fn):
            return StreamCheck(
                declared=cand.n_streams, verified=False, reason="evaluator cannot run N streams"
            )
        try:
            out = fn(candidate=cand, tapes=tapes)
        except Exception as exc:
            kind = classify_exception(exc, untyped=getattr(self._ev, "untyped_fault_kind", "miner"))
            if kind == "miner":
                return StreamCheck(
                    declared=cand.n_streams,
                    verified=True,
                    passed=False,
                    reason=f"concurrent run crashed: {type(exc).__name__}: {exc}"[:300],
                )
            return StreamCheck(declared=cand.n_streams, verified=False, reason=f"{kind}: {exc}"[:300])
        return out if isinstance(out, StreamCheck) else None

    def _reclassify_shared_faults(self, records: dict[str, CandidateRecord]) -> None:
        """A miner fault whose failure also hit another miner's artifact this window had a shared cause (our
        side or a third party): reclassified as infra — carried over, never counted (A2)."""
        shared = getattr(self._ev, "shared_fault_hotkeys", None)
        if not callable(shared):
            return
        try:
            hotkeys = list(shared())
        except Exception as exc:
            self._log("scheduler.candidate.error", f"shared faults: {exc}"[:300])
            return
        for hk in hotkeys:
            rec = records.get(hk)
            if rec is None or rec.error_kind != "miner":
                continue
            rec.error_kind = "infra"
            rec.error = (
                f"{rec.error} — reclassified: another miner's artifact failed the same way this window "
                "(shared cause, not this miner)"
            )[:800]
            rec.sessions = [
                s.model_copy(update={"failure": "infra"}) if not s.completed and s.failure == "miner" else s
                for s in rec.sessions
            ]
            self._log("scheduler.candidate.reclassified", "miner fault → infra (shared cause)", hotkey=hk)

    # ------------------------------------------------------------------ run
    def run(self, inp: LaunchRunInputs) -> LaunchRunOutput:
        t0 = time.monotonic()
        timings: dict[str, float] = {}
        policy = inp.policy
        tapes = inp.tapes
        records: dict[str, CandidateRecord] = {}
        subs: dict[str, CandidateSubmission] = {}

        def _record(c: CandidateSubmission, role: Role) -> CandidateRecord:
            rec = records.get(c.hotkey)
            if rec is None:
                rec = CandidateRecord(
                    hotkey=c.hotkey,
                    coldkey=c.coldkey,
                    artifact_hash=c.artifact_hash,
                    commit_block=c.commit_block,
                    gpu_model=c.setup.gpu_model,
                    gpu_count=c.setup.gpu_count,
                    n_streams=c.n_streams,
                    roles=[role],
                    is_carryover=c.is_carryover,
                    priority_runner_up=c.priority_runner_up,
                )
                records[c.hotkey] = rec
                subs[c.hotkey] = c
            elif role not in rec.roles:
                rec.roles.append(role)
            return rec

        if inp.king is not None:
            _record(inp.king, "king")
        for s in inp.seat_holders:
            _record(s, "seat")
        for c in sorted(inp.challengers, key=lambda x: (x.commit_block, x.hotkey)):
            if inp.king is not None and c.hotkey == inp.king.hotkey:
                continue
            _record(c, "challenger")

        ctx = DecisionContext(
            policy=policy,
            price_table=inp.price_table,
            window_id=inp.window_id,
            window_seed=inp.window_seed,
            ladder_before=inp.ladder_before,
            n_resamples=inp.n_resamples,
            registered=inp.registered_at_close,
            owner_hotkeys=inp.owner_hotkeys,
            banned_hotkeys=inp.banned_hotkeys,
            confirm_tapes=len(tapes.get("confirm", [])),
        )
        setups = {hk: ctx.setup_quote(rec) for hk, rec in records.items()}
        self._roles = {hk: tuple(rec.roles) for hk, rec in records.items()}
        to_eval = [subs[hk] for hk in records if setups[hk].eligible or subs[hk].n_streams > 1]

        prefetch = getattr(self._ev, "prefetch", None)
        if callable(prefetch) and to_eval:
            self._on_phase("PREFETCH")

            def _pf(c: CandidateSubmission) -> None:
                self._prefetch_one(prefetch, c)

            with ThreadPoolExecutor(max_workers=max(1, inp.max_parallel_prefetch)) as pool:
                list(pool.map(_pf, to_eval))
            timings["prefetch"] = round(time.monotonic() - t0, 1)

        # -- KING_RUN (+ ladder seats): re-gated every window (K1) ---------------------------------
        self._on_phase("KING_RUN")
        king_eligible = king_unverified = False
        if inp.king is not None and (setups[inp.king.hotkey].eligible or inp.king.n_streams > 1):
            krec = records[inp.king.hotkey]
            self._measure(inp, inp.king, krec, tapes.get("duel", []), "king")
            self._measure(inp, inp.king, krec, tapes.get("confirm", []), "confirm")
            if inp.king.n_streams > 1:  # a declared N is re-verified every window, like a challenger's
                krec.stream_check = self._stream_check(inp.king, tapes.get("duel", []))
                setups[inp.king.hotkey] = ctx.setup_quote(krec)
            status = ctx.holder_status(krec, setups[inp.king.hotkey])
            king_eligible, king_unverified = status == "eligible", status == "unverified"
        for seat in inp.seat_holders:
            if inp.king is not None and seat.hotkey == inp.king.hotkey:
                continue
            srec = records[seat.hotkey]
            if setups[seat.hotkey].eligible and seat.hotkey in set(inp.registered_at_close):
                self._measure(inp, seat, srec, tapes.get("duel", []), "seat")
        timings["king_run"] = round(time.monotonic() - t0, 1)

        # -- SCREENING -------------------------------------------------------------------------------
        self._on_phase("SCREENING")
        entrants: list[WindowEntrant] = []
        for hk, rec in records.items():
            if "challenger" not in rec.roles:
                continue
            cand = subs[hk]
            # rejected on setup (P0-2): no GPU spent, unless a verified multi-stream run could fix the cost
            if not setups[hk].eligible and cand.n_streams <= 1:
                continue
            self._measure(inp, cand, rec, tapes.get("screen", []), "screen")
            rec.stream_check = self._stream_check(cand, tapes.get("screen", []))
            setups[hk] = ctx.setup_quote(rec)
            agg = ctx.aggregate(rec, {"screen"}, setups[hk].cost_penalty)
            ok, _why = ctx.screen_qualifies(agg, setups[hk])
            if ok and self._stop_idle(inp, ctx, cand, rec):
                self._log("scheduler.candidate.idle", ctx.idle_stop_reason(rec), hotkey=hk)
                continue
            if ok:
                entrants.append(
                    WindowEntrant(
                        hotkey=hk,
                        coldkey=cand.coldkey,
                        artifact_hash=cand.artifact_hash,
                        commit_block=cand.commit_block,
                        screen_score=agg.rank if agg is not None else 0.0,
                        is_carryover=cand.is_carryover,
                        priority_runner_up=cand.priority_runner_up,
                    )
                )
        plan = schedule_duel_queue(
            entrants, window_id=inp.window_id, daily_budget_usd=inp.daily_budget_usd, cooldown=self._cooldown
        )
        # Without a measured king there is nothing to duel against: qualified challengers carry over.
        duelists = [] if king_unverified else [e.hotkey for e in plan.selected]
        timings["screening"] = round(time.monotonic() - t0, 1)

        # -- DUELS + CONFIRM ------------------------------------------------------------------------------
        self._on_phase("DUELS")
        king_rec = records.get(inp.king.hotkey) if inp.king is not None else None
        king_setup = setups.get(inp.king.hotkey) if inp.king is not None else None
        winners: list[str] = []
        duel_results: list[tuple[str, DuelRecord]] = []  # cooldown bookkeeping at CLOSING (A2)
        for hk in duelists:
            cand, rec = subs[hk], records[hk]
            played = {s.tape_id for s in rec.sessions if s.phase == "duel"}  # by the idle check
            left = [t for t in tapes.get("duel", []) if t.meta.tape_id not in played]
            self._measure(inp, cand, rec, left, "duel")
            if ctx.idle_stop_reason(rec):
                continue
            d = ctx.duel(
                king_rec, king_setup, king_eligible, rec, setups[hk], kind="duel", num_duelists=len(duelists)
            )
            duel_results.append((hk, d))
            if d.outcome == "won":
                winners.append(hk)
        self._on_phase("CONFIRM")
        for hk in winners:
            cand, rec = subs[hk], records[hk]
            self._measure(inp, cand, rec, tapes.get("confirm", []), "confirm")
            if policy.replication.enabled:
                conf = ctx.duel(
                    king_rec, king_setup, king_eligible, rec, setups[hk], kind="confirm", num_duelists=1
                )
                if conf.outcome == "won":
                    replicate = getattr(self._ev, "replicate", None)
                    rep_tapes = list(tapes.get("duel", [])) + list(tapes.get("confirm", []))
                    if callable(replicate):
                        self._measure(inp, cand, rec, rep_tapes, "replica")
        timings["duels"] = round(time.monotonic() - t0, 1)

        # -- CLOSING ---------------------------------------------------------------------------------------
        self._on_phase("CLOSING")
        self._reclassify_shared_faults(records)
        for hk, d in duel_results:
            # Only a duel decided on the miner's own sessions counts toward the coldkey cooldown: never one we
            # could not run or judge (infra, no capacity, judge outage, a shared cause found at closing; A2).
            decided = d.outcome in ("won", "lost", "failed_gate", "ineligible")
            if not decided or records[hk].error_kind == "infra":
                continue
            lcb = d.lcb if d.lcb is not None else (0.0 if d.outcome == "won" else -1.0)
            self._cooldown.record_duel_result(
                subs[hk].coldkey, window_id=inp.window_id, lcb=lcb, won=d.outcome == "won"
            )
        node_probes = getattr(self._ev, "node_probes", None)  # node performance probes (report cards)
        if callable(node_probes):
            for hk, rec in records.items():
                try:
                    rec.node_probes = [dict(p) for p in node_probes(hk)]
                except Exception as exc:
                    self._log("scheduler.candidate.error", f"node probes: {exc}"[:300], hotkey=hk)
        audit = LaunchAuditInputs(
            window_id=inp.window_id,
            cutoff_block_hash=inp.cutoff_block_hash,
            policy=policy,
            ladder_before=inp.ladder_before,
            record_before=inp.record_before,
            registered_at_close=sorted(set(inp.registered_at_close)),
            owner_hotkeys=sorted(set(inp.owner_hotkeys)),
            banned_hotkeys=sorted(set(inp.banned_hotkeys)),
            candidates=[records[hk] for hk in sorted(records)],
            duelists=duelists,
            n_resamples=inp.n_resamples,
            previous_payout=inp.previous_payout,
            confirm_tapes=len(tapes.get("confirm", [])),
        )
        decision = decide_window(audit, inp.price_table, inp.window_seed)
        self.save_history(policy)
        timings["total"] = round(time.monotonic() - t0, 1)
        return LaunchRunOutput(
            audit=audit,
            decision=decision,
            session_results=list(self._session_results),
            duel_queue={
                "selected": duelists,
                "carryover": [e.hotkey for e in plan.carryover],
                "skipped_cooldown": [e.hotkey for e in plan.skipped_cooldown],
            },
            timings_s=timings,
            session_notes=dict(self._notes),
        )
