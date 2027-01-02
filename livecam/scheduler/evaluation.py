"""Evaluator and judge contracts of the launch-policy window, plus isolation helpers.

A `SessionEvaluator` measures: it replays tapes against a miner artifact (locally, on a Lium pod, or from a
cache of earlier pod runs) and returns one `SessionMeasurement` per tape — harness result, decoded-recording
analysis, recording path, 1-fps dHashes and, if already available, the judge verdict. Scoring is not its job:
the orchestrator judges (with retries), runs the canned-clip check against the miner's own history and turns
everything into `SessionEvidence` for the policy.

The developer's `ArtifactEvaluator` (synthetic / local reference) is wrapped by `LegacyEvaluatorAdapter`: it
already returns finished axes and gates, which the policy takes as they are (`legacy_axes`).
"""

from __future__ import annotations

import inspect
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

from livecam.common.schemas import GateOutcome, SessionResult
from livecam.metrics.cv_extractors import PrivateMetricCalibration
from livecam.scheduler.faults import FaultKind, MinerFault
from livecam.scoring.inputs import JudgeRecord, JudgeVerdictLike, RecordingAnalysisLike, judge_failure
from livecam.tapes.demo_builder import LoadedTape
from livecam.tapes.profiles import explicit_requests

if TYPE_CHECKING:
    from livecam.scheduler.orchestrator import ArtifactEvaluator, CandidateSubmission
    from livecam.scoring.launch import StreamCheck

EvalPhase = Literal["king", "seat", "screen", "duel", "confirm", "replica"]


@dataclass
class SessionMeasurement:
    tape_id: str
    result: SessionResult | None
    error: str = ""
    failure: FaultKind | Literal[""] = ""
    analysis: RecordingAnalysisLike | None = None
    verdict: JudgeVerdictLike | None = (
        None  # pre-judged (e.g. cached); otherwise the orchestrator judges `clip`
    )
    judge_attempts: int = 0
    clip: Path | None = None
    dhashes: tuple[int, ...] = ()
    legacy_axes: dict[str, float] | None = None
    legacy_segment_mult: list[float] | None = None
    host: str = ""
    stream: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class SessionEvaluator(Protocol):
    def measure(
        self,
        *,
        candidate: CandidateSubmission,
        tapes: Sequence[LoadedTape],
        window_id: int,
        phase: EvalPhase,
        window_seed: str,
    ) -> list[SessionMeasurement]: ...


class JudgeClient(Protocol):
    """Adapter over the v3 judge cascade (agent J): judge one recorded session against its tape."""

    def judge_session(
        self,
        *,
        clip: Path,
        tape: LoadedTape,
        window_seed: str,
        clip_id: str,
        artifact_id: str = "",
        king_verdict: Any = None,
        av_lag_s: float = 0.0,
    ) -> JudgeVerdictLike: ...


def judge_with_retry(
    judge: JudgeClient | None,
    *,
    clip: Path | None,
    tape: LoadedTape,
    window_seed: str,
    clip_id: str,
    retries: int,
    artifact_id: str = "",
    king_verdict: Any = None,
    av_lag_s: float = 0.0,
) -> tuple[JudgeRecord | None, Any]:
    """Call the judge up to 1 + retries times; API/parse errors are judge failures, never miner failures.

    Returns the serialisable record and the raw verdict (kept for king/challenger disagreement escalation).
    """
    if judge is None or clip is None or not clip.is_file():
        return None, None
    last = "judge not called"
    lag_kw: dict[str, Any] = {}
    if av_lag_s > 0.0:
        params: Mapping[str, inspect.Parameter]
        try:
            params = inspect.signature(judge.judge_session).parameters
        except (TypeError, ValueError):
            params = {}
        if "av_lag_s" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        ):
            lag_kw["av_lag_s"] = av_lag_s
    for attempt in range(1, retries + 2):
        try:
            verdict = judge.judge_session(
                clip=clip,
                tape=tape,
                window_seed=window_seed,
                clip_id=clip_id,
                artifact_id=artifact_id,
                king_verdict=king_verdict,
                **lag_kw,
            )
        except Exception as exc:  # judge backend error: judge failure, not a miner failure
            last = f"{type(exc).__name__}: {exc}"
            continue
        rec = JudgeRecord.from_verdict(verdict, attempts=attempt, explicit=explicit_requests(tape.meta))
        if rec.ok:
            return rec, verdict
        last = rec.error or "judge returned ok=False"
    return JudgeRecord.from_verdict(judge_failure(last), attempts=retries + 1), None


class DeadlineExceeded(MinerFault):
    """The evaluator call did not return within its deadline (the window goes on without it)."""


def run_with_deadline[R](fn: Callable[[], R], timeout_s: float, *, name: str = "evaluation") -> R:
    """Run `fn` in a daemon thread; raise `DeadlineExceeded` if it does not finish in time.

    A hung call cannot block the window: the thread is abandoned (daemon) and the candidate is recorded
    as failed.
    """
    box: dict[str, Any] = {}

    def _target() -> None:
        try:
            box["value"] = fn()
        except BaseException as exc:  # re-raised in the caller's thread
            box["error"] = exc

    t = threading.Thread(target=_target, name=f"livecam-{name}", daemon=True)
    t.start()
    t.join(timeout_s)
    if t.is_alive():
        raise DeadlineExceeded(f"{name} exceeded its {timeout_s:.0f} s deadline")
    if "error" in box:
        raise box["error"]
    return box["value"]  # type: ignore[no-any-return]


class LegacyEvaluatorAdapter:
    """Wrap the developer's `ArtifactEvaluator` (one call per tape, so every session gets its own dHashes)."""

    def __init__(self, inner: ArtifactEvaluator, *, calibration: PrivateMetricCalibration) -> None:
        self._inner = inner
        self._calibration = calibration

    def measure(
        self,
        *,
        candidate: CandidateSubmission,
        tapes: Sequence[LoadedTape],
        window_id: int,
        phase: EvalPhase,
        window_seed: str,
    ) -> list[SessionMeasurement]:
        legacy_phase: Literal["king", "screen", "duel", "confirm"] = (
            "duel" if phase == "seat" else ("confirm" if phase == "replica" else phase)
        )
        from livecam.judges.venice import JudgeUnavailableError

        out: list[SessionMeasurement] = []
        for tape in tapes:
            try:
                res = self._inner.evaluate(
                    candidate=candidate,
                    tapes=[tape],
                    window_id=window_id,
                    phase=legacy_phase,
                    calibration=self._calibration,
                    historical_dhashes=(),
                )
            except JudgeUnavailableError as exc:  # judge outage: excluded, never a miner failure
                out.append(
                    SessionMeasurement(
                        tape_id=tape.meta.tape_id,
                        result=None,
                        error=f"judge unavailable: {exc}",
                        failure="infra",
                    )
                )
                continue
            sess = res.session_results[0] if res.session_results else None
            segs = res.tape_segments[0] if res.tape_segments else []
            mean = sum(segs) / len(segs) if segs else 0.0
            mult = [s / mean for s in segs] if mean > 0 else None
            # the canned-clip gate is recomputed centrally against the miner's own history (K6)
            gates: list[GateOutcome] = (
                [g for g in sess.gates if g.name != "no_canned_clips"] if sess is not None else []
            )
            if not res.gates_passed and all(g.passed for g in gates):
                gates.append(
                    GateOutcome(
                        name="evaluator_gates",
                        passed=False,
                        value=0.0,
                        threshold=1.0,
                        reason=res.reason or "evaluator reported failed gates",
                    )
                )
            if sess is not None:
                sess = sess.model_copy(update={"gates": gates})
            out.append(
                SessionMeasurement(
                    tape_id=tape.meta.tape_id,
                    result=sess,
                    error="" if sess is not None else (res.reason or "no session result"),
                    failure="" if sess is not None else "miner",
                    dhashes=tuple(res.canned_hashes),
                    legacy_axes=dict(sess.axes) if sess is not None else None,
                    legacy_segment_mult=mult,
                )
            )
        return out


def verify_streams_hook(evaluator: object) -> Callable[..., StreamCheck | None] | None:
    fn = getattr(evaluator, "verify_streams", None)
    return fn if callable(fn) else None
