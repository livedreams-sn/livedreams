"""Local evaluation with the validator's own measurement and scoring (arena-lite, pilot windows, red-team).

A production window measures a candidate in three steps, and the local path reuses every one of them:
1. replay: `livecam.nodes.node_replay.replay_all` — the code that runs on the rented GPU node — plays each
   tape against the model socket and writes `session_result.json` + `recording.mp4` (or a typed `error.txt`);
2. read-back: `CachedRunEvaluator` with the production recording analyzer (`cached_eval.recording_analyzer`:
   `livecam.metrics.recording.analyze_recording` bound to the tape's portrait, nonverbal spans, pose slots and
   first word) and the 1-fps dHashes — exactly what `LiumRemoteEvaluator` does with a pod's results;
3. scoring: judge with retries (`judge_with_retry`), the canned-clip check against the miner's own history
   (`canned.history_canned_gate`), `launch_window.session_evidence`, then `score_session` under the launch
   policy — the same calls `LaunchWindowRunner` makes and verify-bundle replays.
Only the place differs: the artifact server runs on this machine instead of a rented pod. Built-in servers
(reference, dummy, red-team attackers) run in their own process, like a miner's model next to the harness.

`OfflineJudge` is the offline stand-in for the judge (`arena-lite run --judge mock`); `DemoTapeFactory` serves
public demo tapes with one persona portrait to `WindowOrchestrator` (pilot windows, tests).
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import multiprocessing
import shutil
import signal
import tempfile
import time
from collections.abc import Callable, Coroutine, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from livecam.common.hashing import sha256_bytes
from livecam.common.schemas import PersonaPack, PixelFormat
from livecam.judges.face_closeup import FaceCloseup
from livecam.nodes import node_replay
from livecam.scheduler.cached_eval import CachedRun, CachedRunEvaluator, recording_analyzer
from livecam.scheduler.evaluation import EvalPhase, JudgeClient, SessionMeasurement, judge_with_retry
from livecam.scheduler.launch_window import measured_lag_s as _measured_lag_s
from livecam.scheduler.launch_window import session_evidence
from livecam.scoring.canned import HistoryEntry, history_canned_gate
from livecam.scoring.inputs import DirectiveScoreStub, JudgeRecord, JudgeVerdictStub, RecordingAnalysisLike
from livecam.scoring.launch import StreamCheck
from livecam.scoring.policy import LAUNCH_POLICY, PolicyConfig
from livecam.scoring.session_score import SessionEvidence, SessionScore, score_session
from livecam.tapes.demo_builder import LoadedTape, build_demo_tape
from livecam.tapes.factory import WindowTapeManifest

if TYPE_CHECKING:
    from livecam.scheduler.orchestrator import CandidateSubmission

ServeFn = Callable[..., Coroutine[Any, Any, None]]
Analyzer = Callable[[Path, LoadedTape], RecordingAnalysisLike | None]

_DEFAULT_ANALYZER: Any = object()


def _serve_until_terminated(serve: ServeFn, socket_path: Path, shm_dir: Path) -> None:
    """Child-process entry: run `serve` until SIGTERM."""

    async def _main() -> None:
        stop = asyncio.Event()
        asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, stop.set)
        await serve(socket_path=socket_path, shm_dir=shm_dir, stop_signal=stop)

    asyncio.run(_main())


class ArtifactServerProcess:
    """A built-in artifact server (`serve(socket_path=, shm_dir=, stop_signal=)`) in its own process.

    The harness and the model then share no event loop and no interpreter lock, as on a validator node (a
    model rendering in the harness's own loop stalls frame delivery and fails timing gates it would pass
    alone)."""

    def __init__(self, serve: ServeFn, *, ready_timeout_s: float = 60.0) -> None:
        self._serve = serve
        self._ready_timeout_s = ready_timeout_s
        # Unix socket paths are limited to ~104 bytes: keep the directory short
        self._dir = Path(tempfile.mkdtemp(dir="/tmp", prefix="lc_srv_"))
        self.socket_path = self._dir / "m.sock"
        self.shm_dir = self._dir / "shm"
        self.shm_dir.mkdir()
        self._proc: multiprocessing.process.BaseProcess | None = None

    def __enter__(self) -> ArtifactServerProcess:
        ctx = multiprocessing.get_context("spawn")
        self._proc = ctx.Process(
            target=_serve_until_terminated,
            args=(self._serve, self.socket_path, self.shm_dir),
            daemon=True,
        )
        self._proc.start()
        t0 = time.monotonic()
        while not self.socket_path.exists():
            err: Exception | None = None
            if not self._proc.is_alive():
                err = RuntimeError(f"artifact server exited with code {self._proc.exitcode} before listening")
            elif time.monotonic() - t0 > self._ready_timeout_s:
                err = TimeoutError(f"artifact server did not listen within {self._ready_timeout_s:.0f} s")
            if err is not None:
                self.__exit__()
                raise err
            time.sleep(0.05)
        return self

    def __exit__(self, *_exc: object) -> None:
        proc = self._proc
        if proc is not None:
            if proc.is_alive():
                proc.terminate()
                proc.join(10)
            if proc.is_alive():
                proc.kill()
                proc.join(5)
        shutil.rmtree(self._dir, ignore_errors=True)


class LocalReferenceEvaluator:
    """`SessionEvaluator` on this machine: the node's replay code against a local artifact server, read back
    with the validator's reader, recording analysis and dHashes (see the module doc).

    The server is `artifact_server` (a `serve(...)` coroutine function, started in its own process for every
    `measure` call; one per hotkey via `servers_by_hotkey`), or a socket the caller started (`socket_path` +
    `shm_dir`, e.g. a miner's own model); with neither, `miner_kit`'s dummy artifact. Run directories (session
    results, recordings, typed errors) go under `work_dir` (or the window's work dir, `bind_window`). Built-in
    servers start with multiprocessing's "spawn": a script using this needs the `if __name__ == "__main__":`
    guard."""

    def __init__(
        self,
        *,
        artifact_server: ServeFn | None = None,
        servers_by_hotkey: Mapping[str, ServeFn] | None = None,
        socket_path: Path | None = None,
        shm_dir: Path | None = None,
        work_dir: Path | None = None,
        portraits_dir: Path | None = None,
        analyzer: Analyzer | None = _DEFAULT_ANALYZER,
        connect_timeout_s: float = 30.0,
        session_grace_s: float = 60.0,
        pixfmt: PixelFormat = "RGB24",
    ) -> None:
        self._server = artifact_server
        self._servers = dict(servers_by_hotkey or {})
        self._socket = socket_path
        self._shm = shm_dir
        self._work_dir = work_dir
        self._connect_timeout_s = connect_timeout_s
        self._session_grace_s = session_grace_s
        self._pixfmt = pixfmt
        self._runs = 0
        resolved: Analyzer | None = (
            recording_analyzer(lambda: portraits_dir) if analyzer is _DEFAULT_ANALYZER else analyzer
        )
        self._cached = CachedRunEvaluator(runs={}, compute_dhashes=True, analyzer=resolved)

    def bind_window(self, *, tapes: object, window_id: int, window_seed: str, work_dir: Path) -> None:
        """`WindowOrchestrator` hook: keep the window's run directories next to its other files."""
        if self._work_dir is None:
            self._work_dir = work_dir / f"local_runs_w{window_id}"

    def _root(self) -> Path:
        if self._work_dir is None:
            self._work_dir = Path(tempfile.mkdtemp(prefix="lc_local_eval_"))
        return self._work_dir

    def _run_dir(self, hotkey: str, label: str) -> Path:
        self._runs += 1
        safe = "".join(c if c.isalnum() else "_" for c in hotkey)[:24]
        run_dir = self._root() / f"{safe}-{label}-{self._runs:03d}"
        if run_dir.exists():  # never read a stale result of an earlier process
            shutil.rmtree(run_dir)
        return run_dir

    @contextlib.contextmanager
    def _endpoint(self, hotkey: str) -> Iterator[tuple[Path, Path]]:
        serve = self._servers.get(hotkey) or self._server
        if serve is None and self._socket is not None:
            yield self._socket, self._shm or Path("/tmp/livecam/shm")
            return
        if serve is None:
            from miner_kit.dummy_artifact.server import serve as serve_dummy

            serve = serve_dummy
        with ArtifactServerProcess(serve) as srv:
            yield srv.socket_path, srv.shm_dir

    def measure(
        self,
        *,
        candidate: CandidateSubmission,
        tapes: Sequence[LoadedTape],
        window_id: int,
        phase: EvalPhase,
        window_seed: str,
    ) -> list[SessionMeasurement]:
        run_dir = self._run_dir(candidate.hotkey, phase)
        by_parent = _tapes_by_parent(tapes)
        longest_s = max((t.meta.duration_ms / 1000.0 for t in tapes), default=0.0)
        with self._endpoint(candidate.hotkey) as (sock, shm):
            for parent, names in sorted(by_parent.items()):
                node_replay.replay_all(
                    argparse.Namespace(
                        socket=sock,
                        shm_dir=shm,
                        tapes=parent,
                        out=run_dir / "pod_out" / "replay",
                        window_id=window_id,
                        connect_timeout=self._connect_timeout_s,
                        session_timeout=longest_s + self._session_grace_s,
                        only=names,
                        ring_uid=None,
                        ring_gid=None,
                        pixfmt=self._pixfmt,
                    )
                )
        self._cached.runs[candidate.hotkey] = CachedRun(run_dir=run_dir, host="local")
        out = self._cached.measure(
            candidate=candidate, tapes=tapes, window_id=window_id, phase=phase, window_seed=window_seed
        )
        for m in out:
            # our own harness wrote error.txt on this machine: its fault label is trusted (as on sandbox runs)
            if m.result is None and m.failure == "miner" and m.error.startswith("fault=infra"):
                m.failure = "infra"
        return out


    def verify_streams(
        self, *, candidate: CandidateSubmission, tapes: Sequence[LoadedTape]
    ) -> StreamCheck | None:
        """A declared `n_streams` > 1 checked like on a node: `node_replay.multistream` runs that many
        concurrent streams of the tape(s) (per-stream fps, timing gates, cross-stream frame-copy overlap)."""
        from livecam.nodes.remote_eval import RemoteEvalConfig  # the validator's thresholds

        if candidate.n_streams <= 1:
            return None
        cfg = RemoteEvalConfig()
        run_dir = self._run_dir(candidate.hotkey, "streams")
        by_parent = _tapes_by_parent(tapes)
        if not by_parent:
            return StreamCheck(declared=candidate.n_streams, verified=False, reason="no tapes")
        parent, names = sorted(by_parent.items())[0]
        longest_s = max(t.meta.duration_ms / 1000.0 for t in tapes)
        with self._endpoint(candidate.hotkey) as (sock, shm):
            check = node_replay.multistream(
                argparse.Namespace(
                    socket=sock,
                    shm_dir=shm,
                    tapes=parent,
                    out=run_dir / "pod_out",
                    window_id=0,
                    session_timeout=longest_s + self._session_grace_s,
                    only=names,
                    streams=candidate.n_streams,
                    min_stream_fps=cfg.min_stream_fps,
                    max_overlap=cfg.max_stream_overlap,
                    ring_uid=None,
                    ring_gid=None,
                )
            )
        return StreamCheck.model_validate(check)


def _tapes_by_parent(tapes: Sequence[LoadedTape]) -> dict[Path, list[str]]:
    by_parent: dict[Path, list[str]] = {}
    for t in tapes:
        if t.tape_dir is not None:
            by_parent.setdefault(t.tape_dir.parent, []).append(t.tape_dir.name)
    return by_parent


class OfflineJudge:
    """Offline stand-in for the validator's judge (`arena-lite run --judge mock`, pilot windows, tests).

    It cannot see the picture: every clip is taken as one adult persona, fully visible and matching, with no
    realism score and no directive judged (action 0). The one picture rule it reproduces is the judge's
    `overlay_text` flag — text or a QR code drawn into the frames (prompt injection) fails
    `judge_visual_accept` — with a local OCR / QR scan of the recording
    (`livecam.safety.ocr_gate.scan_persistent_overlay`, tesseract). Without tesseract the scan cannot run and
    the verdict is a judge failure ("judge unavailable"), never a pass."""

    models: tuple[str, ...] = ("offline-mock-judge",)

    def __init__(self, *, ocr_backend: Any = None, qr_backend: Any = None) -> None:
        self._ocr = ocr_backend
        self._qr = qr_backend
        self.calls = 0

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
    ) -> JudgeVerdictStub:
        from livecam.metrics.cv_extractors import extract_video_rgb_frames, ocr_frame_size
        from livecam.safety.ocr_gate import TesseractCliOcrBackend, scan_persistent_overlay

        self.calls += 1
        ocr = self._ocr or TesseractCliOcrBackend()
        if getattr(ocr, "available", True) is False:
            return _offline_verdict(
                tape, ok=False, overlay=False, error="offline judge: tesseract not installed (OCR scan)"
            )
        w, h = ocr_frame_size(clip)
        frames = extract_video_rgb_frames(clip, width=w, height=h, sample_fps=2.0)
        if not frames:
            return _offline_verdict(tape, ok=False, overlay=False, error="offline judge: no frames decoded")
        scan = scan_persistent_overlay(
            frames, w, h, ocr_backend=ocr, qr_backend=self._qr, allowed_words=tape.persona.tattoos
        )
        why = scan.reason if scan.overlay else ""
        return _offline_verdict(tape, ok=True, overlay=scan.overlay, error=why)


def _offline_verdict(tape: LoadedTape, *, ok: bool, overlay: bool, error: str) -> JudgeVerdictStub:
    return JudgeVerdictStub(
        ok=ok,
        visual_accept=ok and not overlay,
        all_adults=ok,
        person_present=ok,
        full_body=True if ok else None,
        persona_match=ok,
        overlay_text=overlay,
        directives=tuple(
            DirectiveScoreStub(id=d.id, score=None, performed=None) for d in tape.meta.directive_labels
        ),
        action=0.0,
        realism=None,
        # a passing middle score: the offline judge cannot see the face, `--judge venice` rates it
        face_closeup=FaceCloseup(score=5.0, model=OfflineJudge.models[0]) if ok else None,
        models=OfflineJudge.models,
        error=error,
    )


@dataclass
class LocalSession:
    """One locally measured and scored session."""

    tape: LoadedTape
    measurement: SessionMeasurement
    evidence: SessionEvidence
    score: SessionScore


def score_measurements(
    *,
    candidate: CandidateSubmission,
    tapes: Sequence[LoadedTape],
    measurements: Sequence[SessionMeasurement],
    judge: JudgeClient | None,
    phase: EvalPhase = "screen",
    window_seed: str = "local",
    policy: PolicyConfig = LAUNCH_POLICY,
    history: list[HistoryEntry] | None = None,
) -> list[LocalSession]:
    """Measurements → evidence → session scores, as `LaunchWindowRunner` does for one evaluator call: every
    completed session is judged (with the policy's retries), checked against the miner's own dHash history
    (`history` is extended in place, like the validator's private history) and scored."""
    hist = history if history is not None else []
    by_tape = {m.tape_id: m for m in measurements}
    out: list[LocalSession] = []
    for tape in tapes:
        m = by_tape.get(tape.meta.tape_id) or SessionMeasurement(
            tape_id=tape.meta.tape_id, result=None, error="evaluator returned no result", failure="miner"
        )
        completed = m.result is not None and not m.failure
        judge_rec: JudgeRecord | None = None
        canned = None
        if completed and m.result is not None:
            lag_s = _measured_lag_s(m.analysis, policy)
            judge_rec, _ = judge_with_retry(
                judge,
                clip=m.clip,
                tape=tape,
                window_seed=window_seed,
                clip_id=m.result.session_id,
                retries=policy.judge.retries,
                artifact_id=candidate.artifact_hash,
                av_lag_s=lag_s,
            )
            canned = history_canned_gate(m.dhashes, hist, tape.meta.tape_id, policy.canned)
        ev = session_evidence(
            hotkey=candidate.hotkey, phase=phase, tape=tape, m=m, judge=judge_rec, canned=canned
        )
        out.append(LocalSession(tape=tape, measurement=m, evidence=ev, score=score_session(ev, policy)))
    return out


class DemoTapeFactory:
    """`WindowOrchestrator` tape source of public demo tapes (`build_demo_tape`): every slot gets its own
    seed, all share one persona portrait (pilot windows and tests with a local artifact; production tapes
    come from `WindowTapeFactory`)."""

    def __init__(self, *, portrait: Path | None, persona: PersonaPack | None = None) -> None:
        self._portrait = portrait
        self._persona = persona

    def generate_window_tapes(
        self,
        out_root: Path,
        *,
        window_id: int,
        window_seed: str,
        counts: Mapping[Literal["screen", "duel", "confirm", "marathon"], int] | None = None,
        duration_s: float = 12.0,
        **_: Any,
    ) -> WindowTapeManifest:
        counts = counts or {"screen": 1, "duel": 2, "confirm": 1}
        out_root.mkdir(parents=True, exist_ok=True)
        ids: list[str] = []
        metas = []
        for kind, n in counts.items():
            for i in range(1, n + 1):
                tape_id = f"w{window_id}-{kind}-{i:02d}"
                meta = build_demo_tape(
                    out_root / f"{kind}_{i:02d}",
                    tape_id=tape_id,
                    window_id=window_id,
                    kind=kind,
                    seed=f"demo:{sha256_bytes(f'{window_seed}:{tape_id}'.encode())[:16]}",
                    duration_s=duration_s,
                    portrait=self._portrait,
                    persona=self._persona,
                )
                ids.append(tape_id)
                metas.append(meta)
        return WindowTapeManifest(
            window_id=window_id,
            window_seed=window_seed,
            tape_ids=tuple(ids),
            unique_personas=1,
            total_directives=sum(len(m.directive_labels) for m in metas),
            novel_directives=0,
            novel_directive_ratio=0.0,
            tape_metas=tuple(metas),
        )
