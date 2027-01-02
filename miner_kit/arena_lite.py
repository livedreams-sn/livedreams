"""WP11 arena-lite: open-source miner CLI for local diagnostics, sealing, and evaluation.

`arena-lite run` measures and scores sessions with the validator's own code (`livecam.scheduler.local_eval`):
the node replay harness, the production recording analysis and the launch policy's gates and ranking."""

from __future__ import annotations

import base64
import contextlib
import importlib
import json
import os
import platform
import shutil
import sys
import tarfile
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any, Literal, Protocol

import typer
from pydantic import BaseModel, ConfigDict, Field

from livecam.artifact.crypto import (
    MAX_SHARD_BYTES,
    generate_validator_keypair,
    public_key_from_bytes,
    seal_file,
)
from livecam.artifact.inspector import inspect_unsealed_tar
from livecam.common.hashing import canonical_json, sha256_bytes
from livecam.common.schemas import ChainCommitV2, GpuSetup, ModelPriceEntry, PixelFormat, PriceTable
from livecam.nodes.sandbox_node import BASE_APT_PACKAGES
from livecam.pricing.formula import quote_setup
from livecam.publish.report_cards import (
    GateLine,
    SessionLine,
    fix_hints,
    policy_thresholds,
    session_report_lines,
)
from livecam.scheduler.evaluation import EvalPhase, JudgeClient, SessionMeasurement
from livecam.scheduler.faults import InfraFault, MinerFault
from livecam.scheduler.local_eval import LocalReferenceEvaluator, OfflineJudge, score_measurements
from livecam.scheduler.orchestrator import CandidateSubmission
from livecam.scoring.canned import HistoryEntry, dump_history, parse_history
from livecam.scoring.launch import (
    CandidateRecord,
    CandidateStanding,
    DecisionContext,
    LadderRecord,
    StreamCheck,
)
from livecam.scoring.policy import policy_for_new_models
from livecam.tapes.demo_builder import LoadedTape, build_demo_tape, load_tape_bundle
from miner_kit.dummy_artifact.server import serve as serve_dummy

# The reference avatar and the recording analysis need OpenCV (the `metrics` extra and libGL). They are
# imported where they are used, so that `doctor` can run on a bare install and say what is missing.

LOCAL_HOTKEY = "local-arena-lite"


class SessionEvaluatorLike(Protocol):
    """What `_score` needs: `LocalReferenceEvaluator` or the sandbox's `LocalSandboxEvaluator`."""

    def measure(
        self,
        *,
        candidate: CandidateSubmission,
        tapes: Sequence[LoadedTape],
        window_id: int,
        phase: EvalPhase,
        window_seed: str,
    ) -> list[SessionMeasurement]: ...

    def verify_streams(
        self, *, candidate: CandidateSubmission, tapes: Sequence[LoadedTape]
    ) -> StreamCheck | None: ...


app = typer.Typer(
    name="arena-lite",
    help="LiveCam Miner Toolkit: check environment, seal artifacts, and run local evaluation.",
    no_args_is_help=True,
)


def _import_problem(module: str) -> str | None:
    """Why `module` cannot be imported here (None = it can); a missing system library counts too."""
    try:
        importlib.import_module(module)
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"[:300]
    return None


def _cv_assets_problem() -> str | None:
    try:
        from livecam.metrics.assets import resolve_cv_assets

        resolve_cv_assets().require()
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"[:300]
    return None


def environment_problems() -> list[str]:
    """What `arena-lite run` needs and this machine lacks, each with the command that fixes it."""
    apt = f"sudo apt-get install -y {' '.join(BASE_APT_PACKAGES)}"
    sync = "uv sync --frozen --extra dev --extra metrics --extra iqa"
    out: list[str] = []
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            out.append(f"{tool} not found (records and decodes every session): {apt}")
    if shutil.which("tesseract") is None:
        out.append(f"tesseract not found (the offline judge scans for text; without it: no verdict): {apt}")
    missing_cv = False
    for module in ("cv2", "mediapipe", "pyiqa"):
        why = _import_problem(module)
        if why is None:
            continue
        missing_cv = True
        fix = apt if "lib" in why and ".so" in why else sync
        out.append(f"{module} cannot be imported ({why}): {fix}")
    if not missing_cv:
        why = _cv_assets_problem()
        if why is not None:
            out.append(f"analysis model files are missing ({why}): scripts/fetch-cv-assets.sh")
    return out


@app.command("doctor")
def doctor() -> None:
    """Check that this machine can run `arena-lite run`; lists what is missing and how to install it."""
    import bittensor as bt

    nvidia_smi = shutil.which("nvidia-smi")
    problems = environment_problems()
    shm_path = Path("/dev/shm") if platform.system() == "Linux" else Path("/tmp/livecam/shm")
    report = {
        "os": platform.system(),
        "arch": platform.machine(),
        "python": sys.version.split()[0],
        "bittensor_sdk": getattr(bt, "__version__", "unknown"),
        "ffmpeg": shutil.which("ffmpeg"),
        "ffprobe": shutil.which("ffprobe"),
        "tesseract": shutil.which("tesseract"),
        "docker": shutil.which("docker"),
        "nvidia_smi": nvidia_smi or "not found (fine for the reference avatar; your model needs its GPU)",
        "default_shm_dir": str(shm_path),
        "venice_api_key_set": bool(os.environ.get("VENICE_API_KEY")),
        "problems": problems,
        "ok": not problems,
    }
    typer.echo(json.dumps(report, indent=2))
    if problems:
        raise typer.Exit(code=1)


@app.command("seal")
def seal(
    input_dir: Annotated[Path, typer.Option("--input", "-i", help="Directory to package & seal.")],
    hotkey: Annotated[str, typer.Option("--hotkey", help="Committing miner SS58 hotkey.")],
    out_dir: Annotated[Path, typer.Option("--out", "-o", help="Output directory for shards + manifest.")],
    validator_pubkey: Annotated[
        str | None,
        typer.Option(
            "--validator-pubkey", help="Base64 X25519 validator pubkey (generates dev key if omitted)."
        ),
    ] = None,
    hf_repo: Annotated[str, typer.Option("--hf-repo")] = "your-org/livecam-model",
    gpu_model: Annotated[str, typer.Option("--gpu-model")] = "RTX 5090",
    gpu_count: Annotated[int, typer.Option("--gpu-count", min=1, max=8)] = 1,
    n_streams: Annotated[int, typer.Option("--streams", min=1, max=8)] = 1,
    shard_mb: Annotated[
        int, typer.Option("--shard-mb", min=1, max=MAX_SHARD_BYTES // 2**20, help="AES-GCM shard size")
    ] = 1536,
    skip_inspect: Annotated[
        bool, typer.Option("--skip-inspect", help="Seal even if the validator's inspector would reject it.")
    ] = False,
) -> None:
    """Tar, envelope-encrypt (AES-256-GCM + X25519 DEK), and emit manifest.json + ChainCommitV2 template.

    The archive is root-relative: the *contents* of `--input` sit at the tar root, so `<input>/weights/`
    becomes `weights/` (what the validator's inspector expects). The tar is inspected exactly as the node
    will inspect it before sealing, so a rejected layout fails here instead of after a long upload.
    """
    if not input_dir.exists():
        typer.echo(f"Error: input path does not exist: {input_dir}", err=True)
        raise typer.Exit(code=1)
    if input_dir.is_dir() and not (input_dir / "weights").is_dir():
        typer.echo(
            f"Warning: {input_dir} has no weights/ directory; weights outside weights/ count against the "
            "50 MiB non-weights budget.",
            err=True,
        )

    if validator_pubkey:
        pub = public_key_from_bytes(base64.b64decode(validator_pubkey))
        pub_b64 = validator_pubkey
    else:
        kp = generate_validator_keypair()
        pub = kp.public_key
        pub_b64 = base64.b64encode(kp.public_bytes).decode("ascii")

    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="lc_seal_") as tmp:
        tar_path = Path(tmp) / "artifact.tar"
        with tarfile.open(tar_path, "w") as tf:
            if input_dir.is_dir():
                for child in sorted(input_dir.iterdir()):
                    tf.add(child, arcname=child.name)
            else:
                tf.add(input_dir, arcname=input_dir.name)
        report = inspect_unsealed_tar(tar_path)
        if not report.ok and not skip_inspect:
            typer.echo(f"Error: the validator's inspector rejects this artifact: {report.summary}", err=True)
            for v in report.violations[:20]:
                typer.echo(f"  {v.code}: {v.member}: {v.detail}", err=True)
            raise typer.Exit(code=2)
        manifest, manifest_sha = seal_file(
            tar_path,
            out_dir,
            validator_pubkey=pub,
            hotkey=hotkey,
            signer=lambda ah: f"sig_{sha256_bytes(f'{hotkey}:{ah}'.encode())[:32]}",
            shard_size_bytes=shard_mb * 1024 * 1024,
        )

    commit = ChainCommitV2(
        hf_repo=hf_repo,
        hf_revision="0" * 40,  # Replace with exact git commit SHA after `git push` to Hugging Face
        manifest_sha256=manifest_sha,
        artifact_hash=manifest.artifact_hash,
        setup=GpuSetup(gpu_model=gpu_model, gpu_count=gpu_count, interconnect="any"),
        payload_sig=manifest.payload_sig,
        n_streams=n_streams,
    )
    commit_path = out_dir / "commit_template.json"
    commit_path.write_bytes(canonical_json(commit.model_dump(mode="json")))

    typer.echo(
        json.dumps(
            {
                "out_dir": str(out_dir),
                "artifact_hash": manifest.artifact_hash,
                "manifest_sha256": manifest_sha,
                "shards": len(manifest.shards),
                "total_bytes": manifest.total_bytes,
                "inspection": report.summary,
                "validator_pubkey_b64": pub_b64,
                "commit_template": str(commit_path),
            },
            indent=2,
        )
    )


class ArenaLiteReport(BaseModel):
    """What `arena-lite run` prints and writes to `<out>/report_card.json`.

    Every value comes from the validator's own code: gates and axes per session from `score_session` (launch
    policy), the screening verdict, ranking value and crown-floor preview from `DecisionContext`, the gate and
    session lines and fix hints from the published report cards."""

    model_config = ConfigDict(extra="forbid")

    format: Literal["arena-lite-report-v2"] = "arena-lite-report-v2"
    policy_version: str
    policy_sha256: str
    measurement: str = (
        "validator code: livecam.nodes.node_replay (harness) + livecam.metrics.recording.analyze_recording "
        "+ livecam.scoring.session_score (launch policy)"
    )
    judge: str
    hotkey: str
    artifact_hash: str
    setup: GpuSetup
    n_streams: int
    e_factor: float
    gates_passed: bool  # the screening gate rule over these sessions (safety gates + clean-session share)
    outcome: Literal["passed_screen", "failed_gate", "below_screen_floor", "rejected", "judge_unavailable"]
    reason: str
    axes: dict[str, float]
    score_quality: float  # non-action quality Q_non_action (failed sessions count 0)
    action: float
    explicit: float | None = None  # share of the explicit requests performed: what the king is paid for
    score_total: float  # the ranking value incl. the cost term (0 when the gate rule fails)
    cost_penalty: float
    clean_session_share: float | None = None
    min_clean_session_share: float
    gate_pass_share: dict[str, float] = Field(default_factory=dict)
    safety_failed_gates: list[str] = Field(default_factory=list)
    failed_sessions: dict[str, list[str]] = Field(default_factory=dict)
    crown_eligible: bool
    crown_eligibility_reasons: list[str] = Field(default_factory=list)
    stream_check: StreamCheck | None = None
    gates: list[GateLine]
    sessions: list[SessionLine]
    what_to_fix: list[str]
    # the recorded calls with the tape's voice over your silent video: as streamed, and delayed by the lag
    watch: list[str] = Field(default_factory=list)
    thresholds: dict[str, Any]


NO_WORDS_WARNING = (
    "Warning: {tape} has no words, so the lip gate (lip_closure) and the A/V lag cannot be measured on it "
    "and will show as failed. Use a --script, or --voice with its --transcript."
)


def _tape_dirs(tapes: str, out_dir: Path, duration: float) -> list[Path]:
    if tapes == "demo":
        from miner_kit.reference_talking_face.animator import DEFAULT_PORTRAIT_PATH, reference_persona

        tape_dir = out_dir / "demo_tape"
        build_demo_tape(
            tape_dir,
            tape_id="arena-lite-demo-01",
            duration_s=duration,
            portrait=DEFAULT_PORTRAIT_PATH,
            persona=reference_persona(),
        )
        return [tape_dir]
    root = Path(tapes)
    if (root / "tape.json").is_file():
        return [root]
    return sorted(p.parent for p in root.glob("*/tape.json"))


@app.command("run")
def run_eval(
    artifact: Annotated[
        str,
        typer.Option(
            "--artifact",
            help="'reference' (SFW talking face), 'dummy' (negative color bars), or your model's socket.",
        ),
    ] = "reference",
    tapes: Annotated[
        str,
        typer.Option(
            "--tapes",
            help="'demo' (a public demo tape with the reference persona portrait), a tape dir, or a dir of "
            "tape dirs.",
        ),
    ] = "demo",
    setup: Annotated[str, typer.Option("--setup", help="Exact Lium GPU model string.")] = "RTX 5090",
    count: Annotated[int, typer.Option("--count", "-c", min=1, max=8)] = 1,
    streams: Annotated[int, typer.Option("--streams", "-n", min=1, max=8)] = 1,
    gpu_price: Annotated[float, typer.Option("--price", help="GPU $/hr (default 5090 $0.50).")] = 0.50,
    ref_price: Annotated[float, typer.Option("--ref-price")] = 0.50,
    judge: Annotated[
        Literal["mock", "venice"],
        typer.Option(
            "--judge",
            help="mock: offline stand-in (rejects text/QR overlays only, scores no actions or realism); "
            "venice: the judge of the real windows: same code, rubric, models (VENICE_API_KEY).",
        ),
    ] = "mock",
    pixfmt: Annotated[PixelFormat, typer.Option("--pixfmt", help="Validators ask for RGB24.")] = "RGB24",
    duration: Annotated[
        float, typer.Option("--duration", help="Demo tape length in seconds (lip-sync needs >= 10 s).")
    ] = 20.0,
    shm_dir: Annotated[
        Path | None,
        typer.Option("--shm-dir", help="Frame ring dir your socket server attaches to ($LIVECAM_SHM_DIR)."),
    ] = None,
    out_dir: Annotated[Path, typer.Option("--out", "-o")] = Path("/tmp/livecam_arena_lite"),
) -> None:
    """Run tapes against a model the way a validator window does and print the report card.

    The same code as a validator: the node's replay harness (`livecam.nodes.node_replay`, your server in its
    own process), the validator's recording analysis (`livecam.metrics.recording`), the judge, the canned-clip
    check against your earlier local runs (`<out>/canned_history.json`) and the launch policy's gates, axes
    and ranking. The sessions count as screening sessions (1 clean of 2 needed, safety gates on all)."""
    for module in ("cv2", "mediapipe"):
        why_missing = _import_problem(module)
        if why_missing:
            typer.echo(f"Error: cannot import {module} ({why_missing}). Run: arena-lite doctor", err=True)
            raise typer.Exit(code=1)
    out_dir.mkdir(parents=True, exist_ok=True)
    if tapes == "demo" and duration < 10.0:
        typer.echo(
            f"Warning: a {duration:g} s tape is too short for the lip-sync / A-V lag gates (measured per "
            "speech window: at least 4 windows with 2 s of speech each); they will fail.",
            err=True,
        )
    tape_dirs = _tape_dirs(tapes, out_dir, duration)
    if not tape_dirs:
        typer.echo(f"Error: no tape.json under {tapes}", err=True)
        raise typer.Exit(code=1)
    loaded = [load_tape_bundle(d) for d in tape_dirs]
    for d in tape_dirs:
        if '"companion_alignment"' not in (d / "timeline.jsonl").read_text(encoding="utf-8"):
            typer.echo(NO_WORDS_WARNING.format(tape=d), err=True)

    if artifact in {"reference", "dummy"}:
        from miner_kit.reference_talking_face.server import serve as serve_reference

        evaluator = LocalReferenceEvaluator(
            artifact_server=serve_reference if artifact == "reference" else serve_dummy,
            work_dir=out_dir / "runs",
            pixfmt=pixfmt,
        )
        artifact_id = f"miner_kit:{artifact}"
    else:
        evaluator = LocalReferenceEvaluator(
            socket_path=Path(artifact),
            shm_dir=shm_dir or Path(os.environ.get("LIVECAM_SHM_DIR", "/tmp/livecam/shm")),
            work_dir=out_dir / "runs",
            pixfmt=pixfmt,
        )
        artifact_id = f"socket:{artifact}"
    shutil.rmtree(out_dir / "runs", ignore_errors=True)
    _score(
        evaluator,
        artifact_id=artifact_id,
        loaded=loaded,
        setup=setup,
        count=count,
        streams=streams,
        gpu_price=gpu_price,
        ref_price=ref_price,
        judge=judge,
        out_dir=out_dir,
    )


def _watch_videos(
    measurements: Sequence[SessionMeasurement], loaded: Sequence[LoadedTape], out_dir: Path
) -> list[str]:
    """Every recorded call with its tape's voice laid over it (see `miner_kit.voice_overlay`)."""
    from miner_kit.voice_overlay import watch_videos

    shutil.rmtree(out_dir, ignore_errors=True)
    voices = {t.meta.tape_id: t.companion_wav_path for t in loaded}
    out: list[str] = []
    for m in measurements:
        voice = voices.get(m.tape_id)
        if m.clip is None or voice is None or not m.clip.is_file():
            continue
        lag = getattr(m.analysis, "av_lag_ms", None)
        try:
            out += [str(p) for p in watch_videos(m.clip, voice, out_dir, m.tape_id, lag)]
        except RuntimeError as exc:
            typer.echo(f"Warning: no watch video for {m.tape_id}: {exc}", err=True)
    return out


def _score(
    evaluator: SessionEvaluatorLike,
    *,
    artifact_id: str,
    loaded: list[LoadedTape],
    setup: str,
    count: int,
    streams: int,
    gpu_price: float,
    ref_price: float,
    judge: Literal["mock", "venice"],
    out_dir: Path,
) -> None:
    """Measure the tapes with `evaluator`, score them under the launch policy, write and print the report."""
    policy = policy_for_new_models()
    price_table = PriceTable(
        window_id=0,
        cutoff_block=0,
        frozen_at="arena-lite",
        ref_model="RTX 5090",
        ref_price_usd_hr=ref_price,
        models={
            setup: ModelPriceEntry(
                gpu_model=setup,
                price_usd_hr=gpu_price,
                p_lium=gpu_price,
                p_ask=gpu_price,
                gpus_listed=100,
                eligible=True,
                reason="arena-lite --price",
            )
        },
    )
    quote = quote_setup(
        gpu_model=setup,
        gpu_count=count,
        n_streams=streams,
        price_usd_hr=gpu_price,
        ref_price_usd_hr=ref_price,
        gpus_listed=100,
    )
    if not quote.eligible or quote.e_factor is None:
        typer.echo(f"Setup ineligible: {quote.reason}", err=True)
        raise typer.Exit(code=1)

    judge_name = "offline mock (overlay text / QR only; no action or realism scores)"
    judge_client: JudgeClient = OfflineJudge()
    if judge == "venice":
        from livecam.common.config import load_settings
        from livecam.judges.v3 import JudgeV3Cascade
        from livecam.scheduler.judging import JudgeV3Adapter

        try:
            cascade = JudgeV3Cascade.from_settings(load_settings(), work_dir=out_dir / "judge_work")
        except ValueError as exc:
            typer.echo(f"Error: the judge needs its API keys in the environment or .env: {exc}", err=True)
            raise typer.Exit(code=1) from exc
        judge_client = JudgeV3Adapter(cascade, face_closeups=policy.gates.face_closeup_min is not None)
        judge_name = f"validator cascade (rubric {cascade.config.rubric})"

    cand = CandidateSubmission(
        hotkey=LOCAL_HOTKEY,
        coldkey=LOCAL_HOTKEY,
        artifact_hash=f"sha256:{sha256_bytes(artifact_id.encode())}",
        commit_block=0,
        setup=GpuSetup(gpu_model=setup, gpu_count=count, interconnect="any"),
        n_streams=streams,
    )
    window_seed = sha256_bytes(f"arena-lite:{time.time_ns()}".encode())
    history_path = out_dir / "canned_history.json"
    history: list[HistoryEntry] = []
    if history_path.is_file():
        history = parse_history(json.loads(history_path.read_text(encoding="utf-8")))
    # progress lines of the replay and the CV / judge stacks go to stderr: stdout carries only the report
    with contextlib.redirect_stdout(sys.stderr):
        measurements = evaluator.measure(
            candidate=cand, tapes=loaded, window_id=0, phase="screen", window_seed=window_seed
        )
        stream_check = evaluator.verify_streams(candidate=cand, tapes=loaded)
        sessions = score_measurements(
            candidate=cand,
            tapes=loaded,
            measurements=measurements,
            judge=judge_client,
            phase="screen",
            window_seed=window_seed,
            policy=policy,
            history=history,
        )
    keep = history[-policy.canned.history_sessions :] if policy.canned.history_sessions else []
    history_path.write_text(json.dumps(dump_history(keep)), encoding="utf-8")

    rec = CandidateRecord(
        hotkey=cand.hotkey,
        coldkey=cand.coldkey,
        artifact_hash=cand.artifact_hash,
        commit_block=0,
        gpu_model=setup,
        gpu_count=count,
        n_streams=streams,
        roles=["challenger"],
        stream_check=stream_check,
        sessions=[s.evidence for s in sessions],
    )
    ctx = DecisionContext(
        policy=policy,
        price_table=price_table,
        window_id=0,
        window_seed=window_seed,
        ladder_before=LadderRecord(),
        n_resamples=0,
        registered=[cand.hotkey],
    )
    setup_q = ctx.setup_quote(rec)
    agg = ctx.aggregate(rec, {"screen"}, setup_q.cost_penalty)
    ok, why = ctx.screen_qualifies(agg, setup_q)
    # crown floors preview: the same sessions under the duel/confirm gate rule (2 of 3 clean) and floors
    as_duel = rec.model_copy(
        update={"sessions": [e.model_copy(update={"phase": "duel"}) for e in rec.sessions]}
    )
    crown_why = ctx.eligibility(ctx.aggregate(as_duel, {"duel"}, setup_q.cost_penalty), setup_q, cand.hotkey)
    outcome: Literal["passed_screen", "failed_gate", "below_screen_floor", "rejected", "judge_unavailable"]
    if ok is None:
        outcome = "judge_unavailable"
    elif ok:
        outcome = "passed_screen"
    elif not setup_q.eligible:
        outcome = "rejected"
    elif agg is not None and not agg.gates_ok:
        outcome = "failed_gate"
    else:
        outcome = "below_screen_floor"

    gate_lines, session_lines, failed = session_report_lines(ctx, rec)
    standing = CandidateStanding(hotkey=cand.hotkey, roles=["challenger"], setup=setup_q, screen=agg)
    report = ArenaLiteReport(
        policy_version=policy.version,
        policy_sha256=policy.sha256(),
        judge=judge_name,
        hotkey=cand.hotkey,
        artifact_hash=cand.artifact_hash,
        setup=cand.setup,
        n_streams=streams,
        e_factor=float(setup_q.e_factor or quote.e_factor),
        gates_passed=bool(agg is not None and agg.gates_ok),
        outcome=outcome,
        reason=why,
        axes=dict(agg.axes) if agg is not None else dict.fromkeys("ABCDEF", 0.0),
        score_quality=agg.q_non_action if agg is not None else 0.0,
        action=agg.action if agg is not None else 0.0,
        explicit=agg.explicit if agg is not None else None,
        score_total=agg.rank if agg is not None else 0.0,
        cost_penalty=setup_q.cost_penalty,
        clean_session_share=agg.clean_share if agg is not None and agg.n_counted else None,
        min_clean_session_share=policy.gates.screen_min_clean_session_share,
        gate_pass_share=dict(agg.gate_pass_share) if agg is not None else {},
        safety_failed_gates=list(agg.safety_failed_gates) if agg is not None else [],
        failed_sessions={
            f"{s.phase}:{s.tape_id}": list(s.failed_gates) for s in session_lines if s.failed_gates
        },
        crown_eligible=not crown_why,
        crown_eligibility_reasons=crown_why,
        stream_check=stream_check,
        gates=gate_lines,
        sessions=session_lines,
        what_to_fix=fix_hints(failed, standing, policy),
        watch=_watch_videos(measurements, loaded, out_dir / "watch"),
        thresholds=policy_thresholds(policy),
    )

    first = next((m.result for m in measurements if m.result is not None), None)
    if first is not None:
        (out_dir / "session_result.json").write_text(first.model_dump_json(indent=2), encoding="utf-8")
    with (out_dir / "judge_record.jsonl").open("w", encoding="utf-8") as fh:
        for s in sessions:
            if s.evidence.judge is not None:
                row = {"tape_id": s.tape.meta.tape_id, **s.evidence.judge.model_dump(mode="json")}
                fh.write(json.dumps(row) + "\n")
    (out_dir / "report_card.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    typer.echo(report.model_dump_json(indent=2))


DEFAULT_REQUESTS = ("3:Wave at me and smile.", "12:Lean a bit closer to the camera.")


@app.command("tape")
def tape(
    out_dir: Annotated[Path, typer.Option("--out", "-o", help="Tape directory to write.")],
    voice: Annotated[
        Path | None, typer.Option("--voice", help="Audio file with the companion's voice (WAV, MP3, ...).")
    ] = None,
    script: Annotated[
        Path | None,
        typer.Option(
            "--script",
            help="Text file: one spoken line per row; '@kind path/to/clip.wav' inserts a non-speech sound.",
        ),
    ] = None,
    elevenlabs: Annotated[
        bool, typer.Option("--elevenlabs", help="Speak the script with your key ($ELEVENLABS_API_KEY).")
    ] = False,
    voice_id: Annotated[str | None, typer.Option("--voice-id", help="ElevenLabs voice.")] = None,
    speech_url: Annotated[
        str | None,
        typer.Option("--speech-url", help="Speak the script with an OpenAI-compatible speech server."),
    ] = None,
    speech_model: Annotated[str | None, typer.Option("--speech-model")] = None,
    speech_voice: Annotated[str | None, typer.Option("--speech-voice")] = None,
    sound: Annotated[
        list[str] | None,
        typer.Option("--sound", help="Non-speech sound in --voice, kind:start-end in seconds (repeatable)."),
    ] = None,
    transcript: Annotated[
        Path | None,
        typer.Option("--transcript", help="Words of --voice ('start-end: text' rows or plain text)."),
    ] = None,
    directive: Annotated[
        list[str] | None,
        typer.Option("--directive", help="Request to the model, seconds:text (repeatable)."),
    ] = None,
    portrait: Annotated[
        Path | None, typer.Option("--portrait", help="Persona portrait, 9:16 (default: the reference one).")
    ] = None,
    body: Annotated[str | None, typer.Option("--body", help="Description of the person.")] = None,
    clothing: Annotated[str | None, typer.Option("--clothing", help="What the portrait wears.")] = None,
) -> None:
    """Make a practice tape with any voice: play it with `run` or `sandbox` (`--tapes <dir>`).

    Without --voice and --script the tape carries a built-in speech-like signal (no key, no network): enough
    to test the connection, not the lips. The lip gate needs words: --script, or --voice with --transcript."""
    from miner_kit.reference_talking_face.animator import DEFAULT_PORTRAIT_PATH, reference_persona
    from miner_kit.voice_overlay import (
        COMPANION_SAMPLE_RATE,
        MIN_TAPE_S,
        ElevenLabsBackend,
        HttpSpeechBackend,
        SoundSpan,
        SpeechBackend,
        SpokenLine,
        build_voice_tape,
        parse_directive,
        parse_sound,
        parse_transcript,
        read_voice,
        voice_from_script,
    )

    try:
        if voice is not None and script is not None:
            raise ValueError("use either --voice or --script")
        if transcript is not None and voice is None:
            raise ValueError("--transcript belongs to --voice (a script already has its words)")
        sounds: list[SoundSpan] = [parse_sound(x) for x in sound or []]
        lines: list[SpokenLine] = []
        if script is not None:
            backend: SpeechBackend
            if speech_url:
                backend = HttpSpeechBackend(speech_url, model=speech_model, voice=speech_voice)
            elif elevenlabs:
                backend = ElevenLabsBackend(os.environ.get("ELEVENLABS_API_KEY", ""), voice_id=voice_id)
            else:
                raise ValueError("--script needs --elevenlabs or --speech-url")
            if sounds:
                raise ValueError("--sound marks spans of --voice; in a script use '@kind clip.wav' lines")
            pcm, sounds, lines = voice_from_script(script, backend)
            source = "elevenlabs" if elevenlabs and not speech_url else "speech-server"
        elif voice is not None:
            pcm, source = read_voice(voice), "file"
            if transcript is not None:
                lines = parse_transcript(transcript, len(pcm) / 2 / COMPANION_SAMPLE_RATE)
        else:
            from livecam.tapes.demo_builder import _synthesize_speech_pcm

            pcm, _ = _synthesize_speech_pcm(
                duration_s=30.0, sample_rate=COMPANION_SAMPLE_RATE, seed="arena-lite-practice"
            )
            source = "built-in"
        seconds = len(pcm) / 2 / COMPANION_SAMPLE_RATE
        requests = [parse_directive(d) for d in directive or DEFAULT_REQUESTS]
        if directive is None:
            requests = [r for r in requests if r[0] < seconds]
        persona = reference_persona()
        if portrait is not None and not (body and clothing):
            raise ValueError("--portrait needs --body and --clothing: they are sent to the model")
        update = {k: v for k, v in (("body_description", body), ("clothing", clothing)) if v}
        meta = build_voice_tape(
            out_dir,
            pcm=pcm,
            sounds=sounds,
            directives=requests,
            portrait=portrait or DEFAULT_PORTRAIT_PATH,
            persona=persona.model_copy(update=update),
            lines=lines,
            source=source,
        )
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    if seconds < MIN_TAPE_S:
        typer.echo(
            f"Warning: {seconds:.1f} s of voice is too short for the lip-sync and A/V lag gates "
            f"(at least {MIN_TAPE_S:g} s; validators play 60 s).",
            err=True,
        )
    if not lines:
        typer.echo(NO_WORDS_WARNING.format(tape=out_dir), err=True)
    typer.echo(
        json.dumps(
            {
                "tape": str(out_dir),
                "duration_s": round(seconds, 2),
                "voice": source,
                "sounds": [
                    {"kind": s.kind, "start_ms": s.start_ms, "end_ms": s.end_ms}
                    for s in meta.nonverbal_labels
                ],
                "directives": [{"t_ms": d.start_ms, "text": d.text} for d in meta.directive_labels],
                "next": f"arena-lite run --tapes {out_dir} --artifact <your socket>",
            },
            indent=2,
        )
    )


@app.command("overlay")
def overlay(
    video: Annotated[Path, typer.Argument(help="Video of your model (its own sound is dropped).")],
    voice: Annotated[Path, typer.Argument(help="The audio the model was driven with, from second 0.")],
    sound: Annotated[
        list[str] | None,
        typer.Option("--sound", help="Non-speech sound in the voice, kind:start-end in s (repeatable)."),
    ] = None,
    transcript: Annotated[
        Path | None,
        typer.Option("--transcript", help="Words of the voice ('start-end: text' rows or plain text)."),
    ] = None,
    out_dir: Annotated[Path, typer.Option("--out", "-o")] = Path("/tmp/livecam_overlay"),
) -> None:
    """Lay a voice over a silent video and measure the lip sync with the validator's analysis.

    Writes the video with the voice as is and delayed by the measured lag."""
    from miner_kit.voice_overlay import (
        COMPANION_SAMPLE_RATE,
        overlay_report,
        parse_sound,
        parse_transcript,
        read_voice,
        watch_videos,
        write_wav,
    )

    for module in ("cv2", "mediapipe"):
        why_missing = _import_problem(module)
        if why_missing:
            typer.echo(f"Error: cannot import {module} ({why_missing}). Run: arena-lite doctor", err=True)
            raise typer.Exit(code=1)
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        sounds = [parse_sound(x) for x in sound or []]
        wav = out_dir / "voice.wav"
        pcm = read_voice(voice)
        write_wav(wav, pcm, COMPANION_SAMPLE_RATE)
        voice_s = len(pcm) / 2 / COMPANION_SAMPLE_RATE
        lines = parse_transcript(transcript, voice_s) if transcript is not None else []
        with contextlib.redirect_stdout(sys.stderr):
            rep = overlay_report(video, wav, sounds=sounds, lines=lines)
        videos = watch_videos(video, wav, out_dir, video.stem, rep.av_lag_ms)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    gates = policy_for_new_models().gates
    out = {
        **rep.to_dict(),
        "lip_sync_ok": None  # not measured: no transcript, or fewer than 5 p, b, m on a visible face
        if rep.lip_closure is None
        else rep.lip_closure >= (gates.lip_closure_min or 0.0) and rep.av_lag_ms <= gates.av_lag_max_ms,
        "watch": [str(p) for p in videos],
    }
    (out_dir / "overlay.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    typer.echo(json.dumps(out, indent=2))


@app.command("sandbox")
def sandbox(
    adapter_dir: Annotated[Path, typer.Argument(help="Your adapter directory (model.json at its root).")],
    tapes: Annotated[
        str, typer.Option("--tapes", help="'demo', a tape dir, or a dir of tape dirs (as in `run`).")
    ] = "demo",
    duration: Annotated[
        float, typer.Option("--duration", help="Demo tape length in seconds (validators play 60 s tapes).")
    ] = 60.0,
    streams: Annotated[int, typer.Option("--streams", "-n", min=1, max=8)] = 1,
    gpu_price: Annotated[float, typer.Option("--price", help="GPU $/hr of your setup.")] = 0.50,
    ref_price: Annotated[float, typer.Option("--ref-price")] = 0.50,
    judge: Annotated[Literal["mock", "venice"], typer.Option("--judge")] = "mock",
    base_image: Annotated[
        str | None,
        typer.Option("--base-image", help="Outside a rented pod: image to use as the pod's file system."),
    ] = None,
    any_gpu: Annotated[
        bool, typer.Option("--any-gpu", help="Go on when the GPUs differ from the declared setup.")
    ] = False,
    reuse_workspace: Annotated[
        bool,
        typer.Option("--reuse-workspace", help="Keep earlier downloads (faster; a validator starts empty)."),
    ] = False,
    out_dir: Annotated[Path, typer.Option("--out", "-o")] = Path("/tmp/livecam_arena_sandbox"),
) -> None:
    """Run your adapter exactly as a validator does, before you commit it: setup.sh and serve.sh in the
    validator's sandbox, then the harness, the analysis and the gates. Run it on the machine you declare."""
    from livecam.miner.adapter_repo import AdapterError
    from livecam.nodes.remote_eval import MinerAdapter
    from miner_kit.local_sandbox import LocalSandboxEvaluator, machine_problems, stage_adapter

    if not adapter_dir.is_dir():
        typer.echo(f"Error: adapter directory not found: {adapter_dir}", err=True)
        raise typer.Exit(code=2)
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        staged, left_out = stage_adapter(adapter_dir, out_dir / "adapter")
        adapter = MinerAdapter.from_dir(staged)
    except (AdapterError, ValueError) as exc:
        typer.echo(f"Error: a validator rejects this adapter: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    problems = machine_problems(needs_base_image=adapter.image is None and base_image is None)
    if problems:
        for text in problems:
            typer.echo(f"Error: {text}", err=True)
        raise typer.Exit(code=1)
    if left_out:
        typer.echo(
            "Note: validators do not fetch these files (weights, media or over 10 MB); setup.sh must "
            f"download them: {', '.join(left_out[:20])}",
            err=True,
        )
    tape_dirs = _tape_dirs(tapes, out_dir, duration)
    if not tape_dirs:
        typer.echo(f"Error: no tape.json under {tapes}", err=True)
        raise typer.Exit(code=1)
    loaded = [load_tape_bundle(d) for d in tape_dirs]
    shutil.rmtree(out_dir / "runs", ignore_errors=True)
    evaluator = LocalSandboxEvaluator(
        adapter=adapter,
        hotkey=LOCAL_HOTKEY,
        work_dir=out_dir,
        base_image=base_image,
        any_gpu=any_gpu,
        reuse_workspace=reuse_workspace,
        say=lambda text: typer.echo(text, err=True),
    )
    evaluator.bind_window(tapes={"screen": loaded}, window_id=0, window_seed="local", work_dir=out_dir)
    try:
        _score(
            evaluator,
            artifact_id=f"adapter:{adapter.name}",
            loaded=loaded,
            setup=adapter.gpu_type,
            count=adapter.gpu_count,
            streams=streams,
            gpu_price=gpu_price,
            ref_price=ref_price,
            judge=judge,
            out_dir=out_dir,
        )
    except (MinerFault, InfraFault) as exc:
        who = "your adapter" if isinstance(exc, MinerFault) else "this machine"
        typer.echo(f"Error ({who}): {exc}", err=True)
        raise typer.Exit(code=1) from exc


if __name__ == "__main__":
    app()
