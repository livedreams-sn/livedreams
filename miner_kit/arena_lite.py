"""WP11 arena-lite: open-source miner CLI for local diagnostics, sealing, and evaluation.

`arena-lite run` measures and scores sessions with the validator's own code (`livecam.scheduler.local_eval`):
the node replay harness, the production recording analysis and the launch policy's gates and ranking."""

from __future__ import annotations

import base64
import contextlib
import json
import os
import platform
import shutil
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Annotated, Any, Literal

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
from livecam.pricing.formula import quote_setup
from livecam.publish.report_cards import (
    GateLine,
    SessionLine,
    fix_hints,
    policy_thresholds,
    session_report_lines,
)
from livecam.scheduler.evaluation import JudgeClient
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
from livecam.scoring.policy import LAUNCH_POLICY
from livecam.tapes.demo_builder import build_demo_tape, load_tape_bundle
from miner_kit.dummy_artifact.server import serve as serve_dummy
from miner_kit.reference_talking_face.animator import DEFAULT_PORTRAIT_PATH, reference_persona
from miner_kit.reference_talking_face.server import serve as serve_reference

app = typer.Typer(
    name="arena-lite",
    help="LiveCam Miner Toolkit: check environment, seal artifacts, and run local evaluation.",
    no_args_is_help=True,
)


@app.command("doctor")
def doctor() -> None:
    """Check local environment readiness (Python, Bittensor v11, ffmpeg, Docker, GPU, shm)."""
    import bittensor as bt

    gpu_info = "none (CPU mode — fine for dummy/contract tests; RTX 5090 recommended for models)"
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        gpu_info = f"nvidia-smi found at {nvidia_smi}"

    shm_path = Path("/dev/shm") if platform.system() == "Linux" else Path("/tmp/livecam/shm")
    report = {
        "os": platform.system(),
        "arch": platform.machine(),
        "python": sys.version.split()[0],
        "bittensor_sdk": getattr(bt, "__version__", "unknown"),
        "ffmpeg": shutil.which("ffmpeg"),
        "ffprobe": shutil.which("ffprobe"),
        "docker": shutil.which("docker"),
        "gpu": gpu_info,
        "default_shm_dir": str(shm_path),
        "venice_api_key_set": bool(os.environ.get("VENICE_API_KEY")),
        "ok": sys.version_info >= (3, 12) and shutil.which("ffmpeg") is not None,
    }
    typer.echo(json.dumps(report, indent=2))
    if not report["ok"]:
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
    thresholds: dict[str, Any]


def _tape_dirs(tapes: str, out_dir: Path, duration: float) -> list[Path]:
    if tapes == "demo":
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
            "venice: the validator's v3 judge cascade (API keys in .env).",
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

    policy = LAUNCH_POLICY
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
            typer.echo(f"Error: the v3 judge needs its API keys in the environment or .env: {exc}", err=True)
            raise typer.Exit(code=1) from exc
        judge_client = JudgeV3Adapter(cascade)
        judge_name = "validator v3 cascade"

    if artifact in {"reference", "dummy"}:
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
    cand = CandidateSubmission(
        hotkey="local-arena-lite",
        coldkey="local-arena-lite",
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


if __name__ == "__main__":
    app()
