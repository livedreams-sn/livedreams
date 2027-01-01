"""Root CLI entrypoint for LiveCam subnet tools (`livecam --help`)."""

from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path
from typing import Annotated, Any, Literal

import typer

from livecam.common.config import load_settings
from livecam.common.ids import FIRST_WINDOW_BLOCK, WINDOW_BLOCKS
from livecam.common.schemas import PixelFormat
from livecam.obs.catalog import write_events_catalog
from livecam.obs.logger import ObsLogger
from livecam.pricing.archiver import archive_lium_snapshot
from livecam.pricing.formula import quote_setup
from livecam.storage.store import make_object_store

app = typer.Typer(
    name="livecam",
    help="LiveCam Bittensor subnet CLI (pricing oracle, chain watcher, harness, observability).",
    no_args_is_help=True,
)
pricing_app = typer.Typer(help="WP15 Lium price archiver and cost multiplier E.")
obs_app = typer.Typer(help="WP16 observability tools and event catalog.")
harness_app = typer.Typer(help="WP3 replay harness and smoke checks.")
chain_app = typer.Typer(help="WP1 Bittensor v11 chain watcher and indexer.")
nodes_app = typer.Typer(help="WP5 Lium GPU node orchestration and hardware checks.")
keys_app = typer.Typer(help="WP2 validator X25519 sealing key management.")
tapes_app = typer.Typer(help="WP4 private window tape factory (procedural personas, Venice, ElevenLabs).")
window_app = typer.Typer(help="WP9/WP10 end-to-end evaluation window orchestrator.")

app.add_typer(pricing_app, name="pricing")
app.add_typer(obs_app, name="obs")
app.add_typer(harness_app, name="harness")
app.add_typer(chain_app, name="chain")
app.add_typer(nodes_app, name="nodes")
app.add_typer(keys_app, name="keys")
app.add_typer(tapes_app, name="tapes")
app.add_typer(window_app, name="window")


def _register_subapps() -> None:
    from livecam.chain.weights_cmd import weights_app
    from livecam.miner.cli import miner_app
    from livecam.nodes.reaper import guard_app
    from livecam.validator.cli import validator_app

    app.add_typer(weights_app, name="weights")
    app.add_typer(validator_app, name="validator")
    app.add_typer(miner_app, name="miner")
    nodes_app.add_typer(guard_app, name="guard")


_register_subapps()


@obs_app.command("generate-catalog")
def obs_generate_catalog(
    output: Annotated[Path, typer.Option("--output", "-o")] = Path("docs/obs/events.md"),
) -> None:
    """Regenerate docs/obs/events.md from livecam/obs/schema.py."""
    written = write_events_catalog(output)
    typer.echo(f"Wrote event catalog to {written}")


@pricing_app.command("archive")
def pricing_archive(
    store_backend: Annotated[
        Literal["local", "r2"] | None,
        typer.Option("--store", help="Override storage backend (local or r2)."),
    ] = None,
) -> None:
    """Fetch public Lium stats & nodes feeds and archive raw JSON + SHA-256 to ObjectStore."""
    settings = load_settings()
    store = make_object_store(settings, bucket_kind="public", backend_override=store_backend)
    logger = ObsLogger(
        log_file=settings.log_dir / "pricing.jsonl",
        known_secrets=settings.secret_values(),
    )
    meta = archive_lium_snapshot(store, logger=logger)
    typer.echo(json.dumps(meta.model_dump(mode="json"), indent=2))


@pricing_app.command("quote")
def pricing_quote(
    gpu_model: Annotated[str, typer.Argument(help="Exact Lium GPU model string, e.g. 'RTX 5090'.")],
    price: Annotated[float, typer.Option("--price", "-p", help="GPU hourly price in USD.")],
    count: Annotated[int, typer.Option("--count", "-c", min=1, max=8)] = 1,
    streams: Annotated[int, typer.Option("--streams", "-n", min=1, max=8)] = 1,
    ref_price: Annotated[float, typer.Option("--ref-price", help="Reference RTX 5090 USD/hr.")] = 0.50,
    gpus_listed: Annotated[int | None, typer.Option("--gpus-listed")] = None,
) -> None:
    """Compute setup eligibility and cost multiplier E per TZ §7.4."""
    q = quote_setup(
        gpu_model=gpu_model,
        gpu_count=count,
        n_streams=streams,
        price_usd_hr=price,
        ref_price_usd_hr=ref_price,
        gpus_listed=gpus_listed,
    )
    typer.echo(json.dumps(q.__dict__, indent=2))


@harness_app.command("smoke")
def harness_smoke(
    duration: Annotated[float, typer.Option("--duration", "-d", help="Replay duration in seconds.")] = 2.0,
    pixfmt: Annotated[PixelFormat, typer.Option("--pixfmt", help="RGB24 or NV12.")] = "RGB24",
) -> None:
    """Run an in-process dummy artifact + WP3 harness smoke test over Unix socket + mmap shm."""
    from livecam.harness.runner import run_replay_session
    from miner_kit.dummy_artifact.server import serve

    async def _run() -> dict[str, object]:
        with tempfile.TemporaryDirectory(dir="/tmp", prefix="lc_") as tmp:
            base = Path(tmp)
            sock = base / "model.sock"
            shm_dir = base / "shm"
            stop = asyncio.Event()
            server_task = asyncio.create_task(serve(socket_path=sock, shm_dir=shm_dir, stop_signal=stop))
            try:
                res = await run_replay_session(
                    socket_path=sock,
                    shm_dir=shm_dir,
                    duration_s=duration,
                    pixfmt=pixfmt,
                )
                return res.model_dump(mode="json")
            finally:
                stop.set()
                await server_task

    result = asyncio.run(_run())
    typer.echo(json.dumps(result, indent=2))


@chain_app.command("watch-once")
def chain_watch_once(
    netuid: Annotated[int | None, typer.Option("--netuid")] = None,
    network: Annotated[str | None, typer.Option("--network")] = None,
    db_path: Annotated[Path | None, typer.Option("--db")] = None,
) -> None:
    """Poll chain commitments once and index block/neurons/commitments into SQLite."""
    from livecam.chain.client import BittensorChainSource
    from livecam.chain.watcher import CommitWatcher
    from livecam.obs.indexer import ChainIndexerStore

    settings = load_settings()
    target_netuid = netuid if netuid is not None else settings.netuid
    target_network = network or settings.chain_endpoint or settings.network
    target_db = db_path or settings.indexer_db

    logger = ObsLogger(
        log_file=settings.log_dir / "chain.jsonl",
        known_secrets=settings.secret_values(),
    )
    with BittensorChainSource(target_network) as source, ChainIndexerStore(target_db) as store:
        watcher = CommitWatcher(source, store, logger=logger)
        summary = watcher.poll_once(target_netuid)
    typer.echo(
        json.dumps(
            {
                "block": summary.block,
                "netuid": summary.netuid,
                "neurons_count": summary.neurons_count,
                "commitments_seen": summary.commitments_seen,
                "accepted_count": len(summary.accepted),
                "rejected_count": summary.rejected_count,
            },
            indent=2,
        )
    )


@chain_app.command("validate-emission")
def chain_validate_emission(
    gamma_netuid: Annotated[int, typer.Option("--gamma-netuid")] = 51,
    gamma_share: Annotated[str, typer.Option("--gamma-share")] = "4%",
) -> None:
    """Validate the LiveCam emission split (live since block 9726101: owner 18 / validator 41 / miner 33 /
    gamma->SN51 4 / burn 4) against Bittensor SDK v11 rules."""
    from livecam.chain.setup import validate_livecam_emission_split

    res = validate_livecam_emission_split(
        gamma_target_netuid=gamma_netuid,
        gamma_share=gamma_share,
    )
    typer.echo(
        json.dumps(
            {
                "valid": res.valid,
                "slot_parts": res.slot_parts,
                "gamma_netuid": res.gamma_netuid,
                "gamma_parts": res.gamma_parts,
                "violations": list(res.violations),
            },
            indent=2,
        )
    )
    if not res.valid:
        raise typer.Exit(code=1)


@keys_app.command("init")
def keys_init(
    out: Annotated[
        Path,
        typer.Option("--out", "-o", help="Path to write validator X25519 private key (0600)."),
    ],
    force: Annotated[bool, typer.Option("--force", help="Overwrite existing key file.")] = False,
) -> None:
    """Generate validator X25519 keypair (writes 0600 private key + base64 .pub file)."""
    import base64
    import os

    from livecam.artifact.crypto import generate_validator_keypair

    pub_path = out.with_suffix(out.suffix + ".pub")
    if out.exists() and not force:
        typer.echo(f"Error: key already exists at {out} (pass --force to overwrite)", err=True)
        raise typer.Exit(code=1)

    kp = generate_validator_keypair()
    out.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(out), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, kp.private_bytes)
    finally:
        os.close(fd)
    os.chmod(out, 0o600)

    pub_b64 = base64.b64encode(kp.public_bytes).decode("ascii")
    pub_path.write_text(pub_b64 + "\n", encoding="utf-8")
    typer.echo(
        json.dumps(
            {
                "private_key_path": str(out),
                "public_key_path": str(pub_path),
                "fingerprint": kp.fingerprint,
                "public_key_b64": pub_b64,
            },
            indent=2,
        )
    )


@nodes_app.command("check-account")
def nodes_check_account() -> None:
    """Verify LIUM_API_KEY and print account balance/status."""
    from livecam.nodes.lium import LiumClient

    settings = load_settings()
    key = settings.lium_api_key.get_secret_value()
    with LiumClient(key) as client:
        info = client.get_account()
    # Print safe summary without echoing any secret fields
    safe = {
        k: v
        for k, v in info.items()
        if not any(tok in k.lower() for tok in ("key", "secret", "token", "password"))
    }
    typer.echo(json.dumps(safe, indent=2, default=str))


@nodes_app.command("list-pods")
def nodes_list_pods() -> None:
    """List currently running Lium GPU pods on the account."""
    from livecam.nodes.lium import LiumClient

    settings = load_settings()
    with LiumClient(settings.lium_api_key.get_secret_value()) as client:
        pods = client.list_pods()
    typer.echo(
        json.dumps(
            [
                {
                    "pod_id": p.pod_id,
                    "name": p.name,
                    "status": p.status,
                    "gpu_type": p.gpu_type,
                    "gpu_count": p.gpu_count,
                    "price_per_gpu_hour": p.price_per_gpu_hour,
                    "country": p.country,
                }
                for p in pods
            ],
            indent=2,
        )
    )


@nodes_app.command("dry-run-rent")
def nodes_dry_run_rent(
    gpu: Annotated[str, typer.Option("--gpu", help="GPU type, e.g. 'RTX 5090'.")] = "RTX 5090",
    count: Annotated[int, typer.Option("--count", "-c", min=1, max=8)] = 1,
    max_price: Annotated[float, typer.Option("--max-price", help="Max $/GPU-hr.")] = 0.80,
) -> None:
    """Preview cheapest matching Lium node via rent-by-spec (dry_run=True, zero cost)."""
    from livecam.nodes.lium import LiumClient, RentSpec

    settings = load_settings()
    with LiumClient(settings.lium_api_key.get_secret_value()) as client:
        quote = client.rent_by_spec(
            RentSpec(gpu_type=gpu, gpu_count=count, max_price_per_gpu_hour=max_price),
            dry_run=True,
        )
    typer.echo(
        json.dumps(
            {
                "dry_run": True,
                "gpu_type": quote.gpu_type,
                "gpu_count": quote.gpu_count,
                "price_per_gpu_hour": quote.price_per_gpu_hour,
                "country": quote.country,
                "raw": quote.raw,
            },
            indent=2,
            default=str,
        )
    )


@tapes_app.command("generate")
def tapes_generate(
    window_id: Annotated[int, typer.Option("--window-id", "-w")] = 1,
    out_dir: Annotated[Path | None, typer.Option("--out", "-o")] = None,
    backend: Annotated[
        Literal["synthetic", "live"],
        typer.Option(
            "--backend",
            help="synthetic (offline) or live (Venice text/portraits, ElevenLabs/Qwen3 voices, nonverbals).",
        ),
    ] = "synthetic",
    store_backend: Annotated[
        Literal["local", "r2"] | None,
        typer.Option("--store", help="Optionally upload generated private tapes to local or r2."),
    ] = None,
    duration: Annotated[float, typer.Option("--duration", "-d")] = 4.0,
    duel_count: Annotated[int, typer.Option("--duels")] = 2,
    screen_count: Annotated[int, typer.Option("--screens", help="Screen tapes (policy: 1 clean of 2).")] = 2,
    confirm_count: Annotated[int, typer.Option("--confirms")] = 2,
    profile: Annotated[str | None, typer.Option("--profile", help="Directive profile id.")] = None,
    tts: Annotated[
        Literal["synthetic", "elevenlabs", "qwen3"] | None,
        typer.Option("--tts", help="Speech engine (live default: elevenlabs)."),
    ] = None,
    tts_url: Annotated[str | None, typer.Option("--tts-url")] = None,
    tts_clone_url: Annotated[str | None, typer.Option("--tts-clone-url")] = None,
    portraits: Annotated[
        Literal["synthetic", "venice"] | None,
        typer.Option("--portraits", help="Persona portraits (live default: venice)."),
    ] = None,
    nonverbal: Annotated[
        str | None,
        typer.Option(
            "--nonverbal",
            help="synthetic|none|library:<dir>|elevenlabs|qwen3|engine:<name>@<url> or kind=source,... "
            "(live default: the persona's own voice engine).",
        ),
    ] = None,
    nonverbal_gate: Annotated[str | None, typer.Option("--nonverbal-gate")] = None,
    portrait_check: Annotated[
        Path | None, typer.Option("--portrait-check", help="pose_landmarker .task file (full-body check).")
    ] = None,
) -> None:
    """Generate a non-repeating WP4 private tape set for a window.

    Wired through `livecam.tapes.generate.build_factory`: data-driven directive profiles, full-body persona
    portraits, one voice per persona, spliced nonverbal sounds with exact labels.
    """
    from livecam.common.hashing import sha256_bytes
    from livecam.tapes.generate import build_factory
    from livecam.tapes.profiles import profile_for_window

    settings = load_settings()
    out_dir = out_dir or settings.state_dir / "tapes_out"
    live = backend == "live"
    # live = the validator standard: the configured models (livecam/tapes/models.json + LIVECAM_* overrides),
    # checked in scoring mode; "elevenlabs"/"venice" are kept as aliases of "model"
    speech = tts or ("model" if live else "synthetic")
    if speech in ("elevenlabs", "venice"):
        speech = "model"
    # live: nonverbal sounds in the persona's own voice engine; offline: synthetic
    nv_default = "synthetic"
    if live and speech in ("model", "qwen3"):
        nv_default = "tts" if speech == "model" else speech
    portrait_backend = portraits or ("model" if live else "synthetic")
    if portrait_backend == "venice":
        portrait_backend = "model"
    nv_spec = nonverbal or nv_default
    for_scoring = (
        live and speech == "model" and portrait_backend == "model" and nv_spec in ("tts", "elevenlabs")
    )
    factory = build_factory(
        profile=profile or profile_for_window(window_id),
        dialogue="model" if live else "deterministic",
        tts=speech,
        tts_url=tts_url,
        tts_clone_url=tts_clone_url,
        portraits=portrait_backend,
        nonverbal=nv_spec,
        venice_api_key=settings.venice_api_key.get_secret_value() if live else "",
        elevenlabs_api_key=settings.elevenlabs_api_key.get_secret_value() if speech == "model" else "",
        portrait_check=portrait_check,
        nonverbal_gate=nonverbal_gate,
        for_scoring=for_scoring,
    )
    factory.logger = ObsLogger(
        log_file=settings.log_dir / "tapes.jsonl",
        known_secrets=settings.secret_values(),
    )

    store = (
        make_object_store(settings, bucket_kind="artifacts", backend_override=store_backend)
        if store_backend is not None
        else None
    )
    seed = sha256_bytes(f"pilot-window-{window_id}".encode())
    manifest = factory.generate_window_tapes(
        out_dir,
        window_id=window_id,
        window_seed=seed,
        counts={"screen": max(1, screen_count), "duel": max(1, duel_count), "confirm": max(1, confirm_count)},
        duration_s=duration,
        store=store,
    )
    typer.echo(
        json.dumps(
            {
                "window_id": manifest.window_id,
                "tape_ids": list(manifest.tape_ids),
                "profile": manifest.profile,
                "unique_personas": manifest.unique_personas,
                "novel_directive_ratio": manifest.novel_directive_ratio,
                "storage_prefix": manifest.storage_prefix,
                "tts_engine": str(getattr(factory.tts_backend, "engine", "")),
                "out_dir": str(out_dir),
            },
            indent=2,
        )
    )


@window_app.command("run-pilot")
def window_run_pilot(
    window_id: Annotated[int, typer.Option("--window-id", "-w")] = 9001,
    store_backend: Annotated[
        Literal["local", "r2"] | None,
        typer.Option("--store", help="Storage backend (local or r2)."),
    ] = "local",
    judge: Annotated[
        Literal["mock", "venice"],
        typer.Option(
            "--judge",
            help="mock: offline stand-in (rejects text/QR overlays only); venice: the validator's judge.",
        ),
    ] = "mock",
    tapes_backend: Annotated[
        Literal["demo", "synthetic", "live"],
        typer.Option(
            "--tapes-backend",
            help="demo: public demo tapes with the reference persona portrait (the reference can pass every "
            "gate); synthetic / live: the private tape factory (synthetic or live voices and portraits).",
        ),
    ] = "demo",
    artifact: Annotated[
        Literal["reference", "dummy"],
        typer.Option("--artifact", help="reference (SFW talking face) or dummy (negative color bars)."),
    ] = "reference",
    duration: Annotated[
        float,
        typer.Option("--duration", "-d", help="Tape length (s); the lip-sync gates need about 10 s or more."),
    ] = 12.0,
    work_dir: Annotated[Path | None, typer.Option("--work-dir")] = None,
) -> None:
    """Run an end-to-end pilot window with a local artifact and verify the WindowBundle.

    Sessions are measured like production: the node replay code against the artifact (in its own process),
    the validator's recording analysis, the judge, and the launch policy's gates and ranking."""
    from livecam.common.hashing import sha256_bytes

    work_dir = work_dir or load_settings().state_dir / "pilot_window"
    from livecam.judges.v3 import JudgeV3Cascade
    from livecam.scheduler.evaluation import JudgeClient
    from livecam.scheduler.judging import JudgeV3Adapter
    from livecam.scheduler.local_eval import DemoTapeFactory, LocalReferenceEvaluator, OfflineJudge
    from livecam.scheduler.orchestrator import CandidateSubmission, WindowOrchestrator
    from livecam.tapes.factory import (
        DeterministicDialogueBackend,
        DialogueBackend,
        ElevenLabsTtsBackend,
        SyntheticTtsBackend,
        TtsBackend,
        VeniceDialogueBackend,
        WindowTapeFactory,
    )

    settings = load_settings()
    public_store = make_object_store(settings, bucket_kind="public", backend_override=store_backend)
    private_store = make_object_store(settings, bucket_kind="artifacts", backend_override=store_backend)
    logger = ObsLogger(
        log_file=settings.log_dir / f"window_{window_id}.jsonl",
        known_secrets=settings.secret_values(),
    )

    judge_client: JudgeClient = OfflineJudge()
    if judge == "venice":
        from livecam.scoring.policy import LAUNCH_POLICY

        cascade = JudgeV3Cascade.from_settings(settings, work_dir=work_dir / "judge_work")
        judge_client = JudgeV3Adapter(
            cascade, face_closeups=LAUNCH_POLICY.gates.face_closeup_min is not None
        )

    from miner_kit.dummy_artifact.server import serve as serve_dummy
    from miner_kit.reference_talking_face.animator import DEFAULT_PORTRAIT_PATH, reference_persona
    from miner_kit.reference_talking_face.server import serve as serve_reference

    factory: Any
    if tapes_backend == "demo":
        factory = DemoTapeFactory(portrait=DEFAULT_PORTRAIT_PATH, persona=reference_persona())
    else:
        dlg: DialogueBackend = DeterministicDialogueBackend()
        tts: TtsBackend = SyntheticTtsBackend()
        if tapes_backend == "live":
            dlg = VeniceDialogueBackend(settings.venice_api_key.get_secret_value())
            tts = ElevenLabsTtsBackend(settings.elevenlabs_api_key.get_secret_value())
        factory = WindowTapeFactory(dialogue_backend=dlg, tts_backend=tts, logger=logger)

    server_fn = serve_reference if artifact == "reference" else serve_dummy
    orch = WindowOrchestrator(
        public_store=public_store,
        private_store=private_store,
        evaluator=LocalReferenceEvaluator(artifact_server=server_fn),
        tape_factory=factory,
        logger=logger,
        judge=judge_client,
    )
    king = CandidateSubmission(
        hotkey="5KingReferencePilot000000000000000000000000000001",
        coldkey="5ColdKing0000000000000000000000000000000000000001",
        artifact_hash=f"sha256:{sha256_bytes(b'reference-king-v1')}",
        commit_block=100,
        is_king=True,
    )
    chal = CandidateSubmission(
        hotkey="5ChalReferencePilot000000000000000000000000000002",
        coldkey="5ColdChal0000000000000000000000000000000000000002",
        artifact_hash=f"sha256:{sha256_bytes(b'reference-challenger-v1')}",
        commit_block=120,
    )
    result = orch.run_window(
        window_id=window_id,
        cutoff_block=500,
        cutoff_block_hash=sha256_bytes(f"cutoff-{window_id}".encode()),
        king=king,
        challengers=[chal],
        registered_at_close=[king.hotkey, chal.hotkey],
        work_dir=work_dir,
        tape_duration_s=duration,
        n_resamples=200,
    )
    typer.echo(
        json.dumps(
            {
                "window_id": result.window_id,
                "king_hotkey": result.bundle.king_hotkey,
                "weights": result.bundle.weights,
                "bundle_sha256": result.bundle_sha256,
                "audit_ok": result.verification.ok,
                "audit_errors": list(result.verification.errors),
                "tapes_generated": list(result.tape_manifest.tape_ids),
                "sessions_count": len(result.bundle.session_results),
            },
            indent=2,
        )
    )
    if not result.verification.ok:
        raise typer.Exit(code=1)


@app.command("verify-bundle")
def verify_bundle_cmd(
    bundle_dir: Annotated[
        Path, typer.Argument(help="Directory containing window_bundle.json and audit_inputs.json.")
    ],
) -> None:
    """Deterministically replay a closed WindowBundle on CPU and verify crown, payout and weights.

    Launch-policy bundles (audit format launch-v1) recompute every gate, axis, duel, the crown and the payout
    vector from the published evidence with the policy stored in the audit, plus the bundle's report cards
    (clean-session share, per-gate pass share, failed sessions) and every session's gates and scores; older
    bundles use the legacy replay.
    """
    from livecam.publish.bundle import load_bundle_from_dir, verify_window_bundle
    from livecam.publish.launch_bundle import (
        LaunchAuditInputs,
        load_bundle_dir,
        load_json,
        verify_launch_bundle,
    )

    bundle, raw = load_bundle_dir(bundle_dir)
    if raw.get("format") == "launch-v1":
        res = verify_launch_bundle(
            bundle,
            LaunchAuditInputs.model_validate(raw),
            published=(load_json(Path(bundle_dir) / "window_bundle.json"), raw),
        )
        extra = {
            "outcome": bundle.outcome,
            "pay": bundle.pay,
            "burned": bundle.burned,
            "policy_version": bundle.policy_version,
        }
    else:
        legacy_bundle, legacy_audit = load_bundle_from_dir(bundle_dir)
        res = verify_window_bundle(legacy_bundle, legacy_audit)
        extra = {}
    typer.echo(
        json.dumps(
            {
                "ok": res.ok,
                "window_id": bundle.window_id,
                "recomputed_king": res.recomputed_king,
                "recomputed_weights": res.recomputed_weights,
                **extra,
                "errors": list(res.errors),
            },
            indent=2,
        )
    )
    if not res.ok:
        raise typer.Exit(code=1)


@window_app.command("auto")
def window_auto(
    validator_hotkey: Annotated[
        str, typer.Option("--validator-hotkey", envvar="LIVECAM_PRIMARY_HOTKEY", help="Our validator SS58.")
    ],
    owner_hotkey: Annotated[
        list[str] | None,
        typer.Option("--owner-hotkey", envvar="LIVECAM_OWNER_HOTKEYS", help="Never evaluated."),
    ] = None,
    network: Annotated[str | None, typer.Option("--network")] = None,
    netuid: Annotated[int | None, typer.Option("--netuid")] = None,
    max_challengers: Annotated[int, typer.Option("--max-challengers")] = 24,
    window_blocks: Annotated[
        int, typer.Option("--window-blocks", help="Blocks per window (21600 = 72 h).")
    ] = WINDOW_BLOCKS,
    first_window_block: Annotated[
        int, typer.Option("--first-window-block", help="Block at which window 1 opens.")
    ] = FIRST_WINDOW_BLOCK,
    pod_prefix: Annotated[str, typer.Option("--pod-prefix")] = "livecam-eval",
    daily_cap_usd: Annotated[
        float, typer.Option("--daily-cap-usd", help="Lium spend cap (one ledger).")
    ] = 60.0,
    namespace: Annotated[str | None, typer.Option("--namespace", help="Non-production namespace.")] = None,
    plan_only: Annotated[bool, typer.Option("--plan", help="Index and plan; rent nothing.")] = False,
) -> None:
    """One chain-driven pass: commitments → candidates → adapters → tapes → window → published bundle.

    Holds no key (the signer anchors and sets weights). Run hourly (livecam-chainloop.timer)."""
    from livecam.miner.adapter_repo import HuggingFaceRepoFiles
    from livecam.scheduler.chain_loop import (
        BittensorChainView,
        LoopConfig,
        config_window_runner,
        live_tape_maker,
        run_once,
    )
    from livecam.scheduler.fair_queue import HuggingFaceAccounts
    from livecam.storage.store import make_object_store
    from livecam.validator.preflight import missing_settings, read_environment

    missing = missing_settings(read_environment())
    if missing:
        typer.echo(json.dumps({"action": "not_configured", "missing": missing}, indent=2))
        raise typer.Exit(code=2)
    settings = load_settings()
    state = settings.state_dir
    logger = ObsLogger(log_file=settings.log_dir / "chain_loop.jsonl", known_secrets=settings.secret_values())
    cfg = LoopConfig(
        state_dir=state / "chain_loop",
        runs_root=state / "windows",
        models_root=state / "models",
        netuid=netuid if netuid is not None else settings.netuid,
        validator_hotkey=validator_hotkey,
        # the environment variable may hold several, separated by commas or spaces
        owner_hotkeys=tuple(hk for item in owner_hotkey or () for hk in item.replace(",", " ").split()),
        window_blocks=window_blocks,
        first_window_block=first_window_block,
        max_challengers=max_challengers,
        lium={
            "pod_prefix": pod_prefix,
            "termination_hours": 5,
            "daily_cap_usd": daily_cap_usd,
            "ledger_path": "~/.livecam/spend.sqlite",
        },
        namespace=namespace,
    )
    public = make_object_store(settings, bucket_kind="public", backend_override="r2")
    private = make_object_store(settings, bucket_kind="artifacts", backend_override="r2")
    pose = settings.cv_assets_dir / "pose_landmarker_full.task"
    hf = settings.hf_token.get_secret_value() or None
    with BittensorChainView(
        network or settings.chain_endpoint or settings.network, settings.indexer_db, logger=logger
    ) as chain:
        summary = run_once(
            cfg,
            chain=chain,
            repo_files=HuggingFaceRepoFiles(token=hf),
            tape_maker=live_tape_maker(portrait_check=pose if pose.is_file() else None),
            window_runner=config_window_runner(logger=logger),
            public_store=public,
            private_store=private,
            accounts=HuggingFaceAccounts(),
            execute=not plan_only,
        )
    typer.echo(
        json.dumps({"action": summary.action, "window_id": summary.window_id, **summary.detail}, indent=2)
    )
    if summary.action == "failed":
        raise typer.Exit(code=1)


@window_app.command("publish-calls")
def window_publish_calls(
    window: Annotated[int, typer.Option("--window", help="Published window.")],
    out: Annotated[
        Path | None, typer.Option("--out", help="Write the files here instead of the public bucket.")
    ] = None,
    card: Annotated[
        list[Path] | None, typer.Option("--card", help="Report card file (default: the published ones).")
    ] = None,
    run_dir: Annotated[
        Path | None, typer.Option("--run-dir", help="The window's working directory (default: <state>).")
    ] = None,
    tapes: Annotated[
        list[Path] | None, typer.Option("--tapes", help="Directories with the window's calls.")
    ] = None,
    bundle_sha256: Annotated[str, typer.Option("--bundle-sha256", help="Default: of latest.json.")] = "",
    namespace: Annotated[str | None, typer.Option("--namespace", help="Non-production namespace.")] = None,
) -> None:
    """Publish the recorded calls of a window for the miners' page (`window auto` does it by itself)."""
    from livecam.publish.calls import publish_calls, published_cards
    from livecam.publish.report_cards import MinerReportCard
    from livecam.scheduler.chain_loop import latest_key
    from livecam.storage.store import LocalFSStore, ObjectStore, make_object_store

    settings = load_settings()
    base = settings.state_dir / "windows"
    work = run_dir or base / f"w{window}-out"
    if not work.is_dir():
        raise typer.BadParameter(f"no working files of window {window}: {work}")
    public = None if out is not None and card else make_object_store(
        settings, bucket_kind="public", backend_override="r2"
    )  # fmt: skip
    store: ObjectStore | None = LocalFSStore(out) if out is not None else public
    assert store is not None
    if card:
        cards = [MinerReportCard.model_validate_json(p.read_text(encoding="utf-8")) for p in card]
    else:
        assert public is not None
        cards = published_cards(public, window, namespace)
        latest = json.loads(public.get_bytes(latest_key(namespace)))
        if not bundle_sha256 and latest.get("window_id") == window:
            bundle_sha256 = str(latest.get("bundle_sha256", ""))
    done = publish_calls(
        store, cards, window_id=window, run_dir=work, bundle_sha256=bundle_sha256, namespace=namespace,
        tape_roots=[*(tapes or ()), base / f"w{window}", work / "work"],
    )  # fmt: skip
    typer.echo(json.dumps({"window_id": window, **done.as_dict()}, indent=2))
    if done.errors:
        raise typer.Exit(code=1)


@window_app.command("queue")
def window_queue(
    validator_hotkey: Annotated[str, typer.Option("--validator-hotkey", envvar="LIVECAM_PRIMARY_HOTKEY")],
    owner_hotkey: Annotated[
        list[str] | None, typer.Option("--owner-hotkey", envvar="LIVECAM_OWNER_HOTKEYS")
    ] = None,
    network: Annotated[str | None, typer.Option("--network")] = None,
    netuid: Annotated[int | None, typer.Option("--netuid")] = None,
    namespace: Annotated[str | None, typer.Option("--namespace", help="Non-production namespace.")] = None,
    publish: Annotated[bool, typer.Option("--publish/--no-publish")] = True,
) -> None:
    """Index the miners' commitments and publish `windows/queue.json`: who is in line, what is invalid.

    Rents nothing, evaluates nothing, holds no key. Run every 10 minutes (livecam-queue.timer)."""
    from livecam.scheduler.chain_loop import BittensorChainView, LoopConfig, publish_queue
    from livecam.storage.store import make_object_store

    settings = load_settings()
    state = settings.state_dir
    cfg = LoopConfig(
        state_dir=state / "chain_loop",
        runs_root=state / "windows",
        models_root=state / "models",
        netuid=netuid if netuid is not None else settings.netuid,
        validator_hotkey=validator_hotkey,
        owner_hotkeys=tuple(hk for item in owner_hotkey or () for hk in item.replace(",", " ").split()),
        namespace=namespace,
    )
    store = make_object_store(settings, bucket_kind="public", backend_override="r2") if publish else None
    with BittensorChainView(
        network or settings.chain_endpoint or settings.network, settings.indexer_db, snapshots=False
    ) as chain:
        body = publish_queue(cfg, chain=chain, store=store)
    counts = {k: len(body[k]) for k in ("commitments", "invalid_commitments")}
    typer.echo(json.dumps({k: body[k] for k in ("updated_at", "block", "open_window")} | counts))


@window_app.command("requeue")
def window_requeue(
    hotkey: Annotated[str, typer.Argument(help="Hotkey of the model to evaluate again.")],
    reason: Annotated[str, typer.Option("--reason", help="Public, in English: what went wrong on our side.")],
    validator_hotkey: Annotated[str, typer.Option("--validator-hotkey", envvar="LIVECAM_PRIMARY_HOTKEY")],
    first: Annotated[bool, typer.Option("--first", help="It would have won: meets the king first.")] = False,
    execute: Annotated[bool, typer.Option("--execute", help="Write the state (default: dry run).")] = False,
    netuid: Annotated[int | None, typer.Option("--netuid")] = None,
) -> None:
    """Undo a verdict that was our own mistake: the model is evaluated again in the next window."""
    from livecam.scheduler.chain_loop import LoopConfig, requeue

    settings = load_settings()
    state = settings.state_dir
    cfg = LoopConfig(
        state_dir=state / "chain_loop", runs_root=state / "windows", models_root=state / "models",
        netuid=netuid if netuid is not None else settings.netuid, validator_hotkey=validator_hotkey,
    )  # fmt: skip
    try:
        done = requeue(cfg, hotkey, reason=reason, first=first, execute=execute)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(done, indent=2))


@window_app.command("run")
def window_run(
    config: Annotated[
        Path, typer.Option("--config", "-c", help="Window config JSON (see window_config.py).")
    ],
    out_dir: Annotated[Path | None, typer.Option("--out", help="Work/output directory.")] = None,
    store_backend: Annotated[
        Literal["local", "r2"] | None, typer.Option("--store", help="Override the config's store.")
    ] = None,
    judge: Annotated[
        Literal["v3", "cached", "none"] | None, typer.Option("--judge", help="Override the config's judge.")
    ] = None,
    evaluator: Annotated[
        Literal["cached", "lium"] | None, typer.Option("--evaluator", help="Override the config's evaluator.")
    ] = None,
    policy: Annotated[
        str | None, typer.Option("--policy", help="Policy version or JSON file (base + overrides).")
    ] = None,
    namespace: Annotated[
        str | None,
        typer.Option(
            "--namespace",
            help="Non-production run namespace: publish under <namespace>/windows/<id>/ (reruns, staging).",
        ),
    ] = None,
) -> None:
    """Run one production window from a config: candidates, tapes, policy, store, judge, evaluator."""
    from livecam.scheduler.window_config import load_window_config, run_window_from_config

    cfg = load_window_config(config)
    if store_backend is not None:
        cfg.store = store_backend
    if judge is not None:
        cfg.judge = judge
    if evaluator is not None:
        cfg.evaluator = evaluator
    if policy is not None:
        cfg.policy = policy
    if namespace is not None:
        cfg.namespace = namespace
    settings = load_settings()
    work = out_dir or load_settings().state_dir / "windows" / cfg.name
    logger = ObsLogger(
        log_file=settings.log_dir / f"window_{cfg.window_id}.jsonl",
        known_secrets=settings.secret_values(),
    )
    result = run_window_from_config(cfg, out_dir=work, logger=logger)
    d = result.decision
    typer.echo(
        json.dumps(
            {
                "window_id": result.window_id,
                "policy_version": result.bundle.policy_version,
                "outcome": result.bundle.outcome,
                "king_hotkey": result.bundle.king_hotkey,
                "pay": result.bundle.pay,
                "burned": result.bundle.burned,
                "weights": result.bundle.weights,
                "reason": d.reason if d is not None else "",
                "audit_ok": result.verification.ok,
                "audit_errors": list(result.verification.errors),
                "published": result.published,
                "publish_prefix": result.publish_prefix,
                "bundle_sha256": result.bundle_sha256,
                "duel_queue": result.duel_queue,
                "timings_s": result.timings_s,
                "work_dir": str(work),
            },
            indent=2,
        )
    )
    if not result.verification.ok:
        raise typer.Exit(code=1)


@window_app.command("test-model")
def window_test_model(
    source: Annotated[
        str, typer.Argument(help="<owner>/<repo>[@<revision>] on Hugging Face, or an adapter directory.")
    ] = "",
    out_dir: Annotated[
        Path | None, typer.Option("--out", help="Run directory (default: <state>/model-tests/<name>).")
    ] = None,
    name: Annotated[
        str | None, typer.Option("--name", help="Short name (default: the repository's).")
    ] = None,
    tapes: Annotated[
        Path | None, typer.Option("--tapes", help="Calls to test on (default: <state>/test-tapes).")
    ] = None,
    budget_usd: Annotated[float, typer.Option("--budget-usd", help="Most this test may spend.")] = 25.0,
    store: Annotated[Literal["local", "r2"], typer.Option("--store")] = "r2",
    judge: Annotated[Literal["v3", "none"], typer.Option("--judge")] = "v3",
    node: Annotated[
        list[str] | None,
        typer.Option("--node", help="Rent only this machine (start of its Lium id); repeatable."),
    ] = None,
    check_only: Annotated[
        bool, typer.Option("--check", help="Only check the adapter and list free nodes; rents nothing.")
    ] = False,
    cleanup: Annotated[
        bool, typer.Option("--cleanup", help="Only terminate what the test in --out left running.")
    ] = False,
) -> None:
    """Test one model like a window does (rented node, sandbox, calls, judge, policy), outside production."""
    from livecam.miner.adapter_repo import AdapterError
    from livecam.scheduler import model_test as mt

    if cleanup:
        if out_dir is None:
            raise typer.BadParameter("--cleanup needs --out")
        typer.echo(json.dumps({"pods": mt.cleanup_test(out_dir)}, indent=1))
        return
    if not source:
        raise typer.BadParameter("name a repository or a directory")
    state = load_settings().state_dir
    short = mt.safe_name(name or source.split("@")[0].rstrip("/").split("/")[-1])
    root = out_dir or state / "model-tests" / short
    try:
        if check_only:
            src = mt.load_model(source, root / "models", name=name)
            nodes = [] if src.problems else mt.free_nodes(src.directory)
            typer.echo(
                json.dumps(
                    {
                        "source": src.origin,
                        "problems": src.problems,
                        "advice": src.advice,
                        "free_nodes": len(nodes),
                        "best_nodes": nodes[:5],
                    },
                    indent=1,
                )
            )
            if src.problems:
                raise typer.Exit(code=1)
            return
        summary = mt.run_model_test(
            source,
            tapes=tapes or state / "test-tapes",
            root=root,
            name=name,
            budget_usd=budget_usd,
            store=store,
            judge=judge,
            known_slow_nodes=Path("~/.livecam/slow_nodes.json").expanduser(),
            nodes=node or (),
        )
    except AdapterError as exc:
        typer.echo(f"the adapter would be rejected: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    except mt.ModelTestError as exc:
        typer.echo(f"the test did not start: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    finally:
        if not check_only:
            mt.cleanup_test(root)
    typer.echo((root / "summary.md").read_text(encoding="utf-8"))
    if not summary["calls"] or summary["outcome"] in (None, "not_scheduled"):
        typer.echo(json.dumps(summary["node_problems"], indent=1), err=True)
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
