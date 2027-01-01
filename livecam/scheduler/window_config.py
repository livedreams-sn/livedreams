"""`livecam window run --config <window.json>`: a production window from a config file.

The config names the candidates (hotkey, setup, n_streams; for the Lium evaluator the miner adapter
directory, for the cached evaluator the run directory of earlier pod results), the tape source, the policy
version (+ optional overrides), the stores, the judge and the evaluator. It also accepts the simulator's
`sim/windows/*.json` files unchanged (their candidates get the simulator's synthetic hotkeys so cached
judge verdicts keep matching).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from livecam.common.hashing import sha256_bytes
from livecam.common.ids import WINKS_FROM_WINDOW
from livecam.common.schemas import GpuSetup
from livecam.obs.logger import ObsLogger
from livecam.scoring.crown import LadderState
from livecam.scoring.launch import PayoutRecord
from livecam.scoring.policy import PolicyConfig, load_policy
from livecam.storage.store import LocalFSStore, ObjectStore


class CandidateConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str
    hotkey: str | None = None
    coldkey: str | None = None
    artifact_hash: str | None = None
    commit_block: int | None = None
    gpu_model: str = "RTX 5090"
    gpu_count: int = Field(default=1, ge=1, le=8)
    n_streams: int = Field(default=1, ge=1, le=8)
    is_king: bool = False
    is_seat: bool = False
    is_carryover: bool = False
    priority_runner_up: bool = False
    run: str | None = None  # cached evaluator: run dir (relative to runs_root)
    model: str | None = (
        None  # lium evaluator: adapter dir name under models_root (setup.sh/serve.sh/model.json)
    )
    judge_prefix: str | None = None
    country: str | None = None


class WindowRunConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str = "window"
    window_id: int
    tapes: str | None = None  # tape set dir, relative to runs_root (sim layout) or absolute
    runs_root: str | None = None
    models_root: str | None = None
    candidates: list[CandidateConfig]
    policy: str | dict[str, Any] | None = None
    store: Literal["local", "r2"] = "local"
    store_dir: str | None = None
    judge: Literal["v3", "cached", "none"] = "cached"
    evaluator: Literal["cached", "lium"] = "cached"
    judge_cache_dirs: list[str] = Field(default_factory=list)
    n_resamples: int = 2000
    cutoff_block: int = 500
    cutoff_block_hash: str | None = None
    revealed_secret: str | None = None
    registered_at_close: list[str] | None = None
    owner_hotkeys: list[str] = Field(default_factory=list)
    ladder: dict[str, Any] | None = None
    record_before: float | None = None
    previous_payout: dict[str, Any] | None = None
    daily_budget_usd: float = 60.0
    budget_usd: float | None = None
    lium: dict[str, Any] = Field(default_factory=dict)
    skip_gates: list[str] = Field(default_factory=list)
    # Cached evaluator: run the real recording analyzer (`livecam.metrics.recording.analyze_recording`)
    # on recordings that have no cached `analysis/<tape_id>.json` (e.g. sim/local_replay.py runs). Off by
    # default: the simulator's pod runs carry their sim/analyze.py analyses.
    analyze_recordings: bool = False
    # Non-production run namespace: publish under `<namespace>/windows/<id>/` (+ namespaced miner history) so
    # reruns / staging windows never overwrite each other or production. None = production paths.
    namespace: str | None = None
    # Chain-driven windows (livecam.scheduler.chain_loop): the bundle names the real validator hotkey, and
    # former kings (seats) are measured on the duel tapes for their ladder pay without being screened again.
    validator_hotkey: str | None = None
    seats_are_challengers: bool = True


def sim_hotkey(name: str, index: int) -> str:
    """The simulator's synthetic hotkey (sim/score.py) — keeps cached judge files addressable."""
    return f"5Sim{name[:12]:_<12}{index:02d}" + "0" * 30


def resolve_candidates(cfg: WindowRunConfig) -> list[dict[str, Any]]:
    out = []
    for i, c in enumerate(cfg.candidates):
        hk = c.hotkey or sim_hotkey(c.name, i)
        out.append(
            {
                "cfg": c,
                "hotkey": hk,
                "coldkey": c.coldkey or f"5Cold{c.name[:10]:_<10}{i:02d}" + "0" * 30,
                "artifact_hash": c.artifact_hash or f"sha256:{sha256_bytes(c.name.encode())}",
                "commit_block": c.commit_block if c.commit_block is not None else 100 + 10 * i,
            }
        )
    return out


def load_window_config(path: Path) -> WindowRunConfig:
    data = json.loads(path.read_text(encoding="utf-8"))
    cfg = WindowRunConfig.model_validate(data)
    if cfg.runs_root is None:
        # sim/windows/<name>.json → sim/runs
        guess = path.resolve().parent.parent / "runs"
        if guess.is_dir():
            cfg.runs_root = str(guess)
    return cfg


def window_policy(cfg: WindowRunConfig) -> PolicyConfig:
    policy = load_policy(cfg.policy if not isinstance(cfg.policy, dict) else dict(cfg.policy))
    if cfg.skip_gates:
        from livecam.scoring.policy import apply_overrides

        policy = apply_overrides(
            policy,
            {"gates.disabled": sorted(set(policy.gates.disabled) | set(cfg.skip_gates))},
            version_suffix="skip-" + "-".join(sorted(cfg.skip_gates)),
        )
    return policy


def run_window_from_config(
    cfg: WindowRunConfig,
    *,
    out_dir: Path,
    public_store: ObjectStore | None = None,
    private_store: ObjectStore | None = None,
    logger: ObsLogger | None = None,
    cooldown: Any = None,
) -> Any:
    """Build stores, tapes, evaluator and judge from the config and run one window. `cooldown` (a
    `ColdkeyCooldownTracker`) carries the duel cooldowns across windows; None = a fresh tracker."""
    from livecam.scheduler.cached_eval import (
        CachedRun,
        CachedRunEvaluator,
        PrebuiltTapeFactory,
        recording_analyzer,
    )
    from livecam.scheduler.evaluation import JudgeClient, SessionEvaluator
    from livecam.scheduler.orchestrator import CandidateSubmission, WindowOrchestrator

    runs_root = Path(cfg.runs_root) if cfg.runs_root else None
    out_dir.mkdir(parents=True, exist_ok=True)
    if public_store is None or private_store is None:
        if cfg.store == "r2":
            from livecam.common.config import load_settings
            from livecam.storage.store import make_object_store

            settings = load_settings()
            public_store = public_store or make_object_store(
                settings, bucket_kind="public", backend_override="r2"
            )
            private_store = private_store or make_object_store(
                settings, bucket_kind="artifacts", backend_override="r2"
            )
        else:
            base = Path(cfg.store_dir) if cfg.store_dir else out_dir
            public_store = public_store or LocalFSStore(base / "store_public")
            private_store = private_store or LocalFSStore(base / "store_private")

    cands = resolve_candidates(cfg)
    subs = [
        CandidateSubmission(
            hotkey=c["hotkey"],
            coldkey=c["coldkey"],
            artifact_hash=c["artifact_hash"],
            commit_block=c["commit_block"],
            setup=GpuSetup(gpu_model=c["cfg"].gpu_model, gpu_count=c["cfg"].gpu_count),
            n_streams=c["cfg"].n_streams,
            is_king=c["cfg"].is_king,
            is_carryover=c["cfg"].is_carryover,
            priority_runner_up=c["cfg"].priority_runner_up,
        )
        for c in cands
    ]
    king = next((s for s in subs if s.is_king), None)
    seats = [s for s, c in zip(subs, cands, strict=True) if c["cfg"].is_seat]
    challengers = [
        s for s, c in zip(subs, cands, strict=True)
        if s is not king and (cfg.seats_are_challengers or not c["cfg"].is_seat)
    ]  # fmt: skip

    tapes_dir = Path(cfg.tapes) if cfg.tapes else None
    if tapes_dir is not None and not tapes_dir.is_absolute() and runs_root is not None:
        tapes_dir = runs_root / tapes_dir
    if tapes_dir is None or not (tapes_dir / "tapes_manifest.json").is_file():
        raise FileNotFoundError(f"tape set with tapes_manifest.json not found: {tapes_dir}")

    judge_dirs = [Path(d) for d in cfg.judge_cache_dirs]
    if runs_root is not None:
        default_cache = runs_root / cfg.name / "judge_cache_v3"
        if default_cache.is_dir() and default_cache not in judge_dirs:
            judge_dirs.append(default_cache)

    evaluator: SessionEvaluator
    if cfg.evaluator == "cached":
        if runs_root is None:
            raise ValueError("cached evaluator needs runs_root")
        pf = runs_root / "portrait_face_iqa.json"
        evaluator = CachedRunEvaluator(
            runs={
                c["hotkey"]: CachedRun(
                    run_dir=runs_root / str(c["cfg"].run),
                    judge_cache_dirs=tuple(judge_dirs),
                    judge_prefix=c["cfg"].judge_prefix,
                    host=f"cached:{c['cfg'].run}",
                )
                for c in cands
            },
            portrait_face_iqa=json.loads(pf.read_text(encoding="utf-8")) if pf.is_file() else {},
            analyzer=(
                recording_analyzer(lambda: tapes_dir.parent / "portraits" if tapes_dir is not None else None)
                if cfg.analyze_recordings
                else None
            ),
        )
    else:
        from livecam.nodes.remote_eval import LiumRemoteEvaluator, MinerAdapter, RemoteEvalConfig

        models_root = Path(cfg.models_root) if cfg.models_root else Path("sim/models")
        evaluator = LiumRemoteEvaluator(
            adapters={
                c["hotkey"]: MinerAdapter.from_dir(
                    models_root / str(c["cfg"].model), country=c["cfg"].country
                )
                for c in cands
            },
            config=RemoteEvalConfig.model_validate({"window_name": cfg.name, **cfg.lium}),
            private_store=private_store,
            run_root=out_dir / "pods",
        )

    judge: JudgeClient | None = None
    if cfg.judge == "v3":
        from livecam.common.config import load_settings
        from livecam.judges.v3 import JudgeV3Cascade
        from livecam.scheduler.judging import JudgeV3Adapter

        judge = JudgeV3Adapter(
            JudgeV3Cascade.from_settings(load_settings(), work_dir=out_dir / "judge_work"),
            king_artifact=king.artifact_hash if king is not None else "",
            face_closeups=window_policy(cfg).gates.face_closeup_min is not None,
            winks=cfg.window_id >= WINKS_FROM_WINDOW,
        )

    ladder = (
        LadderState(**cfg.ladder)
        if cfg.ladder
        else LadderState(king=king.hotkey if king else None, king_crowned_window=max(0, cfg.window_id - 1))
    )
    orch = WindowOrchestrator(
        public_store=public_store,
        private_store=private_store,
        evaluator=evaluator,
        tape_factory=PrebuiltTapeFactory(tapes_dir),  # type: ignore[arg-type]
        logger=logger,
        judge=judge,
        policy=window_policy(cfg),
        cooldown=cooldown,
    )
    try:
        return orch.run_window(
            window_id=cfg.window_id,
            cutoff_block=cfg.cutoff_block,
            cutoff_block_hash=cfg.cutoff_block_hash or sha256_bytes(f"cutoff-{cfg.window_id}".encode()),
            king=king,
            challengers=challengers,
            registered_at_close=cfg.registered_at_close or [s.hotkey for s in subs],
            owner_hotkeys=cfg.owner_hotkeys,
            validator_hotkey=cfg.validator_hotkey or "5ValidatorPilot",
            work_dir=out_dir / "work",
            revealed_secret=cfg.revealed_secret
            or sha256_bytes(f"secret-{cfg.name}-{cfg.window_id}".encode())[:32],
            daily_budget_usd=cfg.daily_budget_usd,
            tape_duration_s=40.0,
            n_resamples=cfg.n_resamples,
            ladder=ladder,
            seat_holders=seats,
            record_before=cfg.record_before,
            previous_payout=PayoutRecord.model_validate(cfg.previous_payout) if cfg.previous_payout else None,
            namespace=cfg.namespace,
        )
    finally:
        close = getattr(evaluator, "close", None)
        if callable(close):
            close()
