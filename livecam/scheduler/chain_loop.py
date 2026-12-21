"""Chain-driven windows: miner commitments → candidates → adapters → tapes → window → published bundle.

One pass (`run_once`, run hourly by `livecam window auto` / livecam-chainloop.timer):

1. index the subnet's commitments (`CommitWatcher`: one artifact per hotkey, schema, duplicates);
2. pick the last **closed** window W (blocks [W·N, (W+1)·N − 1], N = 7200 = 24 h): nothing to do when it
   is done already; a window interrupted half-way resumes with the same secret and tapes;
3. candidates: the king of the ladder (re-run on the new tapes), the former kings (seats, measured for
   their ladder pay), and the accepted commitments made up to W's cut-off that were never evaluated,
   earliest first, at most `max_challengers` (the rest carry over); a coldkey on duel cooldown waits;
   owner hotkeys never run;
4. adapters: every candidate's pinned Hugging Face revision is fetched (adapter files only), its manifest
   hash checked against the commitment and the adapter contract linted; a copy goes to the private bucket
   (`artifacts/<hotkey>/<revision>/…`); a broken artifact is rejected without renting anything;
5. the window seed is H(block hash at cut-off ‖ a fresh secret kept in the state directory until it is
   revealed in the bundle); the tapes are generated from it;
6. the window runs (`run_window_from_config`: sandboxed Lium evaluation, judge, decision, audit, publish);
7. the state takes the decision: the new ladder, record, payout, duel cooldowns; evaluated challengers are
   done for good (one artifact per hotkey), challengers the window could not run stay pending;
   `windows/W/intake.json` publishes who was considered, rejected or carried over and why.

No key is used here. Anchoring the bundle and setting weights is the signer's job (`livecam validator
sign`), on a host that holds the ops key and recomputes the published bundle before it signs anything.
"""

from __future__ import annotations

import fcntl
import json
import os
import secrets
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from livecam.common.ids import WINDOW_BLOCKS
from livecam.common.schemas import ChainCommitV2
from livecam.miner.adapter_repo import AdapterError, RepoFiles, fetch_adapter, lint_adapter
from livecam.obs.indexer import IndexedCommitment, IndexedNeuron
from livecam.publish.bundle import derive_window_seed
from livecam.scheduler.window import ColdkeyCooldownTracker
from livecam.scheduler.window_config import CandidateConfig, WindowRunConfig
from livecam.scoring.launch import LadderRecord, PayoutRecord
from livecam.storage.store import ObjectStore

CandidateStatus = Literal["pending", "evaluated", "rejected"]
WindowStatus = Literal["running", "done", "failed"]


class CandidateRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hotkey: str
    coldkey: str = ""
    commit_block: int
    artifact_hash: str
    hf_repo: str
    hf_revision: str
    manifest_sha256: str
    gpu_model: str = "RTX 5090"
    gpu_count: int = 1
    n_streams: int = 1
    status: CandidateStatus = "pending"
    first_window: int | None = None
    last_window: int | None = None
    outcome: str = ""
    reason: str = ""
    mirrored: bool = False


class WindowRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: WindowStatus
    cutoff_block: int
    started_at: float
    finished_at: float | None = None
    king: str | None = None
    challengers: list[str] = Field(default_factory=list)
    seats: list[str] = Field(default_factory=list)
    outcome: str = ""
    bundle_sha256: str = ""
    publish_prefix: str = ""
    error: str = ""


class LoopState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: Literal[1] = 1
    netuid: int
    window_blocks: int = WINDOW_BLOCKS
    last_window_done: int | None = None
    ladder: LadderRecord = Field(default_factory=LadderRecord)
    record: float | None = None
    previous_payout: PayoutRecord | None = None
    cooldown_losses: dict[str, int] = Field(default_factory=dict)
    cooldown_until: dict[str, int] = Field(default_factory=dict)
    candidates: dict[str, CandidateRecord] = Field(default_factory=dict)
    windows: dict[str, WindowRecord] = Field(default_factory=dict)

    @classmethod
    def load(cls, path: Path, *, netuid: int, window_blocks: int) -> LoopState:
        if path.is_file():
            return cls.model_validate_json(path.read_text(encoding="utf-8"))
        return cls(netuid=netuid, window_blocks=window_blocks)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(self.model_dump_json(indent=1), encoding="utf-8")
        os.replace(tmp, path)

    def cooldown(self) -> ColdkeyCooldownTracker:
        return ColdkeyCooldownTracker(
            consecutive_neg_losses=dict(self.cooldown_losses), cooldown_until_window=dict(self.cooldown_until)
        )


class ChainView(Protocol):
    """What the loop reads from the chain (read-only)."""

    def current_block(self) -> int: ...

    def block_hash(self, block: int) -> str: ...

    def neurons(self, netuid: int) -> list[IndexedNeuron]: ...

    def accepted_commitments(self, netuid: int) -> list[IndexedCommitment]: ...


TapeMaker = Callable[
    [Path, int, str], Path
]  # (out dir, window id, window seed) → tape dir with tapes_manifest.json
WindowRunner = Callable[[WindowRunConfig, Path, ColdkeyCooldownTracker], Any]


@dataclass
class LoopConfig:
    state_dir: Path
    runs_root: Path
    models_root: Path
    netuid: int
    validator_hotkey: str
    owner_hotkeys: tuple[str, ...] = ()
    window_blocks: int = WINDOW_BLOCKS
    max_challengers: int = 8
    store: Literal["local", "r2"] = "r2"
    judge: Literal["v3", "cached", "none"] = "v3"
    evaluator: Literal["cached", "lium"] = "lium"
    lium: dict[str, Any] = field(default_factory=dict)
    daily_budget_usd: float = 150.0
    namespace: str | None = None

    @property
    def state_path(self) -> Path:
        return self.state_dir / "chain_loop.json"

    def secret_path(self, window_id: int) -> Path:
        return self.state_dir / "secrets" / f"window_{window_id}.secret"


@dataclass
class WindowPlan:
    window_id: int
    cutoff_block: int
    king: CandidateRecord | None
    seats: list[CandidateRecord]
    challengers: list[CandidateRecord]
    carried: list[str] = field(default_factory=list)  # pending beyond max_challengers
    waiting: dict[str, str] = field(default_factory=dict)  # hotkey → why it waits (cooldown, not registered)


@dataclass
class PassSummary:
    action: Literal["up_to_date", "nothing_to_run", "ran", "failed"]
    window_id: int | None = None
    detail: dict[str, Any] = field(default_factory=dict)


@contextmanager
def _lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"another chain-loop pass holds {path}") from exc
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _record_from_commit(c: IndexedCommitment, coldkey: str) -> CandidateRecord | None:
    try:
        commit = ChainCommitV2.model_validate(json.loads(c.raw_json))
    except (ValueError, TypeError):
        return None
    return CandidateRecord(
        hotkey=c.hotkey,
        coldkey=coldkey,
        commit_block=c.block,
        artifact_hash=commit.artifact_hash,
        hf_repo=commit.hf_repo,
        hf_revision=commit.hf_revision,
        manifest_sha256=commit.manifest_sha256,
        gpu_model=commit.setup.gpu_model,
        gpu_count=commit.setup.gpu_count,
        n_streams=commit.n_streams,
    )


def target_window(current_block: int, window_blocks: int) -> int:
    """The last window whose cut-off block has passed."""
    return current_block // window_blocks - 1


def plan_window(
    state: LoopState,
    cfg: LoopConfig,
    *,
    window_id: int,
    neurons: Sequence[IndexedNeuron],
    commitments: Sequence[IndexedCommitment],
) -> WindowPlan:
    """Fold new commitments into the state and choose who runs in `window_id` (pure; no I/O)."""
    coldkeys = {n.hotkey: n.coldkey for n in neurons}
    cutoff = (window_id + 1) * cfg.window_blocks - 1
    for c in commitments:
        if c.hotkey in state.candidates or c.hotkey not in coldkeys:
            continue
        rec = _record_from_commit(c, coldkeys[c.hotkey])
        if rec is not None:
            state.candidates[c.hotkey] = rec
    tracker = state.cooldown()
    owners = set(cfg.owner_hotkeys)
    waiting: dict[str, str] = {}
    pending: list[CandidateRecord] = []
    for rec in sorted(state.candidates.values(), key=lambda r: (r.commit_block, r.hotkey)):
        if rec.status != "pending" or rec.commit_block > cutoff:
            continue
        if rec.hotkey in owners:
            waiting[rec.hotkey] = "owner hotkey: never evaluated"
        elif rec.hotkey not in coldkeys:
            waiting[rec.hotkey] = "not registered at the cut-off"
        elif tracker.is_on_cooldown(rec.coldkey or coldkeys[rec.hotkey], window_id):
            waiting[rec.hotkey] = "coldkey on duel cooldown"
        else:
            pending.append(rec)
    king = state.candidates.get(state.ladder.king) if state.ladder.king else None
    seats = [
        state.candidates[h]
        for h in (state.ladder.prev_king, state.ladder.prev_prev_king)
        if h and h in state.candidates and h != state.ladder.king
    ]
    taken = {r.hotkey for r in ([king] if king else []) + seats}
    pending = [r for r in pending if r.hotkey not in taken]
    return WindowPlan(
        window_id=window_id,
        cutoff_block=cutoff,
        king=king,
        seats=seats,
        challengers=pending[: cfg.max_challengers],
        carried=[r.hotkey for r in pending[cfg.max_challengers :]],
        waiting=waiting,
    )


def prepare_adapters(
    plan: WindowPlan,
    cfg: LoopConfig,
    repo_files: RepoFiles,
    private_store: ObjectStore | None,
) -> dict[str, str]:
    """Fetch, verify and lint every planned candidate's adapter (cached per revision); mirror it to the
    private bucket. Returns hotkey → rejection reason for the artifacts that cannot run (they are removed
    from the plan)."""
    rejected: dict[str, str] = {}
    for rec in [*([plan.king] if plan.king else []), *plan.seats, *plan.challengers]:
        dest = cfg.models_root / rec.hotkey / rec.hf_revision
        ok_marker = dest / ".livecam-verified"
        try:
            if not ok_marker.is_file():
                fetched = fetch_adapter(
                    repo_files, rec.hf_repo, rec.hf_revision, dest, expect_manifest=rec.manifest_sha256
                )
                problems = lint_adapter(fetched.files, declared_gpu_count=rec.gpu_count)
                if problems:
                    raise AdapterError("; ".join(problems))
                if private_store is not None and not rec.mirrored:
                    for path, data in fetched.files.items():
                        private_store.put_bytes(f"artifacts/{rec.hotkey}/{rec.hf_revision}/{path}", data)
                    rec.mirrored = True
                ok_marker.write_text(rec.manifest_sha256, encoding="utf-8")
        except AdapterError as exc:
            rejected[rec.hotkey] = f"artifact rejected: {exc}"[:500]
        except Exception as exc:  # Hugging Face unreachable etc.: not the miner's fault, try next pass
            rejected[rec.hotkey] = f"infra: adapter fetch failed: {type(exc).__name__}: {exc}"[:500]
    return rejected


def window_config(
    plan: WindowPlan,
    cfg: LoopConfig,
    state: LoopState,
    *,
    tapes_dir: Path,
    cutoff_hash: str,
    secret: str,
    registered: Sequence[str],
) -> WindowRunConfig:
    def cand(rec: CandidateRecord, *, king: bool = False, seat: bool = False) -> CandidateConfig:
        return CandidateConfig(
            name=rec.hotkey[:16],
            hotkey=rec.hotkey,
            coldkey=rec.coldkey,
            artifact_hash=rec.artifact_hash,
            commit_block=rec.commit_block,
            gpu_model=rec.gpu_model,
            gpu_count=rec.gpu_count,
            n_streams=rec.n_streams,
            is_king=king,
            is_seat=seat,
            model=f"{rec.hotkey}/{rec.hf_revision}",
        )

    cands = []
    if plan.king is not None:
        cands.append(cand(plan.king, king=True))
    cands += [cand(s, seat=True) for s in plan.seats]
    cands += [cand(c) for c in plan.challengers]
    return WindowRunConfig(
        name=f"w{plan.window_id}",
        window_id=plan.window_id,
        tapes=str(tapes_dir),
        runs_root=str(cfg.runs_root),
        models_root=str(cfg.models_root),
        candidates=cands,
        store=cfg.store,
        judge=cfg.judge,
        evaluator=cfg.evaluator,
        cutoff_block=plan.cutoff_block,
        cutoff_block_hash=cutoff_hash,
        revealed_secret=secret,
        registered_at_close=list(registered),
        owner_hotkeys=list(cfg.owner_hotkeys),
        ladder=state.ladder.model_dump(),
        record_before=state.record,
        previous_payout=state.previous_payout.model_dump() if state.previous_payout else None,
        daily_budget_usd=cfg.daily_budget_usd,
        lium=dict(cfg.lium),
        namespace=cfg.namespace,
        validator_hotkey=cfg.validator_hotkey,
        seats_are_challengers=False,
    )


def apply_result(state: LoopState, plan: WindowPlan, result: Any, tracker: ColdkeyCooldownTracker) -> None:
    """Take the window's decision into the state."""
    decision = getattr(result, "decision", None)
    if decision is not None:
        state.ladder = LadderRecord.model_validate(decision.ladder_after.model_dump())
        state.record = decision.record_after
        state.previous_payout = PayoutRecord(
            pay=dict(decision.pay), burned=decision.burned, burn_hotkey=decision.burn_hotkey
        )
    cards = {c.hotkey: c for c in getattr(result, "report_cards", ())}
    for rec in plan.challengers:
        card = cards.get(rec.hotkey)
        outcome = str(getattr(card, "outcome", "")) if card is not None else ""
        rec.last_window = plan.window_id
        rec.first_window = rec.first_window if rec.first_window is not None else plan.window_id
        if not outcome or outcome == "not_scheduled":
            rec.reason = str(getattr(card, "outcome_reason", "not run this window"))[:300]
            continue  # carried over: evaluated in a later window
        rec.status = "evaluated"
        rec.outcome = outcome
        rec.reason = str(getattr(card, "outcome_reason", ""))[:300]
    state.cooldown_losses = dict(tracker.consecutive_neg_losses)
    state.cooldown_until = dict(tracker.cooldown_until_window)


def latest_key(namespace: str | None) -> str:
    """Pointer to the newest published window (the signer starts from it; it re-verifies everything)."""
    return f"{namespace}/windows/latest.json" if namespace else "windows/latest.json"


def _intake_key(cfg: LoopConfig, window_id: int) -> str:
    base = f"windows/{window_id}/intake.json"
    return f"{cfg.namespace}/{base}" if cfg.namespace else base


def run_once(
    cfg: LoopConfig,
    *,
    chain: ChainView,
    repo_files: RepoFiles,
    tape_maker: TapeMaker,
    window_runner: WindowRunner,
    public_store: ObjectStore | None = None,
    private_store: ObjectStore | None = None,
    execute: bool = True,
) -> PassSummary:
    with _lock(cfg.state_dir / "chain_loop.lock"):
        state = LoopState.load(cfg.state_path, netuid=cfg.netuid, window_blocks=cfg.window_blocks)
        block = chain.current_block()
        w = target_window(block, cfg.window_blocks)
        if w < 0 or (state.last_window_done is not None and w <= state.last_window_done):
            return PassSummary("up_to_date", w, {"block": block, "last_window_done": state.last_window_done})
        neurons = chain.neurons(cfg.netuid)
        plan = plan_window(
            state, cfg, window_id=w, neurons=neurons, commitments=chain.accepted_commitments(cfg.netuid)
        )
        rejected = prepare_adapters(plan, cfg, repo_files, private_store)
        for hk, why in rejected.items():
            rec = state.candidates[hk]
            if not why.startswith("infra:"):
                rec.status, rec.outcome, rec.reason, rec.last_window = "rejected", "rejected", why, w
        plan.challengers = [r for r in plan.challengers if r.hotkey not in rejected]
        plan.seats = [r for r in plan.seats if r.hotkey not in rejected]
        if plan.king is not None and plan.king.hotkey in rejected:
            plan.king = None
        intake = {
            "window_id": w,
            "cutoff_block": plan.cutoff_block,
            "block": block,
            "king": plan.king.hotkey if plan.king else None,
            "seats": [r.hotkey for r in plan.seats],
            "challengers": [r.hotkey for r in plan.challengers],
            "carried_over": plan.carried,
            "waiting": plan.waiting,
            "rejected": rejected,
        }
        if not execute:
            state.save(cfg.state_path)
            return PassSummary(
                "nothing_to_run" if not plan.challengers and not plan.king else "ran", w, intake
            )
        if plan.king is None and not plan.challengers:
            state.last_window_done = w
            state.windows[str(w)] = WindowRecord(
                status="done", cutoff_block=plan.cutoff_block, started_at=time.time(),
                finished_at=time.time(), outcome="nothing_to_run",
            )  # fmt: skip
            state.save(cfg.state_path)
            if public_store is not None:
                public_store.put_bytes(_intake_key(cfg, w), json.dumps(intake, indent=1).encode())
            return PassSummary("nothing_to_run", w, intake)

        secret_file = cfg.secret_path(w)
        if secret_file.is_file():
            secret = secret_file.read_text(encoding="utf-8").strip()
        else:
            secret_file.parent.mkdir(parents=True, exist_ok=True)
            secret = secrets.token_hex(16)
            secret_file.write_text(secret, encoding="utf-8")
            os.chmod(secret_file, 0o600)
        cutoff_hash = chain.block_hash(plan.cutoff_block)
        rec_w = WindowRecord(
            status="running", cutoff_block=plan.cutoff_block, started_at=time.time(),
            king=plan.king.hotkey if plan.king else None, challengers=[r.hotkey for r in plan.challengers],
            seats=[r.hotkey for r in plan.seats],
        )  # fmt: skip
        state.windows[str(w)] = rec_w
        state.save(cfg.state_path)
        try:
            tapes_dir = tape_maker(cfg.runs_root / f"w{w}", w, derive_window_seed(cutoff_hash, secret))
            run_cfg = window_config(
                plan, cfg, state, tapes_dir=tapes_dir, cutoff_hash=cutoff_hash, secret=secret,
                registered=[n.hotkey for n in neurons],
            )  # fmt: skip
            tracker = state.cooldown()
            result = window_runner(run_cfg, cfg.runs_root / f"w{w}-out", tracker)
        except Exception as exc:
            rec_w.status, rec_w.error, rec_w.finished_at = (
                "failed",
                f"{type(exc).__name__}: {exc}"[:500],
                time.time(),
            )
            state.save(cfg.state_path)
            return PassSummary("failed", w, {"error": rec_w.error, **intake})
        verification = getattr(result, "verification", None)
        if verification is not None and not getattr(verification, "ok", False):
            rec_w.status, rec_w.finished_at = "failed", time.time()
            rec_w.error = f"bundle audit failed: {list(getattr(verification, 'errors', []))[:3]}"[:500]
            state.save(cfg.state_path)
            return PassSummary("failed", w, {"error": rec_w.error, **intake})
        apply_result(state, plan, result, tracker)
        bundle = getattr(result, "bundle", None)
        rec_w.status, rec_w.finished_at = "done", time.time()
        rec_w.outcome = str(getattr(bundle, "outcome", ""))
        rec_w.bundle_sha256 = str(getattr(result, "bundle_sha256", ""))
        rec_w.publish_prefix = str(getattr(result, "publish_prefix", ""))
        state.last_window_done = w
        state.save(cfg.state_path)
        if public_store is not None:
            intake["outcome"] = rec_w.outcome
            public_store.put_bytes(_intake_key(cfg, w), json.dumps(intake, indent=1).encode())
            latest = {"window_id": w, "bundle_sha256": rec_w.bundle_sha256, "outcome": rec_w.outcome}
            public_store.put_bytes(latest_key(cfg.namespace), json.dumps(latest).encode())
        return PassSummary(
            "ran", w, {"outcome": rec_w.outcome, "bundle_sha256": rec_w.bundle_sha256, **intake}
        )


# ------------------------------------------------------------------------------------- production wiring


class BittensorChainView:
    """`ChainView` over the live chain: indexes commitments with `CommitWatcher` into the indexer database."""

    def __init__(self, network: str, db_path: Path, *, logger: Any = None) -> None:
        self.network, self.db_path, self.logger = network, db_path, logger
        self._sub: Any = None
        self._src: Any = None

    def __enter__(self) -> BittensorChainView:
        import bittensor as bt

        from livecam.chain.client import BittensorChainSource

        self._src = BittensorChainSource(self.network).__enter__()
        self._sub = bt.Subtensor(self.network)
        self._sub.__enter__()
        return self

    def __exit__(self, *args: object) -> None:
        if self._src is not None:
            self._src.__exit__(*args)
        if self._sub is not None:
            self._sub.__exit__(*args)

    def current_block(self) -> int:
        return int(self._src.current_block())

    def block_hash(self, block: int) -> str:
        import bittensor as bt

        h = self._sub.query(bt.storage.System.BlockHash, [block])
        text = str(h)
        if not text.startswith("0x") or set(text[2:]) <= {"0"}:
            raise RuntimeError(f"no block hash for block {block} (pruned?)")
        return text

    def neurons(self, netuid: int) -> list[IndexedNeuron]:
        return list(self._src.list_neurons(netuid))

    def accepted_commitments(self, netuid: int) -> list[IndexedCommitment]:
        from livecam.chain.watcher import CommitWatcher
        from livecam.obs.indexer import ChainIndexerStore

        with ChainIndexerStore(self.db_path) as store:
            CommitWatcher(self._src, store, logger=self.logger).poll_once(netuid)
            return list(store.list_accepted_commitments())


def live_tape_maker(*, portrait_check: Path | None, counts: Mapping[str, int] | None = None) -> TapeMaker:
    """Tapes through the production path (`livecam.tapes.generate`, scoring mode, resumable)."""
    n = {"screen": 2, "duel": 8, "confirm": 2, **(counts or {})}

    def make(out: Path, window_id: int, seed: str) -> Path:
        from livecam.tapes.generate import main as generate

        tapes = out / "tapes"
        args = [
            "--window-id", str(window_id), "--window-seed", seed, "--out", str(tapes), "--duration", "60",
            "--screens", str(n["screen"]), "--duels", str(n["duel"]), "--confirms", str(n["confirm"]),
            "--for-scoring", "--resume",
        ]  # fmt: skip
        if portrait_check is not None:
            args += ["--portrait-check", str(portrait_check)]
        rc = generate(args)
        if rc != 0 or not (tapes / "tapes_manifest.json").is_file():
            raise RuntimeError(f"tape generation for window {window_id} failed (rc={rc})")
        return tapes

    return make


def config_window_runner(*, logger: Any = None) -> WindowRunner:
    def run(run_cfg: WindowRunConfig, out_dir: Path, tracker: ColdkeyCooldownTracker) -> Any:
        from livecam.scheduler.window_config import run_window_from_config

        return run_window_from_config(run_cfg, out_dir=out_dir, logger=logger, cooldown=tracker)

    return run
