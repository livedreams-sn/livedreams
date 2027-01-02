"""Chain-driven windows: miner commitments → candidates → adapters → tapes → window → published bundle.

One pass (`run_once`, run hourly by `livecam window auto` / livecam-chainloop.timer):

1. index the subnet's commitments (`CommitWatcher`: one artifact per hotkey, schema, duplicates);
2. pick the last **closed** window W (N = 21,600 blocks = 72 h, window 1 starts at F = `FIRST_WINDOW_BLOCK`,
   window W ends at block F + W·N − 1; earlier commitments belong to window 1): nothing to do when it
   is done already; a window interrupted half-way resumes with the same secret and tapes;
3. candidates: the king of the ladder (re-run on the new tapes), the former kings (seats, measured for
   their ladder pay and for a vacant crown), and the accepted commitments made up to W's cut-off without a
   verdict, at most `max_challengers` (`queue_order`: earliest first, one per coldkey before a second one,
   every fourth slot for artifacts that already waited a window; the rest carry over); a coldkey on duel
   cooldown waits; owner hotkeys never run; from window 2 on one model per miner (`fair_queue`);
4. adapters: every candidate's pinned Hugging Face revision is fetched (adapter files only), its manifest
   hash checked against the commitment and the adapter contract linted; a copy goes to the private bucket
   (`artifacts/<hotkey>/<revision>/…`); a broken artifact is rejected without renting anything, a repository
   that cannot be read is skipped (rejected after `MAX_FETCH_WINDOWS` windows) and the next in the queue
   takes its slot; when Hugging Face itself is down the pass fails and the next one retries;
5. the window seed is H(block hash at cut-off ‖ a fresh secret kept in the state directory until it is
   revealed in the bundle; its hash is published while the window is still open, `seed_commitment.json`);
   the tapes are generated from it;
6. the window runs (`run_window_from_config`: sandboxed Lium evaluation, judge, decision, audit, publish);
7. the state takes the decision: the new ladder, record, payout, duel cooldowns; evaluated challengers are
   done for good (one artifact per hotkey), challengers the window could not run or judge stay pending;
   `windows/W/intake.json` publishes who was considered, rejected or carried over and why, and
   `windows/W/calls/` the recorded calls (`livecam.publish.calls`). A failed upload of
   the intake or of `windows/latest.json` is repeated by the next pass.

A window with nobody to evaluate publishes an empty bundle (everything burned) when the last one still pays
somebody: a consolation prize or a departed king is never paid for longer than the window it was decided for.

No key is used here. Anchoring the bundle and setting weights is the signer's job (`livecam validator
sign`), on a host that holds the ops key and recomputes the published bundle before it signs anything.
"""

from __future__ import annotations

import fcntl
import json
import os
import secrets
import shutil
import statistics
import time
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from livecam.common.ids import (
    FAIR_QUEUE_FROM_WINDOW,
    FIRST_WINDOW_BLOCK,
    WINDOW_BLOCKS,
    window_cutoff,
    window_id_for_block,
)
from livecam.common.schemas import ChainCommitV2, WindowBundle
from livecam.miner.adapter_repo import (
    AdapterError,
    RepoFiles,
    declared_hotkey,
    fetch_adapter,
    lint_adapter,
)
from livecam.obs.indexer import IndexedCommitment, IndexedNeuron
from livecam.publish.bundle import BundleVerificationResult, derive_window_seed, make_seed_commitment
from livecam.publish.calls import calls_complete, publish_calls, published_cards
from livecam.publish.launch_bundle import (
    build_launch_bundle,
    publish_launch_window,
    sign_bundle,
    verify_launch_bundle,
    window_prefix,
)
from livecam.publish.report_cards import MinerReportCard
from livecam.scheduler.fair_queue import (
    Account,
    AccountDirectory,
    MinerProgress,
    account_name,
    goes_last,
    learn_accounts,
    measured_rank,
    miner_keys,
    note_progress,
    rank_spread,
    resumes_in,
)
from livecam.scheduler.orchestrator import build_default_price_table
from livecam.scheduler.window import ColdkeyCooldownTracker
from livecam.scheduler.window_config import CandidateConfig, WindowRunConfig
from livecam.scoring.launch import (
    LadderRecord,
    LaunchAuditInputs,
    PayoutRecord,
    WindowDecision,
    decide_window,
)
from livecam.scoring.policy import RatchetObservations, due_ratchets, policy_for_window
from livecam.storage.store import ObjectStore

# superseded: a newer commitment of the same coldkey was evaluated instead (from FAIR_QUEUE_FROM_WINDOW on)
CandidateStatus = Literal["pending", "evaluated", "rejected", "held", "superseded"]
WindowStatus = Literal["running", "done", "failed"]

# Every fourth challenger slot goes to an artifact that already waited a window without a verdict (no free
# GPUs, our failure): neither new commitments nor stuck ones can block the queue for the others.
RETRY_SLOT_EVERY = 4
MAX_FETCH_WINDOWS = 3  # windows a repository may stay unreadable (deleted, private, gated) before rejection
KEEP_LOCAL_WINDOWS = 5  # working files of finished windows kept on the validator's disk (15 days)
MAX_JUDGE_WINDOWS = 5  # windows without a judge verdict before an operator has to look at the artifact
MAX_FETCHES_PER_PASS = 64
MAX_INFRA_FETCH_ERRORS = 3  # in a row: Hugging Face is down, stop asking
ONE_PER_WINDOW = "one model per miner and window: another commitment of this coldkey goes first"
ONE_PER_ACCOUNT = "one model per miner and window: another one of this Hugging Face account runs"
UNDECIDED_OUTCOMES = frozenset({"", "not_scheduled", "judge_unavailable"})
BLOCK_TIME_S = 12.0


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
    attempts: int = 0  # windows that planned this artifact and ended without a verdict
    judge_failures: int = 0  # … because it could not be judged
    fetch_failures: int = 0  # windows in which its repository could not be read
    last_fetch_window: int | None = None
    priority: bool = False  # beat the king but a better one was crowned: challenges the new king first
    names_hotkey: bool = False  # model.json holds this hotkey: the repository's account is the miner's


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
    cutoff_hash: str = ""
    intake: dict[str, Any] = Field(default_factory=dict)  # kept until it is published
    pointers_published: bool = True


class LoopState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: Literal[1] = 1
    netuid: int
    window_blocks: int = WINDOW_BLOCKS
    first_window_block: int | None = None
    last_window_done: int | None = None
    ladder: LadderRecord = Field(default_factory=LadderRecord)
    record: float | None = None
    previous_payout: PayoutRecord | None = None
    cooldown_losses: dict[str, int] = Field(default_factory=dict)
    cooldown_until: dict[str, int] = Field(default_factory=dict)
    candidates: dict[str, CandidateRecord] = Field(default_factory=dict)
    windows: dict[str, WindowRecord] = Field(default_factory=dict)
    ratchet_seen: RatchetObservations = Field(default_factory=RatchetObservations)
    ratchets_due: dict[str, int] = Field(default_factory=dict)  # step id → window its condition was met in
    accounts: dict[str, Account] = Field(default_factory=dict)  # Hugging Face account name → public data
    progress: dict[str, MinerProgress] = Field(default_factory=dict)  # miner key → best rank, pause

    @classmethod
    def load(
        cls, path: Path, *, netuid: int, window_blocks: int, first_block: int | None = None
    ) -> LoopState:
        if not path.is_file():
            return cls(netuid=netuid, window_blocks=window_blocks, first_window_block=first_block)
        state = cls.model_validate_json(path.read_text(encoding="utf-8"))
        old = state.first_window_block
        moved = old is not None and first_block is not None and old != first_block
        if (moved or state.window_blocks != window_blocks) and (
            state.windows or state.last_window_done is not None
        ):
            # the ids would jump: the loop would wait for years ("already done") or evaluate everything again
            raise ValueError(
                f"{path} numbers windows of {state.window_blocks} blocks from block {old}, not "
                f"{window_blocks} from {first_block}: a new numbering needs a migration of the state"
            )
        state.window_blocks = window_blocks
        state.first_window_block = old if first_block is None else first_block
        return state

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

    def invalid_commitments(self) -> dict[str, str]:
        """hotkey → why its commitment was not taken (after `accepted_commitments`)."""
        ...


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
    first_window_block: int = FIRST_WINDOW_BLOCK
    first_window: int = 1  # window 0 is the time before mining opened: never evaluated on its own
    max_challengers: int = 24  # 8 a day; 9 candidates took 2 to 4 h, four at a time
    fair_queue_from: int = FAIR_QUEUE_FROM_WINDOW  # first window with the rules of `fair_queue`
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
    backlog: list[CandidateRecord] = field(default_factory=list)  # the same, in queue order
    waiting: dict[str, str] = field(default_factory=dict)  # hotkey → why it waits (cooldown, not registered)
    fair: bool = False  # the rules of `fair_queue` apply to this window
    last: set[str] = field(default_factory=set)  # hotkeys at the end of the line (new accounts)
    older: dict[str, list[CandidateRecord]] = field(default_factory=dict)  # newest hotkey → older ones
    superseded: dict[str, str] = field(default_factory=dict)  # older hotkey → the one that runs instead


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


def target_window(current_block: int, cfg: LoopConfig) -> int:
    """The last window whose cut-off block has passed."""
    first, n = cfg.first_window_block, cfg.window_blocks
    return window_id_for_block(current_block, first_block=first, window_blocks=n) - 1


def cutoff_block(window_id: int, cfg: LoopConfig) -> int:
    return window_cutoff(window_id, first_block=cfg.first_window_block, window_blocks=cfg.window_blocks)


def queue_order(pending: Sequence[CandidateRecord], last: Collection[str] = ()) -> list[CandidateRecord]:
    """Who is evaluated first. Winners of the last window that were not crowned, then new commitments in
    commit order with every `RETRY_SLOT_EVERY`-th place for artifacts that already waited (longest wait
    first). A second artifact of one coldkey comes after everybody's first, the hotkeys in `last` after
    everybody else."""
    if last:
        back = [r for r in pending if r.hotkey in last and not r.priority]
        ids = {id(r) for r in back}
        return queue_order([r for r in pending if id(r) not in ids]) + queue_order(back)
    winners = sorted((r for r in pending if r.priority), key=lambda r: (r.commit_block, r.hotkey))
    rest = [r for r in pending if not r.priority]
    fresh = sorted((r for r in rest if r.attempts == 0), key=lambda r: (r.commit_block, r.hotkey))
    waited = sorted(
        (r for r in rest if r.attempts > 0),
        key=lambda r: (r.last_window if r.last_window is not None else -1, r.commit_block, r.hotkey),
    )

    def merged(fresh: list[CandidateRecord], waited: list[CandidateRecord]) -> list[CandidateRecord]:
        out: list[CandidateRecord] = []
        fresh, waited = list(fresh), list(waited)
        while fresh or waited:
            retry_turn = len(out) % RETRY_SLOT_EVERY == RETRY_SLOT_EVERY - 1
            out.append(waited.pop(0) if waited and (retry_turn or not fresh) else fresh.pop(0))
        return out

    seen = set()
    first: list[CandidateRecord] = []
    repeats: list[CandidateRecord] = []
    for r in [*winners, *fresh, *waited]:
        (repeats if r.coldkey and r.coldkey in seen else first).append(r)
        seen.add(r.coldkey)
    head = {id(r) for r in first}
    order = [r for r in first if r.priority]
    order += merged([r for r in fresh if id(r) in head], [r for r in waited if id(r) in head])
    order += [r for r in repeats if r.priority]
    order += merged([r for r in fresh if id(r) not in head], [r for r in waited if id(r) not in head])
    return order


def take_commitments(
    state: LoopState, neurons: Sequence[IndexedNeuron], commitments: Sequence[IndexedCommitment]
) -> None:
    """Fold the commitments of registered hotkeys into the state (one per hotkey, the first one)."""
    coldkeys = {n.hotkey: n.coldkey for n in neurons}
    for c in commitments:
        if c.hotkey in state.candidates or c.hotkey not in coldkeys:
            continue
        rec = _record_from_commit(c, coldkeys[c.hotkey])
        if rec is not None:
            state.candidates[c.hotkey] = rec


def requeue(cfg: LoopConfig, hotkey: str, *, reason: str, first: bool, execute: bool) -> dict[str, Any]:
    """Put a model back in the queue after a verdict that was our own mistake, without a new commitment.

    The published window stays as it is (its hash is on chain); the model is evaluated again in the next
    one. `first`: it would have won, so it meets the king before the new commitments (`priority`). The reason
    is public (`windows/queue.json`)."""
    if not reason.strip():
        raise ValueError("a reason is needed: the miner reads it in the public queue")
    with _lock(cfg.state_dir / "chain_loop.lock"):
        state = LoopState.load(
            cfg.state_path, netuid=cfg.netuid, window_blocks=cfg.window_blocks,
            first_block=cfg.first_window_block,
        )  # fmt: skip
        rec = state.candidates.get(hotkey)
        if rec is None:
            raise ValueError(f"{hotkey} is not in the validator's state")
        if hotkey in (state.ladder.king, state.ladder.prev_king, state.ladder.prev_prev_king):
            raise ValueError(f"{hotkey} holds a paid place and is evaluated anyway")
        if rec.status not in ("evaluated", "held", "rejected"):
            raise ValueError(f"{hotkey} is {rec.status}: nothing to undo")
        before = {"status": rec.status, "outcome": rec.outcome, "reason": rec.reason}
        rec.status, rec.priority, rec.reason = "pending", first, reason.strip()[:300]
        rec.attempts = rec.judge_failures = rec.fetch_failures = 0
        if execute:
            state.save(cfg.state_path)
    return {
        "hotkey": hotkey,
        "before": before,
        "after": {"status": rec.status, "priority": rec.priority, "reason": rec.reason},
        "saved": execute,
    }


def _owed(rec: CandidateRecord) -> bool:
    """Put back by `requeue` after our own mistake: only then does a pending artifact have an outcome. A newer
    model of the same miner goes first but does not drop it: it waits for the next window."""
    return rec.status == "pending" and bool(rec.outcome)


def _under_fair_rules(rec: CandidateRecord, cfg: LoopConfig) -> bool:
    """Made after the last window without them: an earlier commitment could not know what model.json needs."""
    return rec.commit_block > cutoff_block(cfg.fair_queue_from - 1, cfg)


def _keys(state: LoopState, rec: CandidateRecord, *, proven: bool) -> list[str]:
    return miner_keys(rec.coldkey, rec.hf_repo, state.accounts, proven=proven)


def _paused(state: LoopState, cfg: LoopConfig, rec: CandidateRecord, window_id: int) -> str:
    # The account it names is enough to wait: a copy of somebody else's repository would only be rejected.
    until = resumes_in(state.progress, _keys(state, rec, proven=_under_fair_rules(rec, cfg)))
    if until <= window_id:
        return ""
    return f"no progress over this miner's best model: the next one is evaluated in window {until}"


def _newest_first(pending: Sequence[CandidateRecord]) -> dict[str, list[CandidateRecord]]:
    """The commitments of each coldkey in the order they are tried: a winner that was not crowned, then the
    newest one (the older ones stand in when it cannot be read or breaks the contract)."""
    groups: dict[str, list[CandidateRecord]] = {}
    for r in pending:
        groups.setdefault(r.coldkey or r.hotkey, []).append(r)
    for group in groups.values():
        group.sort(key=lambda r: (r.priority, r.commit_block, r.hotkey), reverse=True)
    return groups


def plan_window(
    state: LoopState,
    cfg: LoopConfig,
    *,
    window_id: int,
    neurons: Sequence[IndexedNeuron],
    commitments: Sequence[IndexedCommitment],
    cutoff_at: float | None = None,
) -> WindowPlan:
    """Fold new commitments into the state and choose who runs in `window_id` (pure; no I/O). `cutoff_at`:
    the time of the cut-off block, for the age of the Hugging Face accounts."""
    coldkeys = {n.hotkey: n.coldkey for n in neurons}
    cutoff = cutoff_block(window_id, cfg)
    take_commitments(state, neurons, commitments)
    fair = window_id >= cfg.fair_queue_from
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
        elif fair and not rec.priority and (why := _paused(state, cfg, rec, window_id)):
            waiting[rec.hotkey] = why
        else:
            pending.append(rec)
    # A king or seat holder that left the subnet is not evaluated (nothing to pay): the decision drops it.
    king = state.candidates.get(state.ladder.king) if state.ladder.king in coldkeys else None
    seats = [
        state.candidates[h]
        for h in (state.ladder.prev_king, state.ladder.prev_prev_king)
        if h and h in state.candidates and h in coldkeys and h != state.ladder.king
    ]
    taken = {r.hotkey for r in ([king] if king else []) + seats}
    pending = [r for r in pending if r.hotkey not in taken]
    last: set[str] = set()
    older: dict[str, list[CandidateRecord]] = {}
    if fair:
        groups = _newest_first(pending)
        pending = [g[0] for g in groups.values()]
        older = {g[0].hotkey: g[1:] for g in groups.values() if len(g) > 1}
        waiting |= {r.hotkey: ONE_PER_WINDOW for g in older.values() for r in g}
        if cutoff_at is not None:
            last = {r.hotkey for r in pending if goes_last(r.hf_repo, state.accounts, at=cutoff_at)}
    pending = queue_order(pending, last)
    return WindowPlan(
        window_id=window_id,
        cutoff_block=cutoff,
        king=king,
        seats=seats,
        challengers=pending[: cfg.max_challengers],
        carried=[r.hotkey for r in pending[cfg.max_challengers :]],
        backlog=pending[cfg.max_challengers :],
        waiting=waiting,
        fair=fair,
        last=last,
        older=older,
    )


@dataclass
class AdapterReport:
    """What happened to the planned adapters (hotkey → reason)."""

    rejected: dict[str, str] = field(default_factory=dict)  # broken artifact: final
    unreadable: dict[str, str] = field(default_factory=dict)  # repository deleted / private / gated
    infra: dict[str, str] = field(default_factory=dict)  # our side or Hugging Face down: retry


def _repo_unreadable(exc: Exception) -> bool:
    """The repository host answered that this repository or revision is not there for us."""
    return getattr(getattr(exc, "response", None), "status_code", None) in (401, 403, 404, 410)


def _verified_marker(rec: CandidateRecord, cfg: LoopConfig) -> Path:
    return cfg.models_root / rec.hotkey / rec.hf_revision / ".livecam-verified"


def _prepare_one(
    rec: CandidateRecord, cfg: LoopConfig, repo_files: RepoFiles, private_store: ObjectStore | None
) -> None:
    ok_marker = _verified_marker(rec, cfg)
    dest = ok_marker.parent
    if ok_marker.is_file():
        rec.names_hotkey = _names_hotkey(dest, rec.hotkey)
        return
    mirror = f"artifacts/{rec.hotkey}/{rec.hf_revision}/"
    try:
        fetched = fetch_adapter(
            repo_files, rec.hf_repo, rec.hf_revision, dest, expect_manifest=rec.manifest_sha256
        )
    except AdapterError:
        raise
    except Exception:
        if private_store is None or not rec.mirrored:
            raise
        # the validator's own copy of a verified artifact (the manifest is checked again)
        fetched = fetch_adapter(
            _MirrorFiles(private_store, mirror), rec.hf_repo, rec.hf_revision, dest,
            expect_manifest=rec.manifest_sha256,
        )  # fmt: skip
    hotkey = rec.hotkey if _under_fair_rules(rec, cfg) else None
    problems = lint_adapter(fetched.files, declared_gpu_count=rec.gpu_count, hotkey=hotkey)
    if problems:
        raise AdapterError("; ".join(problems))
    if private_store is not None and not rec.mirrored:
        for path, data in fetched.files.items():
            private_store.put_bytes(mirror + path, data)
        rec.mirrored = True
    ok_marker.write_text(rec.manifest_sha256, encoding="utf-8")
    rec.names_hotkey = _names_hotkey(dest, rec.hotkey)


def _names_hotkey(adapter_dir: Path, hotkey: str) -> bool:
    try:
        return declared_hotkey((adapter_dir / "model.json").read_bytes()) == hotkey
    except OSError:
        return False


class _MirrorFiles:
    """`RepoFiles` over the validator's private copy of an artifact."""

    def __init__(self, store: ObjectStore, prefix: str) -> None:
        self._store, self._prefix = store, prefix

    def list_files(self, repo: str, revision: str) -> list[tuple[str, int | None]]:
        return [(k.removeprefix(self._prefix), None) for k in self._store.list_prefix(self._prefix)]

    def read_file(self, repo: str, revision: str, path: str) -> bytes:
        return self._store.get_bytes(self._prefix + path)


def prepare_adapters(
    plan: WindowPlan,
    cfg: LoopConfig,
    repo_files: RepoFiles,
    private_store: ObjectStore | None,
    *,
    state: LoopState,
) -> AdapterReport:
    """Fetch, verify and lint the adapters of the plan (cached per revision); mirror them to the private
    bucket. Candidates that cannot run leave the plan and the next ones of the queue take their slots.

    In a window with the rules of `fair_queue` the repository also proves whose it is, so the account's turn
    and pause are settled here; a repository without the miner's hotkey runs only in a place left free."""
    rep = AdapterReport()

    def ready(rec: CandidateRecord) -> bool:
        try:
            _prepare_one(rec, cfg, repo_files, private_store)
            return True
        except AdapterError as exc:
            rep.rejected[rec.hotkey] = f"artifact rejected: {exc}"[:500]
        except Exception as exc:
            why = f"{type(exc).__name__}: {exc}"[:400]
            if _repo_unreadable(exc):
                rep.unreadable[rec.hotkey] = f"repository or revision not readable (public?): {why}"
            else:
                rep.infra[rec.hotkey] = f"infra: adapter fetch failed: {why}"
        return False

    if plan.king is not None and not ready(plan.king):
        plan.king = None
    plan.seats = [r for r in plan.seats if ready(r)]
    queue = [*plan.challengers, *plan.backlog]
    chosen: list[CandidateRecord] = []
    back = [r for r in queue if r.hotkey in plan.last]
    fetched: set[str] = set()
    busy: set[str] = set()  # accounts whose model runs in this window, proven by its repository
    down = 0

    def full() -> bool:
        return len(chosen) >= cfg.max_challengers or down >= MAX_INFRA_FETCH_ERRORS

    def turn(group: Sequence[CandidateRecord], *, at_end: bool) -> None:
        """Give a miner's place to the first of its commitments that can run."""
        nonlocal down
        for i, rec in enumerate(group):
            if full():
                return
            by_rule = _under_fair_rules(rec, cfg)
            if plan.fair and not rec.priority and busy.intersection(_keys(state, rec, proven=by_rule)):
                plan.waiting[rec.hotkey] = ONE_PER_ACCOUNT
                continue
            if not _verified_marker(rec, cfg).is_file():
                if len(fetched) >= MAX_FETCHES_PER_PASS:
                    return
                fetched.add(rec.hotkey)
            if not ready(rec):
                if rec.hotkey in rep.infra:
                    down += 1
                    return
                continue
            down = 0
            if plan.fair and by_rule and not rec.names_hotkey and not rec.priority and not at_end:
                back.append(rec)
                plan.older[rec.hotkey] = list(group[i + 1 :])
                return
            chosen.append(rec)
            busy.update(_keys(state, rec, proven=rec.names_hotkey) if plan.fair else ())
            plan.waiting.pop(rec.hotkey, None)
            for old in group[i + 1 :]:
                if old.priority or _owed(old):
                    continue
                if (old.commit_block, old.hotkey) < (rec.commit_block, rec.hotkey):
                    plan.superseded[old.hotkey] = rec.hotkey
            return

    for rec in queue:
        if rec.hotkey not in plan.last:
            turn([rec, *plan.older.get(rec.hotkey, ())], at_end=False)
    for rec in queue_order(back):
        turn([rec, *plan.older.get(rec.hotkey, ())], at_end=True)
    out = {r.hotkey for r in chosen} | set(rep.rejected) | set(plan.waiting) | set(plan.superseded)
    plan.waiting = {hk: why for hk, why in plan.waiting.items() if hk not in plan.superseded}
    plan.challengers = chosen
    plan.backlog = [r for r in queue if r.hotkey not in out]
    plan.carried = [r.hotkey for r in plan.backlog]
    return rep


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
            is_carryover=rec.attempts > 0,
            priority_runner_up=rec.priority,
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
        policy=policy_for_window(plan.window_id).version,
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
    void = str(getattr(decision, "outcome", "")) == "void"
    cards = {c.hotkey: c for c in getattr(result, "report_cards", ())}
    crowned = getattr(cards.get(str(getattr(decision, "king", None) or "")), "rank_value", None)
    for rec in plan.challengers:
        card = cards.get(rec.hotkey)
        outcome = str(getattr(card, "outcome", "")) if card is not None else ""
        rec.last_window = plan.window_id
        rec.first_window = rec.first_window if rec.first_window is not None else plan.window_id
        why = str(getattr(card, "outcome_reason", "not run this window"))[:300]
        if outcome in UNDECIDED_OUTCOMES:  # no verdict on the artifact: evaluated in a later window
            rec.attempts += 1
            rec.reason = why
            if outcome == "judge_unavailable" and not void:
                rec.judge_failures += 1
                if rec.judge_failures >= MAX_JUDGE_WINDOWS:
                    rec.status, rec.outcome = "held", outcome
            continue
        for old, newer in plan.superseded.items():
            if newer == rec.hotkey:
                gone = state.candidates[old]
                gone.status = gone.outcome = "superseded"
                gone.last_window, gone.reason = plan.window_id, f"{newer} of the same coldkey ran instead"
        measured = measured_rank(card)
        # a winner's second turn is the same model again: only the first measurement says anything new
        if plan.fair and not void and not rec.priority and measured is not None:
            won = outcome in ("crowned", "won_not_crowned")
            rules = policy_for_window(plan.window_id)
            note_progress(
                state.progress, _keys(state, rec, proven=rec.names_hotkey), window_id=plan.window_id,
                rank=measured, won=won, scale=rules.axes.w_action, spread=rank_spread(card, rules),
            )  # fmt: skip
        confirm = getattr(card, "confirm", None)
        vacant = getattr(confirm, "mode", "") == "vacant_crown"
        # Beat the old king while a better one was crowned: meets the new king next window. With a vacant
        # crown nobody was beaten: everyone who passed was ranked on the same tapes, and the best one won.
        # The exception: a better rank that lost a near-tie to an earlier commitment gets to prove it.
        rank = getattr(card, "rank_value", None)
        lost_tie = crowned is not None and rank is not None and rank > crowned
        if outcome == "won_not_crowned" and (not vacant or lost_tie):
            rec.priority, rec.reason = True, why
            continue
        rec.priority = False
        rec.status = "evaluated"
        rec.outcome = outcome
        rec.reason = why
    state.cooldown_losses = dict(tracker.consecutive_neg_losses)
    state.cooldown_until = dict(tracker.cooldown_until_window)


def note_ratchets(state: LoopState, window_id: int, cards: Sequence[MinerReportCard]) -> None:
    """Record which steps of the public ratchet schedule are due. Nothing is changed here: the owner announces
    a step and releases the new policy version, at least `notice_days` later."""
    seen = state.ratchet_seen
    upd: dict[str, Any] = {"any_king_crowned": seen.any_king_crowned or state.ladder.king is not None}
    faces = [c.face_quality_vs_portrait.get("mean") or 0.0 for c in cards if c.eligible]
    upd["best_face_quality_rel"] = max([seen.best_face_quality_rel, *faces])
    king = next((c for c in cards if c.hotkey == state.ladder.king and c.eligible), None)
    if king is not None:
        done = king.action_capability if king.explicit_capability is None else king.explicit_capability
        upd["best_king_action"] = max(seen.best_king_action, done or 0.0)
        starts = [s.live_start_ms for s in king.sessions if s.live_start_ms is not None]
        # The delay the `av_lag` gate judged (lips closing on p/b/m). `latency_ms_median` is the lag of the
        # mouth/speech correlation, which finds false peaks: 4.5 s for the king of window 1, whose lips were
        # 1.2 s behind in all 12 calls, so the published lag steps never came due.
        lags = [g.value for g in king.gates if g.name == "av_lag" and g.value is not None]
        for name, value in (
            ("best_king_median_lag_ms", statistics.median(lags) if lags else king.latency_ms_median),
            ("best_king_median_live_start_ms", statistics.median(starts) if starts else None),
        ):
            known = [v for v in (getattr(seen, name), value) if v is not None]
            upd[name] = min(known) if known else None
    state.ratchet_seen = seen.model_copy(update=upd)
    for step in due_ratchets(policy_for_window(window_id), state.ratchet_seen):
        state.ratchets_due.setdefault(step.step_id, window_id)


def latest_key(namespace: str | None) -> str:
    """Pointer to the newest published window (the signer starts from it; it re-verifies everything)."""
    return f"{namespace}/windows/latest.json" if namespace else "windows/latest.json"


def _intake_key(cfg: LoopConfig, window_id: int) -> str:
    base = f"windows/{window_id}/intake.json"
    return f"{cfg.namespace}/{base}" if cfg.namespace else base


def seed_commitment_key(namespace: str | None, window_id: int) -> str:
    base = f"windows/{window_id}/seed_commitment.json"
    return f"{namespace}/{base}" if namespace else base


def window_secret(cfg: LoopConfig, window_id: int) -> str:
    """The window's secret from the state directory; created on first use (mode 0600, written atomically: an
    interrupted write must never leave an empty, guessable secret)."""
    path = cfg.secret_path(window_id)
    if path.is_file():
        text = path.read_text(encoding="utf-8").strip()
        if text:
            return text
    path.parent.mkdir(parents=True, exist_ok=True)
    secret = secrets.token_hex(16)
    tmp = path.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(secret)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return secret


def publish_seed_commitment(cfg: LoopConfig, store: ObjectStore, *, window_id: int, block: int) -> None:
    """Publish sha256(secret) of a window that is still open, once: its tapes cannot be chosen afterwards."""
    key = seed_commitment_key(cfg.namespace, window_id)
    if store.exists(key):
        return
    body = {
        "window_id": window_id,
        "cutoff_block": cutoff_block(window_id, cfg),
        "published_at_block": block,
        "seed_commitment": make_seed_commitment(window_secret(cfg, window_id)),
    }
    store.put_bytes(key, json.dumps(body, indent=1).encode(), content_type="application/json")


def queue_key(namespace: str | None = None) -> str:
    return f"{namespace}/windows/queue.json" if namespace else "windows/queue.json"


def publish_queue(cfg: LoopConfig, *, chain: ChainView, store: ObjectStore | None) -> dict[str, Any]:
    """Index the commitments now and publish who is in line and whose commitment is invalid, and why.

    The pass that closes a window reads the chain once per window; the chain keeps only the latest commitment
    of a hotkey. This frequent pass makes the first valid one count ("one artifact per hotkey"), whatever is
    committed over it later, and tells a miner about a broken commitment in minutes, not after 72 h. It takes
    no lock and never writes the loop's state, so it also runs while a window is being evaluated."""
    block = chain.current_block()
    first, n = cfg.first_window_block, cfg.window_blocks
    state = LoopState.load(cfg.state_path, netuid=cfg.netuid, window_blocks=n, first_block=first)
    commits = chain.accepted_commitments(cfg.netuid)
    open_window = max(cfg.first_window, window_id_for_block(block, first_block=first, window_blocks=n))
    neurons = chain.neurons(cfg.netuid)
    uids = {n.hotkey: n.uid for n in neurons}
    take_commitments(state, neurons, commits)
    pending = [r for r in state.candidates.values() if r.status == "pending"]
    later = {r.hotkey for g in _newest_first(pending).values() for r in g[1:]}
    rows = []
    for c in sorted(commits, key=lambda c: (c.block, c.hotkey)):
        if c.hotkey in cfg.owner_hotkeys:
            continue
        own = max(cfg.first_window, window_id_for_block(c.block, first_block=first, window_blocks=n))
        rec = state.candidates.get(c.hotkey)
        note = rec.reason if rec is not None else "not registered"
        if rec is not None and rec.status == "pending" and max(own, open_window) >= cfg.fair_queue_from:
            # what the miner can still change: the account of the repository is checked at the cut-off
            keys = _keys(state, rec, proven=_under_fair_rules(rec, cfg))
            own = max(own, resumes_in(state.progress, keys))
            note = ONE_PER_WINDOW if rec.hotkey in later else note
        rows.append({
            "hotkey": c.hotkey,
            "commit_block": c.block,
            "first_window": own,
            "status": rec.status if rec is not None else "pending",
            "last_window": rec.last_window if rec is not None else None,
            "outcome": rec.outcome if rec is not None else "",
            "note": note,
        })  # fmt: skip
    invalid = chain.invalid_commitments()
    body = {
        "block": block,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "open_window": open_window,
        "cutoff_block": cutoff_block(open_window, cfg),
        "last_window_done": state.last_window_done,
        "commitments": rows,
        "invalid_commitments": invalid,
        # the miners' numbers now: a hotkey that left the subnet has none, its UID can go to somebody else
        "uids": {h: uids[h] for h in dict.fromkeys([*(r["hotkey"] for r in rows), *invalid]) if h in uids},
    }
    if store is not None:
        store.put_bytes(
            queue_key(cfg.namespace), json.dumps(body, indent=1).encode(), content_type="application/json"
        )
    return body


def publish_pointers(cfg: LoopConfig, state: LoopState, store: ObjectStore) -> None:
    """Publish the intake of finished windows and move `latest.json` to the newest bundle. The state remembers
    what is still missing, so an upload that failed is repeated by the next pass."""
    done = {int(w): r for w, r in state.windows.items() if r.status == "done"}
    todo = sorted(w for w, r in done.items() if not r.pointers_published)
    newest = max((w for w, r in done.items() if r.bundle_sha256), default=None)
    for w in todo:
        rec = state.windows[str(w)]
        store.put_bytes(_intake_key(cfg, w), json.dumps(rec.intake, indent=1).encode())
        if w == newest:
            latest = {"window_id": w, "bundle_sha256": rec.bundle_sha256, "outcome": rec.outcome}
            store.put_bytes(latest_key(cfg.namespace), json.dumps(latest).encode())
        rec.pointers_published, rec.intake = True, {}
        state.save(cfg.state_path)


def publish_window_calls(cfg: LoopConfig, state: LoopState, store: ObjectStore) -> dict[str, Any]:
    """Publish the call videos of finished windows whose working files are still here (`publish.calls`). What
    is missing is read from the bucket, not from the state: a failed upload is repeated by the next pass."""
    out: dict[str, Any] = {}
    for key, rec in sorted(state.windows.items(), key=lambda kv: int(kv[0])):
        run_dir = cfg.runs_root / f"w{key}-out"
        if rec.status != "done" or not rec.bundle_sha256 or not run_dir.is_dir():
            continue
        if calls_complete(store, int(key), rec.bundle_sha256, cfg.namespace):
            continue
        done = publish_calls(
            store,
            published_cards(store, int(key), cfg.namespace),
            window_id=int(key),
            run_dir=run_dir,
            tape_roots=[cfg.runs_root / f"w{key}", run_dir / "work"],
            bundle_sha256=rec.bundle_sha256,
            namespace=cfg.namespace,
        )
        out[key] = done.as_dict()
    return out


@dataclass(frozen=True)
class EmptyWindowResult:
    """A window without candidates: same fields as an orchestrated one, nothing evaluated."""

    decision: WindowDecision
    bundle: WindowBundle
    bundle_sha256: str
    publish_prefix: str
    verification: BundleVerificationResult
    report_cards: tuple[Any, ...] = ()


def close_empty_window(
    cfg: LoopConfig,
    state: LoopState,
    store: ObjectStore,
    *,
    window_id: int,
    cutoff_block: int,
    cutoff_hash: str,
    secret: str,
    registered: Sequence[str],
) -> EmptyWindowResult:
    """Decide and publish a window with nobody to evaluate: no king, everything burned."""
    audit = LaunchAuditInputs(
        window_id=window_id,
        cutoff_block_hash=cutoff_hash,
        policy=policy_for_window(window_id),
        ladder_before=state.ladder,
        record_before=state.record,
        registered_at_close=sorted(set(registered)),
        owner_hotkeys=sorted(set(cfg.owner_hotkeys)),
        candidates=[],
        previous_payout=state.previous_payout,
    )
    prices = build_default_price_table(window_id=window_id, cutoff_block=cutoff_block)
    decision = decide_window(audit, prices, derive_window_seed(cutoff_hash, secret))
    bundle, cards, board = build_launch_bundle(
        window_id=window_id, cutoff_block=cutoff_block, revealed_secret=secret, price_table=prices,
        audit=audit, decision=decision, raw_session_results=[], validator_hotkey=cfg.validator_hotkey,
    )  # fmt: skip
    bundle = sign_bundle(bundle)
    check = verify_launch_bundle(bundle, audit)
    sha = ""
    if check.ok:
        sha = publish_launch_window(store, bundle, audit, cards, board, namespace=cfg.namespace)
    return EmptyWindowResult(decision, bundle, sha, window_prefix(window_id, cfg.namespace), check)


def run_once(
    cfg: LoopConfig,
    *,
    chain: ChainView,
    repo_files: RepoFiles,
    tape_maker: TapeMaker,
    window_runner: WindowRunner,
    public_store: ObjectStore | None = None,
    private_store: ObjectStore | None = None,
    accounts: AccountDirectory | None = None,
    execute: bool = True,
) -> PassSummary:
    with _lock(cfg.state_dir / "chain_loop.lock"):
        state = LoopState.load(
            cfg.state_path,
            netuid=cfg.netuid,
            window_blocks=cfg.window_blocks,
            first_block=cfg.first_window_block,
        )
        block = chain.current_block()
        w = target_window(block, cfg)
        warnings: list[str] = []
        calls: dict[str, Any] = {}
        if execute and public_store is not None:
            for what, publish in (
                ("window pointers", lambda: publish_pointers(cfg, state, public_store)),
                (
                    "seed commitment",
                    lambda: publish_seed_commitment(
                        cfg, public_store, window_id=max(w + 1, cfg.first_window), block=block
                    ),
                ),
            ):
                try:
                    publish()
                except Exception as exc:  # the next pass repeats it; never a reason to skip a window
                    warnings.append(f"{what} not published: {type(exc).__name__}: {exc}"[:300])
            calls = _publish_calls(cfg, state, public_store, warnings)
        extra: dict[str, Any] = {"warnings": warnings} if warnings else {}
        if calls:
            extra["calls"] = calls
        if w < cfg.first_window or (state.last_window_done is not None and w <= state.last_window_done):
            return PassSummary(
                "up_to_date", w, {"block": block, "last_window_done": state.last_window_done, **extra}
            )
        neurons = chain.neurons(cfg.netuid)
        if not neurons and (state.ladder.holders() or state.candidates):
            # an empty metagraph is a failed read, never "everybody left": it would depose the king
            return PassSummary("failed", w, {"error": "the chain returned no neurons", **extra})
        commitments = chain.accepted_commitments(cfg.netuid)
        cutoff = cutoff_block(w, cfg)
        if accounts is not None and w >= cfg.fair_queue_from:
            take_commitments(state, neurons, commitments)
            pending = [r for r in state.candidates.values() if r.status == "pending"]
            line = sorted((r for r in pending if r.commit_block <= cutoff), key=lambda r: r.commit_block)
            learn_accounts((account_name(r.hf_repo) for r in line), state.accounts, accounts)
        plan = plan_window(
            state, cfg, window_id=w, neurons=neurons, commitments=commitments,
            cutoff_at=time.time() - (block - cutoff) * BLOCK_TIME_S,
        )  # fmt: skip
        king_planned = plan.king.hotkey if plan.king is not None else None
        seats_planned = {r.hotkey for r in plan.seats}
        adapters = prepare_adapters(plan, cfg, repo_files, private_store, state=state)
        for hk, why in adapters.unreadable.items():
            rec = state.candidates[hk]
            rec.reason = why
            if rec.last_fetch_window != w:
                rec.last_fetch_window, rec.fetch_failures = w, rec.fetch_failures + 1
            if rec.fetch_failures >= MAX_FETCH_WINDOWS and rec.status == "pending":
                n = rec.fetch_failures
                adapters.rejected[hk] = f"artifact rejected: not readable in {n} windows; {why}"
        for hk, why in adapters.rejected.items():
            rec = state.candidates[hk]
            if rec.status == "pending":
                rec.status, rec.outcome, rec.reason, rec.last_window = "rejected", "rejected", why, w
        plan.backlog = [r for r in plan.backlog if r.hotkey not in adapters.rejected]
        plan.carried = [r.hotkey for r in plan.backlog]
        intake: dict[str, Any] = {
            "window_id": w,
            "cutoff_block": plan.cutoff_block,
            "block": block,
            "king": plan.king.hotkey if plan.king else None,
            "seats": [r.hotkey for r in plan.seats],
            "challengers": [r.hotkey for r in plan.challengers],
            "carried_over": plan.carried,
            "waiting": plan.waiting,
            "superseded": plan.superseded,
            "invalid_commitments": chain.invalid_commitments(),
            "rejected": {**adapters.infra, **adapters.unreadable, **adapters.rejected},
        }
        holders_down = [h for h in adapters.infra if h == king_planned or h in seats_planned]
        if holders_down or (adapters.infra and not plan.challengers and plan.king is None):
            # Hugging Face or our store is down. Running without the king would hand its crown over, and
            # closing the window would skip the queue: retry in the next pass.
            state.save(cfg.state_path)
            why = next(iter(adapters.infra.values()))
            return PassSummary("failed", w, {"error": why, **intake, **extra})
        nothing = plan.king is None and not plan.challengers and not plan.seats
        if not execute:
            state.save(cfg.state_path)
            return PassSummary("nothing_to_run" if nothing else "ran", w, {**intake, **extra})
        still_paid = state.ladder.king is not None or bool(
            state.previous_payout is not None and state.previous_payout.pay
        )
        if nothing and (public_store is None or not still_paid):
            state.last_window_done = w
            state.windows[str(w)] = WindowRecord(
                status="done", cutoff_block=plan.cutoff_block, started_at=time.time(),
                finished_at=time.time(), outcome="nothing_to_run", intake=intake,
                pointers_published=public_store is None,
            )  # fmt: skip
            state.save(cfg.state_path)
            return _finish(cfg, state, public_store, PassSummary("nothing_to_run", w, {**intake, **extra}))

        before = state.windows.get(str(w))
        rec_w = WindowRecord(
            status="running", cutoff_block=plan.cutoff_block, started_at=time.time(),
            king=intake["king"], challengers=intake["challengers"], seats=intake["seats"],
            cutoff_hash=before.cutoff_hash if before is not None else "",
        )  # fmt: skip
        state.windows[str(w)] = rec_w
        state.save(cfg.state_path)
        tracker = state.cooldown()
        result: Any
        try:
            secret = window_secret(cfg, w)
            rec_w.cutoff_hash = cutoff_hash = rec_w.cutoff_hash or chain.block_hash(plan.cutoff_block)
            registered = [n.hotkey for n in neurons]
            if nothing and public_store is not None:
                result = close_empty_window(
                    cfg, state, public_store, window_id=w, cutoff_block=plan.cutoff_block,
                    cutoff_hash=cutoff_hash, secret=secret, registered=registered,
                )  # fmt: skip
            else:
                tapes_dir = tape_maker(cfg.runs_root / f"w{w}", w, derive_window_seed(cutoff_hash, secret))
                run_cfg = window_config(
                    plan, cfg, state, tapes_dir=tapes_dir, cutoff_hash=cutoff_hash, secret=secret,
                    registered=registered,
                )  # fmt: skip
                result = window_runner(run_cfg, cfg.runs_root / f"w{w}-out", tracker)
        except Exception as exc:
            rec_w.status, rec_w.error, rec_w.finished_at = (
                "failed",
                f"{type(exc).__name__}: {exc}"[:500],
                time.time(),
            )
            state.save(cfg.state_path)
            return PassSummary("failed", w, {"error": rec_w.error, **intake, **extra})
        verification = getattr(result, "verification", None)
        if verification is not None and not getattr(verification, "ok", False):
            rec_w.status, rec_w.finished_at = "failed", time.time()
            rec_w.error = f"bundle audit failed: {list(getattr(verification, 'errors', []))[:3]}"[:500]
            state.save(cfg.state_path)
            return PassSummary("failed", w, {"error": rec_w.error, **intake, **extra})
        apply_result(state, plan, result, tracker)
        real_cards = [c for c in getattr(result, "report_cards", ()) if isinstance(c, MinerReportCard)]
        note_ratchets(state, w, real_cards)
        if state.ratchets_due:
            extra["ratchets_due_since_window"] = dict(state.ratchets_due)
        bundle = getattr(result, "bundle", None)
        rec_w.status, rec_w.finished_at = "done", time.time()
        rec_w.outcome = str(getattr(bundle, "outcome", ""))
        rec_w.bundle_sha256 = str(getattr(result, "bundle_sha256", ""))
        rec_w.publish_prefix = str(getattr(result, "publish_prefix", ""))
        intake["outcome"] = rec_w.outcome
        rec_w.intake, rec_w.pointers_published = intake, public_store is None
        state.last_window_done = w
        state.save(cfg.state_path)
        done = PassSummary(
            "nothing_to_run" if nothing else "ran",
            w,
            {"outcome": rec_w.outcome, "bundle_sha256": rec_w.bundle_sha256, **intake, **extra},
        )
        return _finish(cfg, state, public_store, done)


def prune_runs(cfg: LoopConfig, state: LoopState) -> list[str]:
    """Delete the local working files (tapes, recordings: over 1 GB a window) of windows finished long ago.
    The recordings and verdicts stay in the private bucket, the decision in the public one."""
    removed = []
    for key, rec in state.windows.items():
        if rec.status != "done" or (state.last_window_done or 0) - int(key) < KEEP_LOCAL_WINDOWS:
            continue
        for d in (cfg.runs_root / f"w{key}", cfg.runs_root / f"w{key}-out"):
            if d.is_dir() and not d.is_symlink():
                shutil.rmtree(d, ignore_errors=True)
                removed.append(d.name)
    return removed


def _publish_calls(
    cfg: LoopConfig, state: LoopState, store: ObjectStore, warnings: list[str]
) -> dict[str, Any]:
    """The videos explain a decision, they are no part of it: a failure is a warning and tried again."""
    try:
        return publish_window_calls(cfg, state, store)
    except Exception as exc:
        warnings.append(f"call videos not published: {type(exc).__name__}: {exc}"[:300])
        return {}


def _finish(
    cfg: LoopConfig, state: LoopState, store: ObjectStore | None, summary: PassSummary
) -> PassSummary:
    if store is not None:
        try:
            publish_pointers(cfg, state, store)
        except Exception as exc:  # the window is done and saved; the next pass publishes the pointers
            summary.detail.setdefault("warnings", []).append(
                f"window pointers not published: {type(exc).__name__}: {exc}"[:300]
            )
        warnings: list[str] = []
        if calls := _publish_calls(cfg, state, store, warnings):
            summary.detail["calls"] = {**summary.detail.get("calls", {}), **calls}
        if warnings:
            summary.detail.setdefault("warnings", []).extend(warnings)
        if removed := prune_runs(cfg, state):
            summary.detail["pruned"] = removed
    return summary


# ------------------------------------------------------------------------------------- production wiring


class BittensorChainView:
    """`ChainView` over the live chain: indexes commitments with `CommitWatcher` into the indexer database."""

    def __init__(self, network: str, db_path: Path, *, logger: Any = None, snapshots: bool = True) -> None:
        self.network, self.db_path, self.logger, self.snapshots = network, db_path, logger, snapshots
        self._sub: Any = None
        self._src: Any = None
        self._invalid: dict[str, str] = {}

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
        # finalized, not best: the cut-off block's hash seeds the tapes, and a block that is not final can
        # still be replaced by another one
        return int(self._sub.finalized_block)

    def block_hash(self, block: int) -> str:
        # not `System.BlockHash`: that storage keeps the last 2400 blocks (8 h) only, and the cut-off block of
        # a window is up to 24 h old when a late or repeated pass reads it
        info = self._sub.block_info(block)
        text = str(getattr(info, "hash", "") or "")
        if len(text) != 66 or not text.startswith("0x") or set(text[2:]) <= {"0"}:
            raise RuntimeError(f"no block hash for block {block}")
        return text

    def neurons(self, netuid: int) -> list[IndexedNeuron]:
        return list(self._src.list_neurons(netuid))

    def accepted_commitments(self, netuid: int) -> list[IndexedCommitment]:
        from livecam.chain.watcher import CommitWatcher
        from livecam.obs.indexer import ChainIndexerStore

        with ChainIndexerStore(self.db_path) as store:
            polled = CommitWatcher(self._src, store, logger=self.logger).poll_once(
                netuid, snapshot=self.snapshots
            )
            self._invalid = polled.rejected
            return list(store.list_accepted_commitments())

    def invalid_commitments(self) -> dict[str, str]:
        return dict(self._invalid)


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
