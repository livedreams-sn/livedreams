"""Launch-policy window decision: standings, duels, crown, ladder and payout (pure, auditable).

The orchestrator collects `CandidateRecord`s (evidence of every session) and calls the same functions that
`decide_window` uses at close, so verify-bundle recomputes the exact decision from the published audit inputs.

Fixes over the developer's crown logic (sim/FINDINGS.md):
- K1/K3: the king is re-gated every window; a session failing any gate scores 0 everywhere; a king that is not
  eligible this window loses the crown (no king → burn).
- Gate rule over a set of sessions (2026-12-20): a safety gate (content hard ban, canned clips, protocol
  fault) failing on ANY session fails the set; every other gate is satisfied when at least
  `gates.min_clean_session_share` of the sessions pass every gate. Failed sessions still score 0 in the
  ranking mean (reliability stays in the rank); the eligibility floors use the mean over clean sessions.
- K2: ladder places (15 % / 5 %) are paid only to seat holders whose sessions pass the gate rule this window.
- K4: no "no axis worse than the king by 0.05" rule; per-axis floors (`eligibility.axis_floors`) instead.
- K5: one ranking value everywhere — screening order, duel statistic, multi-winner crowning — including cost.
- Cost credit for n_streams > 1 only after a verified concurrent-stream run (P0-1); over-cap setups are
  rejected, never scored with a neutral E (P0-2).
- Judge failures exclude sessions instead of failing them (P1-5); low judge coverage voids the window.
- A session lost on the validator's side never decides against a miner: a set whose missing sessions could
  have changed the verdict is `undecided` (challenger carried over; king and seats held with their previous
  pay, at most `MAX_UNVERIFIED_WINDOWS` windows in a row). No duel is decided without a measured king.
- Idle stop (policies from 2026-12-29): a challenger that performs no request in its first judged calls is
  not measured any further: outcome `no_action`, no crown and no consolation.
- A vacant crown goes to the best of the confirmed challengers and the former kings that pass every gate this
  window, so a king that missed the clean-session share once can come back.
"""

from __future__ import annotations

import hashlib
import math
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field

from livecam.common.optional_fields import OmitUnset
from livecam.common.schemas import PriceTable
from livecam.judges.rubric_v4 import credited_score
from livecam.pricing.formula import quote_setup
from livecam.scoring.policy import (
    AXES,
    PolicyConfig,
    action_term,
    clamp01,
    cost_penalty,
    duel_delta,
    king_pay_fraction,
    moves_ramp,
    pay_scale,
    rank_value,
)
from livecam.scoring.session_score import Phase, SessionEvidence, SessionScore, score_session

Role = Literal["king", "challenger", "seat"]
TAPE_GROUP: dict[Phase, str] = {
    "screen": "screen",
    "king": "duel",
    "duel": "duel",
    "seat": "duel",
    "confirm": "confirm",
    "replica": "replica",
}

# A king or seat holder the validator could not measure is held for this many windows in a row.
MAX_UNVERIFIED_WINDOWS = 2  # 6 days: a second window, a second chance to rent a node
# Fewer measured sessions (or tapes measured on both sides of a duel) than this share decide nothing.
MIN_MEASURED_SHARE = 0.5

HolderStatus = Literal["eligible", "unverified", "ineligible"]

Outcome = Literal[
    "crowned",
    "king_retained",
    "king_deposed",
    "won_not_crowned",
    "failed_confirm",
    "lost_duel",
    "failed_gate",
    "below_screen_floor",
    "no_action",
    "not_scheduled",
    "ineligible",
    "judge_unavailable",
    "rejected",
    "seat",
]


class StreamCheck(BaseModel):
    """Result of running the declared number of concurrent streams (`run_multistream_replay`)."""

    model_config = ConfigDict(extra="forbid")

    declared: int = Field(ge=1, le=8)
    verified: bool = False  # the concurrent run actually happened
    passed: bool = False
    per_stream_fps: list[float] = Field(default_factory=list)
    overlap_ratio: float | None = None
    reason: str = ""


class CandidateRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hotkey: str
    coldkey: str
    artifact_hash: str
    commit_block: int
    gpu_model: str
    gpu_count: int = Field(ge=1, le=8)
    n_streams: int = Field(default=1, ge=1, le=8)
    roles: list[Role]
    is_carryover: bool = False
    priority_runner_up: bool = False
    stream_check: StreamCheck | None = None
    # Node performance probes of every rental for this candidate (`livecam.nodes.probe` summaries, incl. nodes
    # that failed and were replaced). Informational: never an input of the decision.
    node_probes: list[dict[str, Any]] = Field(default_factory=list)
    # Evaluator crash / timeout outside any session (recorded, never fatal for the window). "infra" = our side
    # (rental unavailable, validator bug): a king is then kept unverified, a challenger carried over;
    # "miner" = the artifact broke the protocol / crashed / hung: counts against the miner.
    error: str = ""
    error_kind: Literal["", "infra", "miner"] = ""
    sessions: list[SessionEvidence] = Field(default_factory=list)


class LadderRecord(OmitUnset):
    model_config = ConfigDict(extra="forbid")

    king: str | None = None
    prev_king: str | None = None
    prev_prev_king: str | None = None
    king_crowned_window: int = 0
    # Consecutive windows a king / seat holder could not be measured because of the validator's side.
    unverified: dict[str, int] = Field(default_factory=dict)
    # Windows so far in which a king was measured and paid: the position on the pay ramp. None = never counted
    # (policies without a ramp).
    paid_windows: int | None = Field(default=None, ge=0)

    OMIT_IF_NONE: ClassVar[frozenset[str]] = frozenset({"paid_windows"})

    def holders(self) -> list[str]:
        """King, previous king, the one before (present ones, in ladder order)."""
        seats = (self.king, self.prev_king, self.prev_prev_king)
        return list(dict.fromkeys(h for h in seats if h))


class PayoutRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pay: dict[str, float] = Field(default_factory=dict)
    burned: float = Field(ge=0.0, le=1.0)
    burn_hotkey: str


class LaunchAuditInputs(BaseModel):
    """Everything verify-bundle needs to recompute the window decision on a CPU."""

    model_config = ConfigDict(extra="forbid")

    format: Literal["launch-v1"] = "launch-v1"
    window_id: int
    cutoff_block_hash: str
    policy: PolicyConfig
    ladder_before: LadderRecord
    record_before: float | None = None
    registered_at_close: list[str]
    owner_hotkeys: list[str] = Field(default_factory=list)
    banned_hotkeys: list[str] = Field(default_factory=list)
    candidates: list[CandidateRecord]
    duelists: list[str] = Field(default_factory=list)
    n_resamples: int = Field(default=2000, ge=100)
    previous_payout: PayoutRecord | None = None
    # Confirm tapes of the window: the duel stage stops a duelist that cannot reach the clean-session share
    # even if every confirm tape passed (None: only safety gates stop a duelist).
    confirm_tapes: int | None = Field(default=None, ge=0)


# ---------------------------------------------------------------------------
# Aggregates
# ---------------------------------------------------------------------------


class FailedSession(BaseModel):
    """Which counted session failed which gates (report cards / leaderboard)."""

    model_config = ConfigDict(extra="forbid")

    phase: str
    tape_id: str
    stream: int = 0
    failed_gates: list[str]
    safety: bool = False  # a safety gate failed: the whole set fails


class Aggregate(OmitUnset):
    """Candidate value over a set of sessions; `rank` is THE ranking value (incl. cost).

    `q_non_action`, `action`, `axes` and `rank` average every counted session, failed ones at 0 (K3);
    `*_clean` average the clean sessions only and carry the eligibility floors.
    """

    model_config = ConfigDict(extra="forbid")

    n_sessions: int
    n_counted: int
    gates_ok: bool  # the gate rule: no safety gate failed and clean share >= gates.min_clean_session_share
    q_non_action: float
    action: float
    rank: float
    axes: dict[str, float]
    failed_gates: list[str]
    n_clean: int = 0
    clean_share: float = 0.0
    min_clean_share: float = 1.0
    safety_failed_gates: list[str] = Field(default_factory=list)
    q_non_action_clean: float = 0.0
    action_clean: float = 0.0
    axes_clean: dict[str, float] = Field(default_factory=dict)
    gate_pass_share: dict[str, float] = Field(default_factory=dict)  # per gate, over counted sessions
    failed_sessions: list[FailedSession] = Field(default_factory=list)
    # Sessions lost on the validator's side (infra, judge) could have changed the verdict: decide nothing.
    undecided: bool = False
    # Share of the explicit requests performed, over all of them in the counted sessions (a failed session
    # performed none). None: a policy that does not pay by it.
    explicit: float | None = None

    OMIT_IF_NONE: ClassVar[frozenset[str]] = frozenset({"explicit"})

    @property
    def too_few_measured(self) -> bool:
        return self.n_counted < MIN_MEASURED_SHARE * self.n_sessions

    def undecided_reason(self) -> str:
        return (
            f"only {self.n_counted} of {self.n_sessions} sessions could be measured "
            "(validator side): not decided this window"
        )

    def gate_rule_reason(self) -> str:
        """Why the set fails the gate rule ("" when it passes)."""
        if self.gates_ok:
            return ""
        if self.safety_failed_gates:
            return "failed safety gates: " + ", ".join(self.safety_failed_gates)
        if self.n_counted == 0:
            return "no counted sessions"
        return (
            f"clean sessions {self.n_clean}/{self.n_counted} = {self.clean_share:.3f} < "
            f"{self.min_clean_share:.2f} (failed gates: {', '.join(self.failed_gates)})"
        )


class DuelRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["duel", "confirm"]
    mode: Literal["vs_king", "vacant_crown"]
    outcome: Literal["won", "lost", "failed_gate", "ineligible", "judge_unavailable"]
    n_tapes: int = 0
    delta: float = 0.0
    mean: float | None = None
    lcb: float | None = None
    ucb: float | None = None
    reason: str = ""


class SetupQuote(BaseModel):
    model_config = ConfigDict(extra="forbid")

    eligible: bool
    reason: str
    credited_streams: int
    cost_per_stream_usd_hr: float
    cost_penalty: float
    e_factor: float = 0.0  # developer's multiplicative E (TZ §7.4), reported only


class CandidateStanding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hotkey: str
    roles: list[Role]
    setup: SetupQuote
    screen: Aggregate | None = None
    main: Aggregate | None = None
    overall: Aggregate | None = None
    eligible: bool = False
    eligibility_reasons: list[str] = Field(default_factory=list)
    duel: DuelRecord | None = None
    confirm: DuelRecord | None = None
    outcome: Outcome = "ineligible"
    outcome_reason: str = ""
    pay: float = 0.0


class WindowDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    outcome: Literal["king", "no_king", "void"]
    reason: str
    king: str | None
    ladder_after: LadderRecord
    pay: dict[str, float]
    burned: float
    pay_scale: float = 1.0  # launch ramp: the part of every payout paid in this window
    burn_hotkey: str
    weights: dict[str, float]
    record_after: float | None
    record_bonus_to: str | None = None
    judge_coverage: float
    standings: dict[str, CandidateStanding]


# ---------------------------------------------------------------------------
# Paired bootstrap of the ranking statistic
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Cells:
    """Per-tape segment components (q_non_action, action) of one side."""

    qna: tuple[tuple[float, ...], ...]
    act: tuple[tuple[float, ...], ...]


def _seed_int(seed: str) -> int:
    return int.from_bytes(hashlib.sha256(seed.encode("utf-8")).digest()[:16], "big")


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 1:
        return float(sorted_vals[0])
    pos = max(0.0, min(1.0, q)) * (n - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _stat(qna_sum: float, act_sum: float, n: int, w_d: float, policy: PolicyConfig) -> float:
    return (1.0 - w_d) * (qna_sum / n) + w_d * action_term(act_sum / n, policy)


def paired_rank_bootstrap(
    king: _Cells,
    chal: _Cells,
    *,
    king_cost_pen: float,
    chal_cost_pen: float,
    policy: PolicyConfig,
    seed: str,
    n_resamples: int,
    num_hypotheses: int = 1,
) -> tuple[float, float, float]:
    """Two-level paired block bootstrap (tapes, then segments) of Δrank = rank(challenger) − rank(king).

    The statistic is the ranking value itself (saturation applied after averaging), so the duel decides on
    exactly the number that crowns. Pure stdlib + SHA-256 seed: bit-identical on any CPU.
    """
    n_t = len(king.qna)
    if n_t == 0 or n_t != len(chal.qna):
        raise ValueError("paired bootstrap needs the same non-empty set of tapes on both sides")
    w_d = policy.axes.w_action
    cost_diff = chal_cost_pen - king_cost_pen

    def full(c: _Cells) -> float:
        n = sum(len(s) for s in c.qna)
        return _stat(sum(map(sum, c.qna)), sum(map(sum, c.act)), n, w_d, policy)

    observed = full(chal) - full(king) - cost_diff
    rng = random.Random(_seed_int(seed))
    rr = rng.randrange
    samples: list[float] = []
    for _ in range(n_resamples):
        kq = ka = cq = ca = 0.0
        cnt = 0
        for _t in range(n_t):
            t = rr(n_t)
            m = len(king.qna[t])
            for _s in range(m):
                s = rr(m)
                kq += king.qna[t][s]
                ka += king.act[t][s]
                cq += chal.qna[t][s]
                ca += chal.act[t][s]
            cnt += m
        samples.append(_stat(cq, ca, cnt, w_d, policy) - _stat(kq, ka, cnt, w_d, policy) - cost_diff)
    samples.sort()
    a = policy.ranking.alpha / max(1, num_hypotheses)
    return (
        round(observed, 6),
        round(_quantile(samples, a / 2.0), 6),
        round(_quantile(samples, 1 - a / 2.0), 6),
    )


# ---------------------------------------------------------------------------
# Decision context (shared by the orchestrator in flight and by verify-bundle)
# ---------------------------------------------------------------------------


class DecisionContext:
    def __init__(
        self,
        *,
        policy: PolicyConfig,
        price_table: PriceTable,
        window_id: int,
        window_seed: str,
        ladder_before: LadderRecord,
        n_resamples: int,
        registered: Iterable[str],
        owner_hotkeys: Iterable[str] = (),
        banned_hotkeys: Iterable[str] = (),
        confirm_tapes: int | None = None,
    ) -> None:
        self.policy = policy
        self.confirm_tapes = confirm_tapes
        self.price_table = price_table
        self.window_id = window_id
        self.window_seed = window_seed
        self.ladder_before = ladder_before
        self.n_resamples = n_resamples
        self.registered = set(registered)
        self.owners = set(owner_hotkeys)
        self.banned = set(banned_hotkeys)
        self._scores: dict[str, SessionScore] = {}

    # -- sessions ----------------------------------------------------------
    def score(self, ev: SessionEvidence) -> SessionScore:
        key = f"{ev.hotkey}|{ev.phase}|{ev.tape_id}|{ev.stream}|{ev.session_id}"
        sc = self._scores.get(key)
        if sc is None:
            sc = score_session(ev, self.policy)
            self._scores[key] = sc
        return sc

    def idle_calls(self, rec: CandidateRecord) -> int:
        """Judged calls of a candidate that performs nothing: 0 as soon as one request was performed (or when
        no call was judged). Calls that failed a gate count too: the judge saw them."""
        n = 0
        for ev in rec.sessions:
            scores = ev.judge.credited_directive_scores() if ev.judge is not None and ev.judge.ok else {}
            judged = [v for v in scores.values() if v is not None]
            if any(v > 0.0 for v in judged):
                return 0
            n += bool(judged)
        return n

    def idle_stop_reason(self, rec: CandidateRecord) -> str:
        """Why this challenger is stopped for performing nothing ("" = it is not)."""
        need = self.policy.eligibility.idle_stop_calls
        n = self.idle_calls(rec) if need is not None else 0
        if need is None or n < need:
            return ""
        return f"no request performed in {n} judged calls: stopped, nothing to pay for"

    def scored(self, rec: CandidateRecord, groups: set[str]) -> list[tuple[SessionEvidence, SessionScore]]:
        return [(ev, self.score(ev)) for ev in rec.sessions if TAPE_GROUP[ev.phase] in groups]

    # -- setup / cost --------------------------------------------------------
    def setup_quote(self, rec: CandidateRecord) -> SetupQuote:
        sc = rec.stream_check
        if rec.n_streams > 1 and sc is not None and sc.verified and not sc.passed:
            return SetupQuote(
                eligible=False,
                reason=f"declared n_streams={rec.n_streams} failed the concurrent-stream run: {sc.reason}",
                credited_streams=1,
                cost_per_stream_usd_hr=0.0,
                cost_penalty=0.0,
            )
        verified = sc is not None and sc.verified and sc.passed
        credited = rec.n_streams if (verified or not self.policy.ranking.require_verified_streams) else 1
        entry = self.price_table.models.get(rec.gpu_model)
        q = quote_setup(
            gpu_model=rec.gpu_model,
            gpu_count=rec.gpu_count,
            n_streams=credited,
            price_usd_hr=entry.price_usd_hr if entry is not None else None,
            ref_price_usd_hr=self.price_table.ref_price_usd_hr,
            gpus_listed=entry.gpus_listed if entry is not None else None,
        )
        if entry is None or not entry.eligible or not q.eligible:
            why = (
                q.reason
                if entry is not None and entry.eligible
                else f"GPU model {rec.gpu_model!r} not eligible"
            )
            return SetupQuote(
                eligible=False,
                reason=why,
                credited_streams=credited,
                cost_per_stream_usd_hr=q.cost_per_stream_hr,
                cost_penalty=0.0,
            )
        note = "" if credited == rec.n_streams else f"n_streams={rec.n_streams} not verified, credited 1"
        return SetupQuote(
            eligible=True,
            reason=note or "eligible",
            credited_streams=credited,
            cost_per_stream_usd_hr=q.cost_per_stream_hr,
            cost_penalty=round(
                cost_penalty(q.cost_per_stream_hr, self.price_table.ref_price_usd_hr, self.policy), 6
            ),
            e_factor=float(q.e_factor or 0.0),
        )

    # -- aggregates ------------------------------------------------------------
    def aggregate(self, rec: CandidateRecord, groups: set[str], cost_pen: float) -> Aggregate | None:
        rows = self.scored(rec, groups)
        if not rows:
            return None
        g = self.policy.gates
        min_share = g.screen_min_clean_session_share if groups == {"screen"} else g.min_clean_session_share
        counted_rows = [(ev, s) for ev, s in rows if s.counted]
        counted = [s for _, s in counted_rows]
        failed = sorted({g for _, s in rows for g in s.failed_gates if s.status == "failed"})
        safety = sorted({g for _, s in rows for g in s.safety_failed_gates})
        failed_sessions = [
            FailedSession(
                phase=ev.phase,
                tape_id=ev.tape_id,
                stream=ev.stream,
                failed_gates=list(s.failed_gates),
                safety=bool(s.safety_failed_gates),
            )
            for ev, s in counted_rows
            if s.status == "failed"
        ]
        if not counted:
            return Aggregate(
                n_sessions=len(rows),
                n_counted=0,
                gates_ok=False,
                q_non_action=0.0,
                action=0.0,
                rank=0.0,
                axes=dict.fromkeys(AXES, 0.0),
                failed_gates=failed,
                min_clean_share=min_share,
                safety_failed_gates=safety,
                axes_clean=dict.fromkeys(AXES, 0.0),
                undecided=not safety,
            )
        clean = [s for s in counted if s.status == "ok"]
        clean_share = len(clean) / len(counted)
        gates_ok = not safety and clean_share + 1e-9 >= min_share
        lost = len(rows) - len(counted)
        reachable = (len(clean) + lost) / len(rows) + 1e-9 >= min_share
        undecided = (
            not safety
            and lost > 0
            and (len(counted) < MIN_MEASURED_SHARE * len(rows) if gates_ok else reachable)
        )
        qna, act, axes = _means(counted)
        qna_c, act_c, axes_c = _means(clean)
        return Aggregate(
            n_sessions=len(rows),
            n_counted=len(counted),
            gates_ok=gates_ok,
            q_non_action=round(qna, 6),
            action=round(act, 6),
            rank=round(rank_value(qna, act, cost_pen, self.policy), 6) if gates_ok else 0.0,
            axes=axes,
            failed_gates=failed,
            n_clean=len(clean),
            clean_share=round(clean_share, 6),
            min_clean_share=min_share,
            safety_failed_gates=safety,
            q_non_action_clean=round(qna_c, 6),
            action_clean=round(act_c, 6),
            axes_clean=axes_c,
            gate_pass_share=_gate_pass_share(counted),
            failed_sessions=failed_sessions,
            undecided=undecided,
            explicit=_explicit_share(counted_rows) if self.policy.pay.explicit_only else None,
        )

    def eligibility(self, agg: Aggregate | None, setup: SetupQuote, hotkey: str) -> list[str]:
        """Reasons the candidate may NOT hold the crown (empty list = eligible)."""
        e = self.policy.eligibility
        why: list[str] = []
        if not setup.eligible:
            why.append(f"setup rejected: {setup.reason}")
        if hotkey not in self.registered:
            why.append("not registered at window close")
        if hotkey in self.banned:
            why.append("banned")
        if hotkey in self.owners:
            why.append("owner hotkey")
        if agg is None or agg.n_counted == 0:
            why.append("no judged sessions on duel/confirm tapes")
            return why
        if agg.undecided:
            why.append(agg.undecided_reason())
            return why
        if not agg.gates_ok:
            why.append(agg.gate_rule_reason())
            return why
        # floors on the CLEAN sessions: a capable but flaky model stays eligible and ranks lower
        if agg.q_non_action_clean + 1e-12 < e.min_non_action_quality:
            why.append(
                f"non-action quality {agg.q_non_action_clean:.3f} (clean sessions) < "
                f"{e.min_non_action_quality}"
            )
        if self.policy.pay.explicit_only:
            # about 40 % of the requests are gestures: counted in, a model that only waves would pass
            if (agg.explicit or 0.0) + 1e-12 < e.action_floor:
                why.append(f"explicit requests {agg.explicit or 0.0:.3f} < floor {e.action_floor}")
        elif agg.action_clean + 1e-12 < e.action_floor:
            why.append(f"action {agg.action_clean:.3f} (clean sessions) < floor {e.action_floor}")
        for ax, floor in sorted(e.axis_floors.items()):
            v = agg.axes_clean.get(ax, 0.0)
            if v + 1e-12 < floor:
                why.append(f"axis {ax} {v:.3f} (clean sessions) < floor {floor}")
        return why

    def holder_status(self, rec: CandidateRecord | None, setup: SetupQuote | None) -> HolderStatus:
        """May the current king (or a seat holder) keep its place on this window's evidence? "unverified" =
        our side failed to measure it: the crown is held, but only `MAX_UNVERIFIED_WINDOWS` in a row."""
        if rec is None or setup is None:
            return "ineligible"
        agg = self.aggregate(rec, {"duel", "confirm"}, setup.cost_penalty)
        if not self.eligibility(agg, setup, rec.hotkey):
            return "eligible"
        blocked = rec.hotkey in self.banned or rec.hotkey in self.owners or rec.hotkey not in self.registered
        if blocked or not setup.eligible:
            return "ineligible"
        lost = agg.undecided if agg is not None else rec.error_kind == "infra"
        held = self.ladder_before.unverified.get(rec.hotkey, 0)
        return "unverified" if lost and held < MAX_UNVERIFIED_WINDOWS else "ineligible"

    def screen_qualifies(self, agg: Aggregate | None, setup: SetupQuote) -> tuple[bool | None, str]:
        """True/False, or None when sessions lost on our side leave the screening undecided."""
        if not setup.eligible:
            return False, f"setup rejected: {setup.reason}"
        if agg is None:
            return False, "no screen session"
        if agg.n_counted == 0:
            return None, "judge unavailable on screen tapes"
        if agg.undecided:
            return None, agg.undecided_reason()
        if not agg.gates_ok:
            return False, agg.gate_rule_reason()
        floor = self.policy.eligibility.screen_min_non_action_quality
        if agg.q_non_action_clean + 1e-12 < floor:
            return False, f"screen non-action quality {agg.q_non_action_clean:.3f} (clean sessions) < {floor}"
        return True, f"screen rank {agg.rank:.4f}"

    def replication_check(self, rec: CandidateRecord, st: CandidateStanding) -> tuple[bool | None, str]:
        """Second-host replay of a crown-changing candidate (policy.replication). None = replica missing."""
        rp = self.policy.replication
        if not rp.enabled:
            return True, "replication disabled"
        rep = self.aggregate(rec, {"replica"}, st.setup.cost_penalty)
        if rep is None or rep.n_counted == 0:
            return None, "replication on a second host missing (carried over)"
        if rp.require_different_host:
            main_hosts = {
                ev.host for ev in rec.sessions if TAPE_GROUP[ev.phase] in ("duel", "confirm") and ev.host
            }
            rep_hosts = {ev.host for ev in rec.sessions if ev.phase == "replica" and ev.host}
            if not rep_hosts or rep_hosts & main_hosts:
                return (
                    False,
                    (
                        f"replica must run on a different host "
                        f"(main {sorted(main_hosts)}, replica {sorted(rep_hosts)})"
                    ),
                )
        if not rep.gates_ok:
            return False, "replica: " + rep.gate_rule_reason()
        main_rank = st.main.rank if st.main is not None else 0.0
        if rep.rank + rp.max_rank_drop < main_rank:
            return False, f"replica rank {rep.rank:.4f} < main {main_rank:.4f} - {rp.max_rank_drop}"
        return True, f"replicated: rank {rep.rank:.4f} vs {main_rank:.4f}"

    # -- duels -----------------------------------------------------------------
    def _cells(
        self, rec: CandidateRecord, groups: set[str]
    ) -> dict[str, tuple[SessionScore, tuple[float, ...], tuple[float, ...]]]:
        out: dict[str, tuple[SessionScore, tuple[float, ...], tuple[float, ...]]] = {}
        for ev, sc in self.scored(rec, groups):
            if sc.counted and ev.stream == 0:
                out[ev.tape_id] = (sc, tuple(sc.segment_q_non_action), tuple(sc.segment_action))
        return out

    def duel(
        self,
        king: CandidateRecord | None,
        king_setup: SetupQuote | None,
        king_eligible: bool,
        chal: CandidateRecord,
        chal_setup: SetupQuote,
        *,
        kind: Literal["duel", "confirm"],
        num_duelists: int,
    ) -> DuelRecord:
        groups = {"duel"} if kind == "duel" else {"duel", "confirm"}
        agg = self.aggregate(chal, groups, chal_setup.cost_penalty)
        reign = max(0, self.window_id - self.ladder_before.king_crowned_window)
        delta = duel_delta(reign, self.policy)
        mode: Literal["vs_king", "vacant_crown"] = (
            "vs_king" if king_eligible and king is not None else "vacant_crown"
        )
        if agg is None or agg.n_counted == 0:
            return DuelRecord(
                kind=kind,
                mode=mode,
                outcome="judge_unavailable",
                delta=delta,
                reason="no judged challenger sessions",
            )
        if kind == "confirm":
            conf = self.aggregate(chal, {"confirm"}, chal_setup.cost_penalty)
            if conf is None or conf.n_counted == 0:
                return DuelRecord(
                    kind=kind,
                    mode=mode,
                    outcome="judge_unavailable",
                    delta=delta,
                    reason="no judged confirm sessions",
                )
        # The share of clean sessions is judged at the confirm stage on every duel + confirm session (the
        # eligibility set). At the duel stage a safety failure stops a duelist, and so does a share that stays
        # out of reach even if every confirm tape passed (no confirm compute for a hopeless duelist). Failed
        # sessions also score 0 in the paired statistic.
        if kind == "confirm" and agg.undecided:
            return DuelRecord(
                kind=kind, mode=mode, outcome="judge_unavailable", delta=delta, reason=agg.undecided_reason()
            )
        if agg.safety_failed_gates or (kind == "confirm" and not agg.gates_ok):
            return DuelRecord(
                kind=kind,
                mode=mode,
                outcome="failed_gate",
                delta=delta,
                reason=agg.gate_rule_reason(),
            )
        if kind == "duel" and self.confirm_tapes is not None:
            n_conf = self.confirm_tapes
            lost = agg.n_sessions - agg.n_counted
            best = (agg.n_clean + lost + n_conf) / (agg.n_sessions + n_conf)
            if best + 1e-9 < agg.min_clean_share:
                return DuelRecord(
                    kind=kind,
                    mode=mode,
                    outcome="failed_gate",
                    delta=delta,
                    reason=(
                        f"clean sessions {agg.n_clean}/{agg.n_counted} on the duel tapes: at most {best:.3f} "
                        f"< {agg.min_clean_share:.2f} even if all {n_conf} confirm tapes pass "
                        f"(failed gates: {', '.join(agg.failed_gates)})"
                    ),
                )
        if agg.too_few_measured:
            return DuelRecord(
                kind=kind, mode=mode, outcome="judge_unavailable", delta=delta, reason=agg.undecided_reason()
            )
        # Eligibility floors are judged once, on every duel + confirm session (confirm stage).
        why = (
            self.eligibility(agg, chal_setup, chal.hotkey)
            if kind == "confirm"
            else ([] if chal_setup.eligible else [f"setup rejected: {chal_setup.reason}"])
        )
        if why:
            return DuelRecord(kind=kind, mode=mode, outcome="ineligible", delta=delta, reason="; ".join(why))
        if mode == "vacant_crown":
            return DuelRecord(
                kind=kind,
                mode=mode,
                outcome="won",
                delta=delta,
                mean=agg.rank,
                reason=f"crown vacant: gates passed, rank {agg.rank:.4f}",
            )
        assert king is not None and king_setup is not None
        kc = self._cells(king, groups)
        cc = self._cells(chal, groups)
        tapes = sorted(set(kc) & set(cc))
        planned = {
            ev.tape_id for r in (king, chal) for ev in r.sessions if TAPE_GROUP[ev.phase] in groups
        }
        if not tapes or len(tapes) < MIN_MEASURED_SHARE * len(planned):
            return DuelRecord(
                kind=kind,
                mode=mode,
                outcome="judge_unavailable",
                n_tapes=len(tapes),
                delta=delta,
                reason=f"only {len(tapes)} of {len(planned)} tapes judged on both sides",
            )
        mean, lcb, ucb = paired_rank_bootstrap(
            _Cells(tuple(kc[t][1] for t in tapes), tuple(kc[t][2] for t in tapes)),
            _Cells(tuple(cc[t][1] for t in tapes), tuple(cc[t][2] for t in tapes)),
            king_cost_pen=king_setup.cost_penalty,
            chal_cost_pen=chal_setup.cost_penalty,
            policy=self.policy,
            seed=f"{self.window_seed}:{kind}:{chal.hotkey}",
            n_resamples=self.n_resamples,
            num_hypotheses=num_duelists if kind == "duel" else 1,
        )
        won = lcb > delta
        return DuelRecord(
            kind=kind,
            mode=mode,
            outcome="won" if won else "lost",
            n_tapes=len(tapes),
            delta=delta,
            mean=mean,
            lcb=lcb,
            ucb=ucb,
            reason=(f"LCB(Δrank)={lcb:.4f} {'>' if won else '<='} δ={delta:.3f} over {len(tapes)} tapes"),
        )


# ---------------------------------------------------------------------------
# Window decision
# ---------------------------------------------------------------------------


def _explicit_share(rows: Sequence[tuple[SessionEvidence, SessionScore]]) -> float:
    """Credited points of the explicit requests over all of them (a session that failed a check performed
    none of its requests); 0 when nothing explicit was asked for."""
    asked, points = 0, 0.0
    for ev, score in rows:
        for d in ev.judge.directives if ev.judge is not None else ():
            if d.explicit:
                asked += 1
                points += credited_score(d.score) / 10.0 if score.status == "ok" else 0.0
    return round(points / asked, 6) if asked else 0.0


def paid_for(agg: Aggregate | None, policy: PolicyConfig) -> float:
    """The share of requests a payout follows: the explicit ones, or all of them before 2027-01-03."""
    if agg is None or not agg.n_counted:
        return 0.0
    return (agg.explicit or 0.0) if policy.pay.explicit_only else agg.action


def _pick_winner(
    ctx: DecisionContext,
    recs: dict[str, CandidateRecord],
    standings: dict[str, CandidateStanding],
    by_rank: list[str],
) -> tuple[str, list[str]]:
    """The candidate that takes the crown among several entitled to it, and what decided ties.

    `tie_margin` unset: the best rank. Otherwise in commit order: a later candidate takes the lead only when
    it beats the current one by the duel rule (LCB(Δrank) > δ on the tapes both played) or by `tie_margin` in
    rank, so of two models that measure alike the one committed first wins, whatever the noise says."""
    margin = ctx.policy.ranking.tie_margin
    if margin is None or len(by_rank) < 2:
        return by_rank[0], []
    order = sorted(by_rank, key=lambda hk: (recs[hk].commit_block, hk))
    lead, notes = order[0], []
    for hk in order[1:]:
        both_confirmed = all(any(s.phase == "confirm" for s in recs[x].sessions) for x in (lead, hk))
        d = ctx.duel(
            recs[lead],
            standings[lead].setup,
            True,
            recs[hk],
            standings[hk].setup,
            kind="confirm" if both_confirmed else "duel",
            num_duelists=1,
        )
        if d.outcome == "won" or (d.mean is not None and d.mean >= margin):
            lead = hk
        else:
            notes.append(f"{hk} (later commitment) did not beat {lead}: {d.reason}")
    return lead, notes


def _round_payout(
    pay: dict[str, float], burn_hotkey: str
) -> tuple[dict[str, float], float, dict[str, float]]:
    clean = {hk: round(v, 6) for hk, v in sorted(pay.items()) if v > 0.0}
    burned = round(max(0.0, 1.0 - sum(clean.values())), 6)
    weights = dict(clean)
    if burned > 0.0:
        weights[burn_hotkey] = round(weights.get(burn_hotkey, 0.0) + burned, 6)
    return clean, burned, dict(sorted(weights.items()))


def judge_coverage(ctx: DecisionContext, records: Sequence[CandidateRecord]) -> float:
    needed = unavailable = 0
    for rec in records:
        for ev in rec.sessions:
            sc = ctx.score(ev)
            if sc.status == "judge_unavailable":
                needed += 1
                unavailable += 1
            elif sc.status == "ok":
                needed += 1
    return 1.0 if needed == 0 else round(1.0 - unavailable / needed, 6)


def decide_window(audit: LaunchAuditInputs, price_table: PriceTable, window_seed: str) -> WindowDecision:
    policy = audit.policy
    ctx = DecisionContext(
        policy=policy,
        price_table=price_table,
        window_id=audit.window_id,
        window_seed=window_seed,
        ladder_before=audit.ladder_before,
        n_resamples=audit.n_resamples,
        registered=audit.registered_at_close,
        owner_hotkeys=audit.owner_hotkeys,
        banned_hotkeys=audit.banned_hotkeys,
        confirm_tapes=audit.confirm_tapes,
    )
    recs = {r.hotkey: r for r in audit.candidates}
    burn_hk = policy.pay.burn_hotkey
    standings: dict[str, CandidateStanding] = {}
    for hk in sorted(recs):
        rec = recs[hk]
        setup = ctx.setup_quote(rec)
        st = CandidateStanding(hotkey=hk, roles=list(rec.roles), setup=setup)
        st.screen = ctx.aggregate(rec, {"screen"}, setup.cost_penalty)
        st.main = ctx.aggregate(rec, {"duel", "confirm"}, setup.cost_penalty)
        st.overall = ctx.aggregate(rec, {"screen", "duel", "confirm"}, setup.cost_penalty)
        st.eligibility_reasons = ctx.eligibility(st.main, setup, hk)
        if "challenger" in rec.roles and (idle := ctx.idle_stop_reason(rec)):
            st.eligibility_reasons.append(idle)
        st.eligible = not st.eligibility_reasons
        if rec.error_kind == "infra":
            st.outcome = "not_scheduled"
            st.outcome_reason = f"held: validator-side failure after retries (carried over): {rec.error}"
        elif rec.error and not rec.sessions:
            st.outcome, st.outcome_reason = "rejected", rec.error
        standings[hk] = st

    coverage = judge_coverage(ctx, audit.candidates)
    ladder = audit.ladder_before
    if coverage + 1e-12 < policy.judge.min_coverage:
        # Our failure (judge outage) never burns or zeroes weights: keep the previous payout; without one the
        # weight setter re-submits the last on-chain vector (empty `weights` + outcome "void").
        prev = audit.previous_payout
        if prev is not None:
            kept = {hk: v for hk, v in prev.pay.items() if hk in ctx.registered and hk not in ctx.owners}
            pay_r, burned, weights = _round_payout(kept, burn_hk)
        else:
            pay_r, burned, weights = {}, 0.0, {}
        for st in standings.values():
            st.pay = pay_r.get(st.hotkey, 0.0)
            if st.outcome == "ineligible":
                st.outcome, st.outcome_reason = "judge_unavailable", "window void: judge coverage too low"
        return WindowDecision(
            outcome="void",
            reason=(
                f"judge coverage {coverage:.2f} < {policy.judge.min_coverage}: "
                "decision deferred, previous payout kept"
            ),
            king=ladder.king,
            ladder_after=ladder,
            pay=pay_r,
            burned=burned,
            pay_scale=pay_scale(ladder.paid_windows, policy),
            burn_hotkey=burn_hk,
            weights=weights,
            record_after=audit.record_before,
            judge_coverage=coverage,
            standings=standings,
        )

    # -- king re-gate (K1) ----------------------------------------------------
    king_hk = ladder.king
    king_rec = recs.get(king_hk) if king_hk else None
    king_st = standings.get(king_hk) if king_hk else None
    holder = {
        hk: ctx.holder_status(recs.get(hk), standings[hk].setup if hk in standings else None)
        for hk in ladder.holders()
    }
    king_unverified = king_hk is not None and holder[king_hk] == "unverified"
    king_eligible = king_hk is not None and holder[king_hk] == "eligible"

    # -- screening + duels -------------------------------------------------------
    num_duelists = max(1, len(audit.duelists))
    duelists = [hk for hk in audit.duelists if hk in recs]
    for hk, st in standings.items():
        if "challenger" not in st.roles:
            continue
        ok, why = ctx.screen_qualifies(st.screen, st.setup)
        if st.outcome in ("rejected", "not_scheduled"):
            continue
        if ok is None:
            st.outcome, st.outcome_reason = "judge_unavailable", why
        elif not ok:
            st.outcome = (
                "rejected"
                if not st.setup.eligible
                else (
                    "failed_gate"
                    if st.screen is not None and not st.screen.gates_ok
                    else "below_screen_floor"
                )
            )
            st.outcome_reason = why
        elif idle := ctx.idle_stop_reason(recs[hk]):
            st.outcome, st.outcome_reason = "no_action", idle
        elif hk not in duelists:
            st.outcome, st.outcome_reason = (
                "not_scheduled",
                "screened in; carried over (budget/cooldown/coldkey)",
            )

    confirmed: list[str] = []
    for hk in duelists:
        st = standings[hk]
        ok, _ = ctx.screen_qualifies(st.screen, st.setup)
        if not ok:
            continue  # the orchestrator never duels a candidate that did not qualify
        if st.outcome == "no_action":
            continue
        if king_unverified:
            st.outcome = "not_scheduled"
            st.outcome_reason = "the king could not be measured this window (validator side): carried over"
            continue
        rec = recs[hk]
        st.duel = ctx.duel(
            king_rec,
            king_st.setup if king_st else None,
            king_eligible,
            rec,
            st.setup,
            kind="duel",
            num_duelists=num_duelists,
        )
        if st.duel.outcome != "won":
            st.outcome = {
                "lost": "lost_duel",
                "failed_gate": "failed_gate",
                "ineligible": "ineligible",
                "judge_unavailable": "judge_unavailable",
            }[st.duel.outcome]  # type: ignore[assignment]
            st.outcome_reason = st.duel.reason
            if st.duel.outcome == "judge_unavailable" and rec.error_kind == "infra":
                st.outcome_reason += f"; carried over after a validator-side failure: {rec.error}"
            continue
        st.confirm = ctx.duel(
            king_rec,
            king_st.setup if king_st else None,
            king_eligible,
            rec,
            st.setup,
            kind="confirm",
            num_duelists=1,
        )
        if st.confirm.outcome == "won" and st.eligible:
            rep_ok, rep_why = ctx.replication_check(rec, st)
            if rep_ok is None:
                st.outcome, st.outcome_reason = "judge_unavailable", rep_why
                continue
            if not rep_ok:
                st.outcome, st.outcome_reason = "failed_confirm", rep_why
                continue
            confirmed.append(hk)
            st.outcome, st.outcome_reason = "won_not_crowned", st.confirm.reason
        else:
            st.outcome = (
                "judge_unavailable" if st.confirm.outcome == "judge_unavailable" else "failed_confirm"
            )
            st.outcome_reason = st.confirm.reason or "; ".join(st.eligibility_reasons)

    # -- crown (K5: one ranking value) --------------------------------------------
    def _rank_key(hk: str) -> tuple[float, int, str]:
        m = standings[hk].main
        return (-(m.rank if m else 0.0), recs[hk].commit_block, hk)

    # A vacant crown is open to the former kings too: they pass (or fail) the same gates and floors on the
    # same duel tapes this window.
    former = (
        []
        if king_eligible or king_unverified
        else [hk for hk in ladder.holders() if hk != king_hk and holder[hk] == "eligible"]
    )
    new_king: str | None
    if confirmed or former:
        contenders = list(dict.fromkeys(confirmed + former))
        new_king, ties = _pick_winner(ctx, recs, standings, sorted(contenders, key=_rank_key))
        crowned_main = standings[new_king].main
        reason = f"crowned {new_king}: rank {crowned_main.rank if crowned_main is not None else 0.0:.4f}"
        reason += "".join(f"; {t}" for t in ties)
        if new_king in former:
            reason += " (former king, best eligible while the crown is vacant)"
    elif king_eligible or king_unverified:
        new_king = king_hk
        reason = "king retained"
        if king_unverified and king_hk is not None:
            n = ladder.unverified.get(king_hk, 0) + 1
            reason += (
                f" (not measured, validator side: window {n} of {MAX_UNVERIFIED_WINDOWS}; previous pay kept)"
            )
    else:
        new_king = None
        reason = "no eligible candidate: miner share burned"
        if king_st is not None:
            lost_why = "; ".join(king_st.eligibility_reasons) or "not evaluated"
            reason += f"; king {king_hk} lost the crown ({lost_why})"

    # Former kings move down one place per new king (never because a window had no king); a hotkey that left
    # the subnet leaves the ladder.
    seats_after = [hk for hk in ladder.holders() if hk != new_king and hk in ctx.registered][:2]
    ladder_after = LadderRecord(
        king=new_king,
        prev_king=seats_after[0] if seats_after else None,
        prev_prev_king=seats_after[1] if len(seats_after) > 1 else None,
        king_crowned_window=ladder.king_crowned_window if new_king == ladder.king else audit.window_id,
    )
    ladder_after.unverified = {
        hk: ladder.unverified.get(hk, 0) + 1
        for hk in ladder_after.holders()
        if holder.get(hk) == "unverified"
    }

    # -- outcomes of king / seats ---------------------------------------------------
    if king_hk and king_st is not None:
        if new_king == king_hk:
            king_st.outcome, king_st.outcome_reason = "king_retained", reason
        else:
            king_st.outcome = "king_deposed"
            king_st.outcome_reason = (
                f"dethroned by {new_king}"
                if new_king
                else "; ".join(king_st.eligibility_reasons) or "not eligible"
            )
    if new_king is not None and new_king != king_hk:
        standings[new_king].outcome, standings[new_king].outcome_reason = "crowned", reason
    for hk in confirmed:
        if hk != new_king and new_king is not None:
            own_main, king_main = standings[hk].main, standings[new_king].main
            standings[hk].outcome_reason += (
                f"; the crown went to {new_king} (rank {king_main.rank if king_main else 0.0:.4f} vs "
                f"{own_main.rank if own_main else 0.0:.4f} on the same tapes)"
            )

    # -- payout ------------------------------------------------------------------------
    pp = policy.pay
    scale = pay_scale(ladder.paid_windows, policy)
    pay: dict[str, float] = {}
    before = audit.previous_payout.pay if audit.previous_payout is not None else {}
    record_after = audit.record_before
    bonus_to: str | None = None
    act = 0.0  # the king's measured action capability: sets its pay and moves the launch ramp

    def _payable(hk: str | None) -> bool:
        return (
            bool(hk)
            and hk in ctx.registered
            and hk not in ctx.owners
            and hk not in ctx.banned
            and hk != burn_hk
        )

    if new_king is not None:
        kst = standings.get(new_king)
        act = paid_for(kst.main, policy) if (kst is not None and kst.main is not None) else 0.0
        amount = scale * pp.king_share * king_pay_fraction(act, policy)
        if new_king == king_hk and king_unverified:  # our failure never changes what a king was earning
            floor = scale * pp.king_share * pp.pay_min
            amount = min(pp.king_share, max(floor, before.get(new_king, 0.0)))
        if _payable(new_king):
            pay[new_king] = amount
        for seat_hk, share in zip(
            (ladder_after.prev_king, ladder_after.prev_prev_king), pp.place_shares, strict=True
        ):
            if seat_hk is None or seat_hk == new_king or not _payable(seat_hk):
                continue
            sst = standings.get(seat_hk)
            agg = sst.overall if sst is not None else None
            passed = agg is not None and agg.n_counted > 0 and agg.gates_ok and not agg.undecided
            held = holder.get(seat_hk) == "unverified" and before.get(seat_hk, 0.0) > 0.0
            if sst is not None and sst.setup.eligible and (passed or held):
                amount = scale * share
                if pp.explicit_only and passed:  # a former king earns by what it performs, like the king
                    amount *= king_pay_fraction(paid_for(agg, policy), policy)
                elif pp.explicit_only:  # our failure never changes what it was earning
                    amount = min(amount, before.get(seat_hk, 0.0))
                if amount <= 0.0:
                    continue
                pay[seat_hk] = pay.get(seat_hk, 0.0) + amount
                if sst.outcome in ("ineligible", "king_deposed") and "seat" in sst.roles:
                    sst.outcome_reason = (
                        sst.outcome_reason + "; " if sst.outcome_reason else ""
                    ) + "ladder seat paid"
    else:
        # consolation: the same scoring with the waived quality gates off (anti-cheat/safety still apply)
        waived = tuple(g for g in pp.record_bonus_waived_gates if g not in policy.gates.disabled)
        cons_policy = policy.model_copy(
            update={"gates": policy.gates.model_copy(update={"disabled": policy.gates.disabled + waived})}
        )
        cons_ctx = DecisionContext(
            policy=cons_policy,
            price_table=price_table,
            window_id=audit.window_id,
            window_seed=window_seed,
            ladder_before=audit.ladder_before,
            n_resamples=audit.n_resamples,
            registered=audit.registered_at_close,
            owner_hotkeys=audit.owner_hotkeys,
            banned_hotkeys=audit.banned_hotkeys,
            confirm_tapes=audit.confirm_tapes,
        )
        eligible_bonus: list[tuple[float, int, str]] = []
        part: dict[str, float] = {}  # how much of the prize a model has earned
        for hk, st in standings.items():
            if policy.eligibility.idle_stop_calls is not None and ctx.idle_calls(recs[hk]):
                continue  # performed nothing: no consolation either
            agg = cons_ctx.aggregate(recs[hk], {"screen", "duel", "confirm"}, st.setup.cost_penalty)
            if (
                agg is None
                or agg.n_counted == 0
                or not agg.gates_ok
                or not st.setup.eligible
                or not _payable(hk)
            ):
                continue
            part[hk] = king_pay_fraction(paid_for(agg, policy), policy) if pp.explicit_only else 1.0
            if part[hk] <= 0.0:
                continue  # nothing explicit performed: a king is not paid for that either
            eligible_bonus.append((-agg.rank, recs[hk].commit_block, hk))
        best = min(eligible_bonus, default=None)
        if best is not None and policy.ranking.tie_margin is not None:
            # ranks within the tie margin of the best one are a tie: the earliest commitment gets the bonus
            top = best[0] + policy.ranking.tie_margin - 1e-12
            best = min((k for k in eligible_bonus if k[0] <= top), key=lambda k: (k[1], k[2]))
        if best is not None:
            best_rank, best_hk = -best[0], best[2]
            prev_record = audit.record_before if audit.record_before is not None else 0.0
            if best_rank > prev_record + pp.record_margin and pp.record_bonus_share > 0:
                bonus = scale * pp.record_bonus_share * part[best_hk]
                pay[best_hk] = bonus
                bonus_to = best_hk
                record_after = round(best_rank, 6)
                reason += f"; record bonus {bonus:.1%} to {best_hk} (rank {best_rank:.4f})"

    pay_r, burned, weights = _round_payout(pay, burn_hk)
    if pp.ramp is not None:
        # a king we could not measure proves nothing about the scoring, one that performs little says nothing
        # about the scoring of what we pay for: such windows do not move the ramp
        counted = new_king is not None and moves_ramp(act, pay_r.get(new_king, 0.0), policy)
        counted = counted and not (new_king == king_hk and king_unverified)
        ladder_after.paid_windows = (ladder.paid_windows or 0) + int(counted)
        reason += f"; launch ramp: {scale:.0%} of every payout"
    for hk, st in standings.items():
        st.pay = pay_r.get(hk, 0.0)
    return WindowDecision(
        outcome="king" if new_king else "no_king",
        reason=reason,
        king=new_king,
        ladder_after=ladder_after,
        pay=pay_r,
        burned=burned,
        pay_scale=scale,
        burn_hotkey=burn_hk,
        weights=weights,
        record_after=record_after,
        record_bonus_to=bonus_to,
        judge_coverage=coverage,
        standings=standings,
    )


def _means(scores: Sequence[SessionScore]) -> tuple[float, float, dict[str, float]]:
    """Segment-cell means of q_non_action / action and per-axis session means (zeros when empty)."""
    if not scores:
        return 0.0, 0.0, dict.fromkeys(AXES, 0.0)
    qna_cells = [v for s in scores for v in s.segment_q_non_action]
    act_cells = [v for s in scores for v in s.segment_action]
    qna = sum(qna_cells) / len(qna_cells) if qna_cells else 0.0
    act = sum(act_cells) / len(act_cells) if act_cells else 0.0
    axes = {k: round(sum(s.axes[k] for s in scores) / len(scores), 6) for k in AXES}
    return qna, act, axes


def _gate_pass_share(scores: Sequence[SessionScore]) -> dict[str, float]:
    """Share of the sessions that passed each gate they were checked on (a gate absent from a session — e.g.
    the judge gates of a session that already failed a CV gate without a verdict — does not count)."""
    seen: dict[str, list[int]] = {}
    for s in scores:
        for g in s.gates:
            seen.setdefault(g.name, [0, 0])
            seen[g.name][0] += int(g.passed)
            seen[g.name][1] += 1
    return {k: round(v[0] / v[1], 6) for k, v in sorted(seen.items()) if v[1]}


def mean_or_zero(values: Iterable[float]) -> float:
    vals = list(values)
    return sum(vals) / len(vals) if vals else 0.0


__all__ = [
    "Aggregate",
    "CandidateRecord",
    "CandidateStanding",
    "DecisionContext",
    "DuelRecord",
    "LadderRecord",
    "LaunchAuditInputs",
    "PayoutRecord",
    "SetupQuote",
    "StreamCheck",
    "WindowDecision",
    "clamp01",
    "decide_window",
    "judge_coverage",
    "paired_rank_bootstrap",
]
