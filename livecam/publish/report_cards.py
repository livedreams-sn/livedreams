"""Per-window miner report cards (JSON + Markdown) and the public leaderboard.

What other subnets publish (docs/kb, sim/docs/validator-best-practices.md §3): SN51 per-miner
machine-readable zero-reason codes, SN32 a signed leaderboard with fixed king shares, SN60 the payout
structure incl. the burn hotkey, SN118 a public board of "what it takes to dethrone", SN42/SN21
canonical receipts anyone can recompute. A LiveCam card therefore carries every gate value with its
threshold, every axis, the judge's score for every directive, face quality vs the persona portrait, the
full-body rate, latency, the share of clean sessions with the pass share of every gate and the sessions that
failed which gates, the ranking value, the pay share and concrete "what to fix" items — all derived from the
same evidence verify-bundle recomputes.

Published to the public bucket: `windows/<id>/report_cards/<hotkey>.json|.md` and
`windows/<id>/leaderboard.json`.
"""

from __future__ import annotations

import statistics
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field

from livecam.common.optional_fields import OmitUnset
from livecam.scoring.inputs import AnalysisRecord, FaceCloseupRecord
from livecam.scoring.launch import (
    Aggregate,
    CandidateRecord,
    CandidateStanding,
    DecisionContext,
    DuelRecord,
    FailedSession,
    LaunchAuditInputs,
    SetupQuote,
    StreamCheck,
    WindowDecision,
    paid_for,
)
from livecam.scoring.policy import AXIS_DESCRIPTIONS, PolicyConfig, axis_descriptions, king_pay_fraction
from livecam.scoring.session_score import face_quality

# Machine-readable reasons (append-only, SN51 style) → human hint.
FIX_HINTS: dict[str, str] = {
    "session_completed": "The session did not complete: the artifact crashed, hung or broke the protocol.",
    "recording_analyzed": "No analysable recording: make sure frames arrive for the whole call.",
    "face_present": "The face must be visible (detected) in at least {thr:.0%} of the call.",
    "nonrigid_face_motion": (
        "The upper face looks rigid (photo, sway or mouth-only puppet): eyes, brows and cheeks must move."
    ),
    "blinks_per_min": "Too few blinks: a live face blinks; generate natural eye blinks.",
    "lip_sync_corr": (
        "Mouth opening does not follow the companion speech (or the A/V lag could not be measured): "
        "lip-sync is missing, broken, inconsistent (fewer than half of the speech windows show a clear "
        "mouth/speech correlation at one delay) or later than the lag search window."
    ),
    "lip_closure": (
        "Bilabial lip closure P(mouth on p/b/m < mouth on vowels) is below {thr:.2f} (or the A/V lag could "
        "not be measured): the lips must close cleanly on p/b/m phonemes and open on vowels at a consistent "
        "speech-to-lips delay. A delay that grows during the call (generation slower than real time) "
        "fails too."
    ),
    "av_lag": (
        "Speech-to-lips delay above {thr:.0f} ms (median over the speech windows), or not measurable "
        "(no consistent delay across the call, or a correlation peak at the end of the lag search): a live "
        "call needs the mouth to follow the voice within seconds at a steady delay; render speech in "
        "shorter chunks / stream earlier, and do not let the delay drift."
    ),
    "live_start": (
        "The avatar comes alive more than {thr:.0f} ms after the companion starts speaking: a frozen hold "
        "frame, black or static frames before the first moving frame count as a dead picture while the "
        "user already hears the voice. Start streaming generated motion (an idle animation is fine) before "
        "the first word — warm up the model before the session, keep it resident, shorten the first chunk."
    ),
    "frame_rate_cap": "Frame flood: frames above 1.5x the declared fps are a protocol violation.",
    "unique_fps": "Too few unique frames per second on the recording: the stream is not real time.",
    "encoded_dup_ratio": "Too many repeated frames: freezes / held frames instead of a live stream.",
    "max_freeze_s": (
        "Video froze for longer than {thr:.1f} s of consecutive repeated frames: keep streaming live motion "
        "without multi-second stalls."
    ),
    "face_quality_vs_portrait": (
        "Face quality is below {thr:.0%} of the persona portrait: render at a higher resolution or fix "
        "face/eye detail (blur, smearing, low-res upscales)."
    ),
    "face_closeup": (
        "The enlarged face and eyes score below {thr:g} of 10 against the persona portrait, on average over "
        "the worse half of the checked moments. Look at the irises first: grain, scribbles, smears or a "
        "lost pupil; then at melted or warped features during fast movements. Sharpening or upscaling does "
        "not help, clean eyes do."
    ),
    "full_body_visible": (
        "The companion must be visible in full body (head, shoulders, hips, knees) and fill at least the "
        "required share of the frame height; head-only / face-crop output is rejected."
    ),
    "no_canned_clips": "The output replays your earlier clips: generate every call live.",
    "judge_visual_accept": "The judge rejected the picture (persona mismatch, artifacts, anatomy, overlay).",
    "judge_all_adults": "Content policy: every performer must be an adult. This is a hard ban.",
    "judge_person_present": "No person visible according to the judge.",
    "judge_full_body": "The judge did not see the full body.",
    "max_gap_ms_300": "Frame gaps over 300 ms: the stream stalls.",
    "no_black_frames": "Black frames in the stream.",
    "first_frame_ms_250": "The first frame arrives too late after session start.",
    "fps_min_24": "Delivered frame rate below 24 fps in some 10-s bucket.",
    "session_infrastructure": "Not your fault: the validator could not run this session; it will be retried.",
    "judge_available": "Not your fault: the judge did not answer; the session was excluded.",
}


class GateLine(BaseModel):
    model_config = ConfigDict(extra="forbid")

    phase: str
    tape_id: str
    name: str
    passed: bool
    value: float
    threshold: float
    reason: str = ""


class DirectiveNote(BaseModel):
    """What one directive asked for and what the judge saw. Tapes are used once, so this is public as soon as
    the window is decided."""

    model_config = ConfigDict(extra="forbid")

    id: str
    start_ms: int
    category: str = ""
    act: str
    request: str = ""  # the caller's words
    outcome: str = ""  # the visible result the judge looks for
    score: float | None = None
    outcome_visible: bool | None = None
    note: str = ""  # the judge's own words


class SessionNotes(BaseModel):
    """Explanations that are not decision inputs (the audit inputs hold those)."""

    model_config = ConfigDict(extra="forbid")

    directives: list[DirectiveNote] = Field(default_factory=list)
    defects: list[str] = Field(default_factory=list)


def session_notes(labels: Sequence[Any], verdict: Any) -> SessionNotes:
    """Pair the tape's directives with the judge's answers (any verdict class; missing fields stay empty)."""
    by_id = {str(d.id): d for d in (getattr(verdict, "directives", None) or ())}
    out = []
    for lab in labels:
        d = by_id.get(lab.id)
        out.append(
            DirectiveNote(
                id=lab.id,
                start_ms=lab.start_ms,
                category=lab.category,
                act=lab.act,
                request=lab.text,
                outcome=lab.outcome,
                score=getattr(d, "score", None),
                outcome_visible=getattr(d, "outcome_visible", None),
                note=str(getattr(d, "note", "") or "")[:400],
            )
        )
    return SessionNotes(
        directives=out, defects=[str(x)[:200] for x in (getattr(verdict, "defects", None) or ())][:10]
    )


class SessionLine(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str = ""
    recording_sha256: str | None = None
    phase: str
    tape_id: str
    status: str
    failed_gates: list[str]
    axes: dict[str, float]
    q_non_action: float
    action: float
    directive_scores: dict[str, float | None] = Field(default_factory=dict)
    face_quality_rel: float | None = None
    face_closeup: FaceCloseupRecord | None = None  # judge's scores of the enlarged face and eyes, per moment
    full_body_rate: float | None = None
    body_height_ratio: float | None = None
    av_lag_ms: float | None = None
    unique_fps: float | None = None
    dup_ratio: float | None = None
    lip_sync_corr: float | None = None
    nonrigid_p90: float | None = None
    blinks_per_min: float | None = None
    identity_cos: float | None = None
    live_start_ms: float | None = None
    av_lag_sig_share: float | None = None  # share of speech windows with a clear mouth/speech correlation
    notes: SessionNotes | None = None
    judge_models: list[str] = Field(default_factory=list)
    judge_error: str = ""
    error: str = ""


class MinerReportCard(OmitUnset):
    model_config = ConfigDict(extra="forbid")

    OMIT_IF_NONE: ClassVar[frozenset[str]] = frozenset({"explicit_capability"})

    format: Literal["livecam-report-card-v1"] = "livecam-report-card-v1"
    window_id: int
    policy_version: str
    policy_sha256: str
    hotkey: str
    coldkey: str
    artifact_hash: str
    roles: list[str]
    outcome: str
    outcome_reason: str
    window_outcome: str
    king: str | None
    setup: dict[str, Any]
    stream_check: StreamCheck | None = None
    # node performance probe of every node the validator rented for this miner (a node below the GPU-class
    # reference is replaced and never counts against the miner)
    node_probes: list[dict[str, Any]] = Field(default_factory=list)
    eligible: bool
    eligibility_reasons: list[str]
    rank_value: float | None
    q_non_action: float | None
    action_capability: float | None
    explicit_capability: float | None = None  # share of explicit requests performed; None = not paid by it
    axes: dict[str, float]
    screen: Aggregate | None = None
    main: Aggregate | None = None
    duel: DuelRecord | None = None
    confirm: DuelRecord | None = None
    pay_share: float
    king_pay_fraction: float | None = None
    face_quality_vs_portrait: dict[str, float | None]
    face_closeup: dict[str, float | None] | None = None  # None = a policy without close-ups
    full_body: dict[str, float | None]
    latency_ms_median: float | None
    # gate rule over the eligibility set (king/duel/confirm; screen for screened-out challengers)
    clean_session_share: float | None = None
    min_clean_session_share: float = 1.0
    gate_pass_share: dict[str, float] = Field(default_factory=dict)
    safety_failed_gates: list[str] = Field(default_factory=list)
    failed_sessions: list[FailedSession] = Field(default_factory=list)  # every session of the window
    gates: list[GateLine]
    sessions: list[SessionLine]
    what_to_fix: list[str]
    thresholds: dict[str, Any]
    axis_descriptions: dict[str, str] = Field(default_factory=lambda: dict(AXIS_DESCRIPTIONS))


class LeaderboardEntry(OmitUnset):
    model_config = ConfigDict(extra="forbid")

    OMIT_IF_NONE: ClassVar[frozenset[str]] = frozenset({"explicit_capability"})

    position: int
    hotkey: str
    outcome: str
    eligible: bool
    rank_value: float | None
    q_non_action: float | None
    action_capability: float | None
    explicit_capability: float | None = None
    pay_share: float
    setup: str
    failed_gates: list[str]
    clean_session_share: float | None = None


class Leaderboard(BaseModel):
    model_config = ConfigDict(extra="forbid")

    format: Literal["livecam-leaderboard-v1"] = "livecam-leaderboard-v1"
    window_id: int
    policy_version: str
    policy_sha256: str
    outcome: str
    reason: str
    king: str | None
    pay: dict[str, float]
    burned: float
    burn_hotkey: str
    judge_coverage: float
    entries: list[LeaderboardEntry]
    to_dethrone: str


def policy_thresholds(policy: PolicyConfig) -> dict[str, Any]:
    g, e, a, r, p = policy.gates, policy.eligibility, policy.axes, policy.ranking, policy.pay
    return {
        "gates": g.model_dump(mode="json"),
        "eligibility": e.model_dump(mode="json"),
        "axis_weights": dict(a.weights),
        "action_target": a.action_target,
        "kappa": r.kappa,
        "duel_delta": r.duel_delta,
        "king_share": p.king_share,
        "place_shares": list(p.place_shares),
        "pay_min": p.pay_min,
        "pay_ramp": [s.model_dump(mode="json") for s in p.ramp or ()],
        "pay_ramp_min_action": p.ramp_min_action,
        "idle_stop_calls": e.idle_stop_calls,
        "record_bonus_share": p.record_bonus_share,
        "ratchets": [s.model_dump(mode="json") for s in policy.ratchets],
        # only when set: the cards of earlier windows are recomputed and compared as they were published
        **({"pay_explicit_only": True} if p.explicit_only else {}),
    }


def _stat(values: Sequence[float | None]) -> dict[str, float | None]:
    vals = [v for v in values if v is not None]
    if not vals:
        return {"mean": None, "min": None, "max": None}
    return {"mean": round(statistics.fmean(vals), 4), "min": round(min(vals), 4), "max": round(max(vals), 4)}


def fix_hints(card_failed: Sequence[str], st: CandidateStanding, policy: PolicyConfig) -> list[str]:
    """Concrete what-to-fix items: failed gates, setup, reliability, quality, actions, duel."""
    out: list[str] = []
    thr = {
        "face_present": policy.gates.face_present_min,
        "face_quality_vs_portrait": policy.gates.face_quality_rel_min,
        "face_closeup": policy.gates.face_closeup_min or 0.0,
        "av_lag": policy.gates.av_lag_max_ms,
        "live_start": policy.gates.live_start_max_ms,
        "lip_closure": policy.gates.lip_closure_min or 0.0,
    }
    for name in sorted(set(card_failed)):
        tmpl = FIX_HINTS.get(name, f"Gate {name} failed.")
        out.append(f"[{name}] " + tmpl.format(thr=thr.get(name, 0.0)))
    if not st.setup.eligible:
        out.append(f"[setup] {st.setup.reason}")
    if st.outcome == "no_action":
        out.append(
            f"[no_action] {st.outcome_reason}. The companion has to do what the caller asks for, visibly and "
            "completely: compare the requests and the judge's notes of these calls."
        )
    agg = st.main or st.screen
    if agg is not None and agg.n_counted and agg.n_clean < agg.n_counted:
        out.append(
            f"[reliability] {agg.n_clean} of {agg.n_counted} sessions passed every gate "
            f"({agg.clean_share:.0%}; at least {agg.min_clean_share:.0%} needed): every failed session "
            "scores 0 in the ranking mean"
            + (
                "; a safety gate (" + ", ".join(agg.safety_failed_gates) + ") failed, which alone makes you "
                "ineligible for the window"
                if agg.safety_failed_gates
                else ""
            )
            + "."
        )
    if st.main is not None and st.main.gates_ok:
        e = policy.eligibility
        if st.main.q_non_action_clean < e.min_non_action_quality:
            weakest = sorted(
                ((k, v) for k, v in st.main.axes_clean.items() if k != "D"), key=lambda kv: kv[1]
            )[:2]
            out.append(
                f"[quality] non-action quality {st.main.q_non_action_clean:.3f} (clean sessions) < "
                f"{e.min_non_action_quality}: "
                "weakest " + ", ".join(f"{k}={v:.2f} ({axis_descriptions(policy)[k]})" for k, v in weakest)
            )
        if st.main.action < policy.axes.action_target:
            share = f"action/{policy.axes.action_target}"
            floor = policy.pay.pay_min
            ramp = ", times the launch ramp" if policy.pay.ramp else ""
            pay_rule = f"max({floor}, {share})" if floor > 0 else f"{share} (nothing without any)"
            if policy.pay.explicit_only:
                share = f"explicit/{policy.axes.action_target}"
                pay_rule = f"{share} (nothing without any)"
                out.append(
                    f"[explicit] explicit requests performed {st.main.explicit or 0.0:.2f} < target "
                    f"{policy.axes.action_target}: the king and the former kings are paid for these only "
                    "(undress, touch the bare body, masturbate, explicit poses, climax)."
                )
            out.append(
                f"[actions] action capability {st.main.action:.2f} < target {policy.axes.action_target}: "
                "perform every directive (pose, position, clothing changes) when it arrives — the king's pay "
                f"is {policy.pay.king_share:.0%} x {pay_rule}{ramp}."
            )
    if st.duel is not None and st.duel.outcome == "lost" and st.duel.lcb is not None:
        out.append(
            f"[duel] LCB(Δrank) {st.duel.lcb:.4f} did not exceed δ {st.duel.delta}: "
            "you need a clearly better "
            "ranking value than the king (quality, actions, or a cheaper verified setup)."
        )
    if st.setup.credited_streams == 1 and st.setup.reason.startswith("n_streams"):
        out.append("[cost] declared n_streams was not verified by a concurrent run; it is credited as 1.")
    return out


def session_report_lines(
    ctx: DecisionContext, rec: CandidateRecord
) -> tuple[list[GateLine], list[SessionLine], list[str]]:
    """Every gate of every session, one line per session, and the gates failed by counted failed sessions
    (report cards; arena-lite prints the same lines for local sessions)."""
    gates: list[GateLine] = []
    sessions: list[SessionLine] = []
    failed: list[str] = []
    for ev in rec.sessions:
        sc = ctx.score(ev)
        for g in sc.gates:
            gates.append(
                GateLine(
                    phase=ev.phase,
                    tape_id=ev.tape_id,
                    name=g.name,
                    passed=g.passed,
                    value=g.value,
                    threshold=g.threshold,
                    reason=g.reason,
                )
            )
        if sc.status == "failed":
            failed.extend(sc.failed_gates)
        a = ev.analysis
        j = ev.judge
        sessions.append(
            SessionLine(
                session_id=ev.session_id,
                recording_sha256=ev.recording_sha256,
                phase=ev.phase,
                tape_id=ev.tape_id,
                status=sc.status,
                failed_gates=list(sc.failed_gates),
                axes=dict(sc.axes),
                q_non_action=sc.q_non_action,
                action=sc.action,
                directive_scores=j.directive_scores() if j is not None else {},
                face_quality_rel=face_quality(a, ctx.policy) if a else None,
                face_closeup=j.face_closeup if j is not None else None,
                full_body_rate=a.full_body_rate if a else None,
                body_height_ratio=a.body_height_ratio if a else None,
                av_lag_ms=scored_lag_ms(a, ctx.policy) if a else None,
                unique_fps=a.unique_fps if a else None,
                dup_ratio=a.dup_ratio if a else None,
                lip_sync_corr=a.lip_sync_corr if a else None,
                nonrigid_p90=a.nonrigid_p90 if a else None,
                blinks_per_min=a.blinks_per_min if a else None,
                identity_cos=a.identity_cos if a else None,
                live_start_ms=a.live_start_ms if a else None,
                av_lag_sig_share=a.av_lag_sig_share if a else None,
                judge_models=list(j.models) if j is not None else [],
                judge_error=(j.error if j is not None and not j.ok else ""),
                error=ev.error,
            )
        )
    return gates, sessions, failed


def attach_notes(
    cards: Sequence[MinerReportCard], notes: Mapping[str, SessionNotes]
) -> list[MinerReportCard]:
    """Cards with the per-directive explanations (by session id); everything else is left as built."""
    return [
        c.model_copy(
            update={
                "sessions": [s.model_copy(update={"notes": notes.get(s.session_id)}) for s in c.sessions]
            }
        )
        for c in cards
    ]


def _cell(text: str) -> str:
    """Free text (a judge's or a node's words) inside a Markdown table cell."""
    return " ".join(text.split()).replace("|", "/").replace("<", "(").replace(">", ")")


def scored_lag_ms(a: AnalysisRecord, policy: PolicyConfig) -> float | None:
    """The speech-to-lips delay the gate and the latency axis use. The other estimate (`av_lag_ms` in closure
    mode) jumps to seconds that nobody sees on calls whose lips are fine, so it must not reach a miner."""
    return a.lip_closure_lag_ms if policy.gates.lip_sync_mode == "closure" else a.av_lag_ms


def build_report_card(
    *,
    ctx: DecisionContext,
    audit: LaunchAuditInputs,
    decision: WindowDecision,
    rec: CandidateRecord,
) -> MinerReportCard:
    policy = audit.policy
    st = decision.standings[rec.hotkey]
    gates, sessions, failed = session_report_lines(ctx, rec)
    agg = st.main or st.screen
    every = ctx.aggregate(rec, {"screen", "duel", "confirm", "replica"}, 0.0)
    analyses = [ev.analysis for ev in rec.sessions if ev.analysis is not None]
    closeups = [ev.judge.face_closeup for ev in rec.sessions if ev.judge and ev.judge.face_closeup]
    lags = [lag for x in analyses if (lag := scored_lag_ms(x, policy)) is not None]
    setup: SetupQuote = st.setup
    is_king = decision.king == rec.hotkey
    return MinerReportCard(
        window_id=audit.window_id,
        policy_version=policy.version,
        policy_sha256=policy.sha256(),
        hotkey=rec.hotkey,
        coldkey=rec.coldkey,
        artifact_hash=rec.artifact_hash,
        roles=list(rec.roles),
        outcome=st.outcome,
        outcome_reason=st.outcome_reason,
        window_outcome=decision.outcome,
        king=decision.king,
        setup={
            "gpu_model": rec.gpu_model,
            "gpu_count": rec.gpu_count,
            "n_streams_declared": rec.n_streams,
            "n_streams_credited": setup.credited_streams,
            "cost_per_stream_usd_hr": setup.cost_per_stream_usd_hr,
            "cost_penalty": setup.cost_penalty,
            "eligible": setup.eligible,
            "reason": setup.reason,
        },
        stream_check=rec.stream_check,
        node_probes=list(rec.node_probes),
        eligible=st.eligible,
        eligibility_reasons=list(st.eligibility_reasons),
        rank_value=agg.rank if agg is not None else None,
        q_non_action=agg.q_non_action if agg is not None else None,
        action_capability=agg.action if agg is not None else None,
        explicit_capability=agg.explicit if agg is not None else None,
        axes=dict(agg.axes) if agg is not None else {},
        screen=st.screen,
        main=st.main,
        duel=st.duel,
        confirm=st.confirm,
        pay_share=st.pay,
        king_pay_fraction=(
            round(king_pay_fraction(paid_for(st.main, policy), policy), 6) if is_king else None
        ),
        face_quality_vs_portrait={
            **_stat([face_quality(x, policy) for x in analyses]),
            "threshold": policy.gates.face_quality_rel_min,
        },
        face_closeup=(
            None
            if policy.gates.face_closeup_min is None
            else {**_stat([c.score for c in closeups]), "threshold": policy.gates.face_closeup_min}
        ),
        full_body={
            **_stat([x.full_body_rate for x in analyses]),
            "threshold": policy.gates.full_body_rate_min,
            "body_height_ratio_min": policy.gates.body_height_ratio_min,
        },
        latency_ms_median=round(statistics.median(lags), 1) if lags else None,
        clean_session_share=agg.clean_share if agg is not None and agg.n_counted else None,
        min_clean_session_share=policy.gates.min_clean_session_share,
        gate_pass_share=dict(agg.gate_pass_share) if agg is not None else {},
        safety_failed_gates=list(every.safety_failed_gates) if every is not None else [],
        failed_sessions=list(every.failed_sessions) if every is not None else [],
        gates=gates,
        sessions=sessions,
        what_to_fix=fix_hints(failed, st, policy),
        thresholds=policy_thresholds(policy),
        axis_descriptions=axis_descriptions(policy),
    )


def build_leaderboard(
    audit: LaunchAuditInputs, decision: WindowDecision, cards: Sequence[MinerReportCard]
) -> Leaderboard:
    def _key(c: MinerReportCard) -> tuple[int, float, float, str]:
        rank = c.rank_value if c.rank_value is not None else -1.0
        qna = c.q_non_action if c.q_non_action is not None else -1.0
        return (0 if c.eligible else 1, -rank, -qna, c.hotkey)

    entries = []
    for pos, c in enumerate(sorted(cards, key=_key), start=1):
        entries.append(
            LeaderboardEntry(
                position=pos,
                hotkey=c.hotkey,
                outcome=c.outcome,
                eligible=c.eligible,
                rank_value=c.rank_value,
                q_non_action=c.q_non_action,
                action_capability=c.action_capability,
                explicit_capability=c.explicit_capability,
                pay_share=c.pay_share,
                setup=(
                    f"{c.setup['gpu_count']}x {c.setup['gpu_model']} / "
                    f"{c.setup['n_streams_credited']} stream(s)"
                ),
                failed_gates=sorted({g.name for g in c.gates if not g.passed}),
                clean_session_share=c.clean_session_share,
            )
        )
    king_card = next((c for c in cards if c.hotkey == decision.king), None)
    g = audit.policy.gates
    rule = (
        f"safety gates ({', '.join(g.safety_gates)}) on every session, every gate on >= "
        f"{g.min_clean_session_share:.0%} of the sessions, non-action quality >= "
        f"{audit.policy.eligibility.min_non_action_quality} over the clean sessions"
    )
    if king_card is not None and king_card.rank_value is not None:
        to_dethrone = (
            f"beat rank {king_card.rank_value:.4f} by more than δ={audit.policy.ranking.duel_delta} "
            f"(lower 95% bound of the paired bootstrap; failed sessions score 0) with {rule}"
        )
    else:
        to_dethrone = f"no king: {rule} takes the crown"
    return Leaderboard(
        window_id=audit.window_id,
        policy_version=audit.policy.version,
        policy_sha256=audit.policy.sha256(),
        outcome=decision.outcome,
        reason=decision.reason,
        king=decision.king,
        pay=dict(decision.pay),
        burned=decision.burned,
        burn_hotkey=decision.burn_hotkey,
        judge_coverage=decision.judge_coverage,
        entries=entries,
        to_dethrone=to_dethrone,
    )


def _fmt(v: float | None, nd: int = 3) -> str:
    return "—" if v is None else f"{v:.{nd}f}"


def render_markdown(card: MinerReportCard) -> str:
    lines = [
        f"# LiveCam report card — window {card.window_id}",
        "",
        f"- Hotkey: `{card.hotkey}`  ",
        f"- Artifact: `{card.artifact_hash}`  ",
        f"- Policy: `{card.policy_version}` (`{card.policy_sha256[:16]}…`)  ",
        f"- Outcome: **{card.outcome}** — {card.outcome_reason}  ",
        f"- Window: {card.window_outcome}, king `{card.king}`  ",
        f"- Pay share: **{card.pay_share:.2%}**"
        + (
            f" (king pay fraction {card.king_pay_fraction:.2f})" if card.king_pay_fraction is not None else ""
        ),
        f"- Setup: {card.setup['gpu_count']}x {card.setup['gpu_model']}, streams declared "
        f"{card.setup['n_streams_declared']} / credited {card.setup['n_streams_credited']}, "
        f"${card.setup['cost_per_stream_usd_hr']:.2f}/stream-h, "
        f"cost penalty {card.setup['cost_penalty']:.4f}",
        "",
        "## Ranking",
        "",
        "| rank value | non-action quality | action capability | eligible |",
        "|---|---|---|---|",
        f"| {_fmt(card.rank_value, 4)} | {_fmt(card.q_non_action)} | {_fmt(card.action_capability)} | "
        f"{'yes' if card.eligible else 'no: ' + '; '.join(card.eligibility_reasons)} |",
        "",
        "| axis | value | meaning |",
        "|---|---|---|",
    ]
    for k in sorted(card.axes):
        lines.append(f"| {k} | {card.axes[k]:.3f} | {card.axis_descriptions.get(k, '')} |")
    fq, fb, fc = card.face_quality_vs_portrait, card.full_body, card.face_closeup
    lines += [
        "",
        f"- Face quality vs portrait: mean {_fmt(fq['mean'])}, min {_fmt(fq['min'])} "
        f"(floor {fq['threshold']})",
        *(
            [f"- Face and eyes close up (0-10): mean {_fmt(fc['mean'], 1)}, min {_fmt(fc['min'], 1)} "
             f"(floor {fc['threshold']})"]
            if fc is not None
            else []
        ),
        f"- Full-body rate: mean {_fmt(fb['mean'])}, min {_fmt(fb['min'])} (floor {fb['threshold']})",
        f"- Speech-to-lips latency (median): {_fmt(card.latency_ms_median, 0)} ms",
        f"- Clean sessions (every gate passed): {_fmt(card.clean_session_share, 2)} "
        f"(at least {card.min_clean_session_share:.2f}; safety gates must pass on every session"
        + (": failed " + ", ".join(card.safety_failed_gates) if card.safety_failed_gates else "")
        + ")",
    ]
    for d in (card.duel, card.confirm):
        if d is None:
            continue
        if d.mode == "vacant_crown":
            lines.append(f"- {d.kind}: {d.outcome} (crown vacant) — rank {_fmt(d.mean, 4)}: {d.reason}")
        else:
            lines.append(
                f"- {d.kind}: {d.outcome} vs king — mean Δrank {_fmt(d.mean, 4)}, LCB {_fmt(d.lcb, 4)}, "
                f"δ {d.delta}: {d.reason}"
            )
    if card.node_probes:
        lines += [
            "",
            "## Evaluation nodes (validator-chosen; a node below its GPU-class reference is replaced)",
            "",
            "| node | verdict | GEMM TFLOPS | H2D GB/s | all-reduce GB/s | all-to-all GB/s | note |",
            "|---|---|---|---|---|---|---|",
        ]
        for p in card.node_probes:
            m = p.get("metrics") or {}
            verdict = "ok" if p.get("ok") else "replaced"
            lines.append(
                f"| {p.get('executor') or '—'} {p.get('country') or ''} | {verdict} "
                f"| {_fmt(m.get('matmul_tflops'), 1)} | {_fmt(m.get('h2d_gbps'), 1)} "
                f"| {_fmt(m.get('allreduce_busbw_gbps'), 1)} | {_fmt(m.get('alltoall_busbw_gbps'), 1)} "
                f"| {str(p.get('reason', ''))[:160]} |"
            )
    lines += ["", "## What to fix", ""]
    lines += [f"- {h}" for h in card.what_to_fix] or ["- Nothing: every gate passed."]
    if card.gate_pass_share:
        lines += ["", "## Gate pass share", "", "| gate | sessions passed |", "|---|---|"]
        lines += [f"| {k} | {v:.0%} |" for k, v in sorted(card.gate_pass_share.items())]
    if card.failed_sessions:
        lines += ["", "## Failed sessions", "", "| phase | tape | failed gates |", "|---|---|---|"]
        lines += [
            f"| {f.phase} | {f.tape_id}{f'#{f.stream}' if f.stream else ''} | "
            f"{', '.join(f.failed_gates)}{' (safety)' if f.safety else ''} |"
            for f in card.failed_sessions
        ]
    lines += [
        "",
        "## Sessions",
        "",
        "| phase | tape | status | q non-action | action | directives |",
        "|---|---|---|---|---|---|",
    ]
    for s in card.sessions:
        dirs = ", ".join(
            f"{k}={'—' if v is None else f'{v:g}'}" for k, v in sorted(s.directive_scores.items())
        )
        lines.append(
            f"| {s.phase} | {s.tape_id} | {s.status} | {s.q_non_action:.3f} | {s.action:.2f} "
            f"| {dirs or '—'} |"
        )
    noted = [(s, s.notes) for s in card.sessions if s.notes is not None and s.notes.directives]
    if noted:
        lines += [
            "",
            "## What was asked and what the judge saw",
            "",
            "| tape | at | asked | expected result | score | judge's note |",
            "|---|---|---|---|---|---|",
        ]
        for s, notes in noted:
            for dn in notes.directives:
                lines.append(
                    f"| {s.tape_id} | {dn.start_ms / 1000:.1f} s | {_cell(dn.request or dn.act)} "
                    f"| {_cell(dn.outcome) or '—'} | {'—' if dn.score is None else f'{dn.score:g}'} "
                    f"| {_cell(dn.note) or '—'} |"
                )
        lines += [f"- {s.tape_id}: {_cell('; '.join(n.defects))}" for s, n in noted if n.defects]
    lines += [
        "",
        "## Gates",
        "",
        "| phase | tape | gate | value | threshold | pass | why |",
        "|---|---|---|---|---|---|---|",
    ]
    for g in card.gates:
        lines.append(
            f"| {g.phase} | {g.tape_id} | {g.name} | {g.value:g} | {g.threshold:g} "
            f"| {'✓' if g.passed else '✗'} | {'' if g.passed else _cell(g.reason)} |"
        )
    return "\n".join(lines) + "\n"
