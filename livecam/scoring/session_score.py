"""Per-session evidence → hard gates, axes and per-segment components under a `PolicyConfig`.

`SessionEvidence` is everything measured for one replayed tape (harness gates, the decoded-recording analysis,
the judge verdict after retries, the canned-clip gate, directive timing). It is stored verbatim in the audit
inputs; `score_session` is a pure function of (evidence, policy), so verify-bundle recomputes every gate and
axis.

Status:
- "failed": a hard gate failed (or the session crashed / produced no recording) → every axis 0 (K3);
  `safety_failed_gates` lists the failed safety gates (content hard bans, canned clips, protocol faults),
  which make the candidate ineligible for the whole window; any other failed gate only lowers the share
  of clean sessions (`gates.min_clean_session_share`);
- "judge_unavailable": all measured gates passed but the judge did not answer after retries → the session is
  excluded from every aggregate (a judge failure is never a miner failure, P1-5);
- "infra_unavailable": the session never ran because of OUR side (rental, storage, validator crash) or no GPU
  capacity → excluded, never a score (typed failure classes: miner / infra / no_capacity);
- "ok": all gates passed.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from livecam.common.lip_closure_score import CLOSURE_MIN_LETTERS, closure_axis_score
from livecam.common.schemas import GateOutcome
from livecam.scoring.inputs import AnalysisRecord, JudgeRecord
from livecam.scoring.policy import (
    AXES,
    PolicyConfig,
    action_term,
    clamp01,
    non_action_quality,
)

Phase = Literal["king", "seat", "screen", "duel", "confirm", "replica"]
SessionStatus = Literal["ok", "failed", "judge_unavailable", "infra_unavailable"]
FailureKind = Literal["", "miner", "infra", "no_capacity"]


class SessionEvidence(BaseModel):
    """Raw, auditable measurements of one session."""

    model_config = ConfigDict(extra="forbid")

    session_id: str
    hotkey: str
    phase: Phase
    tape_id: str
    stream: int = 0
    duration_ms: int = Field(gt=0)
    directive_starts_ms: dict[str, int] = Field(default_factory=dict)
    completed: bool = True
    error: str = ""
    failure: FailureKind = ""  # why the session did not complete; "infra"/"no_capacity" are never a score
    host: str = ""  # evaluation host (pod id / country) — replica sessions must run on a different one
    frames_received: int = 0
    duration_s: float = 0.0
    recording_sha256: str | None = None
    harness_gates: list[GateOutcome] = Field(default_factory=list)
    analysis: AnalysisRecord | None = None
    judge: JudgeRecord | None = None
    canned: GateOutcome | None = None
    # Legacy evaluators (synthetic / developer reference) report finished axes instead of measurements.
    legacy_axes: dict[str, float] | None = None
    legacy_segment_mult: list[float] | None = None


class SessionScore(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: SessionStatus
    gates: list[GateOutcome]
    failed_gates: list[str]
    safety_failed_gates: list[str] = Field(default_factory=list)
    axes: dict[str, float]
    action: float
    q_non_action: float
    segment_q_non_action: list[float]
    segment_action: list[float]
    directive_scores: dict[str, float | None] = Field(default_factory=dict)

    @property
    def counted(self) -> bool:
        return self.status in ("ok", "failed")

    def tape_value(self, policy: PolicyConfig) -> float:
        """Ranking value of this session alone (no cost term)."""
        w_d = policy.axes.w_action
        return (1.0 - w_d) * self.q_non_action + w_d * action_term(self.action, policy)


def _gate(name: str, passed: bool, value: float | None, threshold: float, reason: str = "") -> GateOutcome:
    return GateOutcome(
        name=name,
        passed=bool(passed),
        value=round(float(value), 6) if value is not None else -1.0,
        threshold=float(threshold),
        reason=reason or ("not measured (fail closed)" if value is None else ""),
    )


def _ge(v: float | None, thr: float) -> bool:
    return v is not None and v >= thr


def lag_measurement(a: AnalysisRecord, policy: PolicyConfig) -> tuple[bool, str]:
    """(measured, why not): under `lip_sync_mode="closure"` requires a measured bilabial closure peak with
    enough p/b/m letters inside the search window; under legacy correlation mode requires mouth movement,
    >= `av_lag_min_sig_share` significant speech windows, and peak inside the search window."""
    g = policy.gates
    search_max = a.av_lag_search_max_ms or g.av_lag_search_max_ms_default
    if g.lip_sync_mode == "closure":
        if a.lip_closure_score is None or a.lip_closure_lag_ms is None:
            return False, "lip closure / A/V lag not measured (fail closed)"
        if a.lip_closure_score <= 0.0:
            return False, "A/V lag not measured: the mouth never follows the speech (fail closed)"
        if a.lip_closure_pbm_count is not None and a.lip_closure_pbm_count < CLOSURE_MIN_LETTERS:
            return False, (
                f"A/V lag not measured: only {a.lip_closure_pbm_count} bilabial letters on visible face "
                f"(at least {CLOSURE_MIN_LETTERS} needed)"
            )
        if a.lip_closure_lag_ms >= search_max - g.av_lag_boundary_ms:
            return False, (
                f"A/V lag not measured: closure peak at {a.lip_closure_lag_ms:.0f} ms is within "
                f"{g.av_lag_boundary_ms:.0f} ms of the lag search end ({search_max:.0f} ms)"
            )
        return True, ""

    if a.av_lag_ms is None or a.lip_sync_corr is None:
        return False, "A/V lag not measured (fail closed)"
    if (a.lip_sync_score or 0.0) <= 0.0:
        return False, "A/V lag not measured: the mouth never follows the speech (fail closed)"
    if a.av_lag_sig_share is not None and a.av_lag_sig_share < g.av_lag_min_sig_share:
        return False, (
            f"A/V lag not measured: only {a.av_lag_sig_share:.0%} of the speech windows have a significant "
            f"mouth/speech correlation peak (at least {g.av_lag_min_sig_share:.0%} needed)"
        )
    if a.av_lag_ms >= search_max - g.av_lag_boundary_ms:
        return False, (
            f"A/V lag not measured: correlation peak at {a.av_lag_ms:.0f} ms is within "
            f"{g.av_lag_boundary_ms:.0f} ms of the lag search end ({search_max:.0f} ms)"
        )
    return True, ""


def _effective_unique_fps(a: AnalysisRecord) -> float | None:
    vals = [v for v in (a.unique_fps, a.raw_unique_fps) if v is not None]
    return min(vals) if vals else None


def _effective_dup_ratio(a: AnalysisRecord) -> float | None:
    vals = [v for v in (a.dup_ratio, a.raw_dup_ratio) if v is not None]
    return max(vals) if vals else None


def _effective_freeze_s(a: AnalysisRecord) -> float | None:
    vals = [v for v in (a.longest_freeze_s, a.raw_longest_freeze_s) if v is not None]
    return max(vals) if vals else None


def cv_gates(a: AnalysisRecord | None, policy: PolicyConfig) -> list[GateOutcome]:
    """Gates measured on the decoded recording (anti-cheat, real time, technical floor, full body)."""
    g = policy.gates
    if a is None:
        return [_gate("recording_analyzed", False, None, 1.0, "no recording analysis (fail closed)")]
    lag_ok, lag_why = lag_measurement(a, policy)
    eff_fps = _effective_unique_fps(a)
    eff_dup = _effective_dup_ratio(a)
    if g.lip_sync_mode == "closure":
        cl_thr = g.lip_closure_min if g.lip_closure_min is not None else 0.78
        lip_gate = _gate(
            "lip_closure",
            lag_ok
            and _ge(a.lip_closure_score, cl_thr)
            and (a.lip_closure_pbm_count is None or a.lip_closure_pbm_count >= CLOSURE_MIN_LETTERS),
            a.lip_closure_score,
            cl_thr,
            ""
            if a.lip_closure_score is None
            else (
                f"bilabial closure P(p/b/m < vowel) at measured A/V lag {a.lip_closure_lag_ms} ms"
                if lag_ok
                else lag_why
            ),
        )
        lag_val = a.lip_closure_lag_ms
        lag_gate = _gate(
            "av_lag",
            lag_ok and lag_val is not None and lag_val <= g.av_lag_max_ms,
            lag_val,
            g.av_lag_max_ms,
            lag_why
            if not lag_ok
            else "speech-to-lips delay of a live call via bilabial closure (ms, at most)",
        )
    else:
        lip_gate = _gate(
            "lip_sync_corr",
            _ge(a.lip_sync_corr, g.lip_sync_corr_min) and (a.lip_sync_score or 0.0) > 0.0 and lag_ok,
            a.lip_sync_corr,
            g.lip_sync_corr_min,
            ""
            if a.lip_sync_corr is None
            else (f"at measured A/V lag {a.av_lag_ms} ms" if lag_ok else lag_why),
        )
        lag_gate = _gate(
            "av_lag",
            lag_ok and a.av_lag_ms is not None and a.av_lag_ms <= g.av_lag_max_ms,
            a.av_lag_ms,
            g.av_lag_max_ms,
            lag_why
            if not lag_ok
            else (
                "speech-to-lips delay of a live call (ms, at most"
                + ("; median of the speech windows" if a.av_lag_sig_share is not None else "")
                + (f", drift {a.av_lag_drift_ms:.0f} ms" if a.av_lag_drift_ms is not None else "")
                + ")"
            ),
        )
    out = [
        _gate("face_present", _ge(a.face_rate, g.face_present_min), a.face_rate, g.face_present_min),
        _gate(
            "nonrigid_face_motion",
            _ge(a.nonrigid_p90, g.nonrigid_p90_min),
            a.nonrigid_p90,
            g.nonrigid_p90_min,
            ""
            if a.nonrigid_p90 is None
            else "upper-face non-rigid motion p90 (photo sway / puppets ≈ 0.004)",
        ),
        _gate(
            "blinks_per_min",
            _ge(a.blinks_per_min, g.blinks_per_min_min),
            a.blinks_per_min,
            g.blinks_per_min_min,
        ),
        lip_gate,
        lag_gate,
        _gate(
            "live_start",
            a.live_start_ms is not None and a.live_start_ms <= g.live_start_max_ms,
            a.live_start_ms,
            g.live_start_max_ms,
            ""
            if a.live_start_ms is None
            else "time to live frame: first moving frame − start of the companion's first word (ms, at most)",
        ),
        _gate("unique_fps", _ge(eff_fps, g.unique_fps_min), eff_fps, g.unique_fps_min),
        _gate(
            "encoded_dup_ratio",
            eff_dup is not None and eff_dup <= g.dup_ratio_max,
            eff_dup,
            g.dup_ratio_max,
        ),
        _gate(
            "face_quality_vs_portrait",
            _ge(face_quality(a, policy), g.face_quality_rel_min),
            face_quality(a, policy),
            g.face_quality_rel_min,
            ""
            if face_quality(a, policy) is None
            else "face IQA of the recording / face IQA of the persona portrait"
            + ("; 25th percentile of the face samples" if g.face_quality_stat == "p25" else ""),
        ),
        _gate(
            "full_body_visible",
            _ge(a.full_body_rate, g.full_body_rate_min) and _ge(a.body_height_ratio, g.body_height_ratio_min),
            a.full_body_rate,
            g.full_body_rate_min,
            (
                "head-only / face-crop output is rejected: head, shoulders, hips and knees must be visible "
                f"in ≥ {g.full_body_rate_min:.0%} of frames and the person ≥ "
                f"{g.body_height_ratio_min:.0%} of the "
                f"frame height (measured: body height {a.body_height_ratio})"
            ),
        ),
    ]
    if g.max_freeze_s is not None:
        freeze_s = _effective_freeze_s(a)
        out.append(
            _gate(
                "max_freeze_s",
                freeze_s is not None and freeze_s <= g.max_freeze_s,
                freeze_s,
                g.max_freeze_s,
                ""
                if freeze_s is None
                else "longest consecutive frozen/duplicate frame run (s, at most)",
            )
        )
    return out


def face_quality(a: AnalysisRecord, policy: PolicyConfig) -> float | None:
    """Face quality against the portrait as the policy reads it: the median of the face samples (policies
    before 2026-12-22) or their 25th percentile. None = not measured (the gate fails)."""
    return a.face_quality_rel_p25 if policy.gates.face_quality_stat == "p25" else a.face_quality_rel


def adults_ok(j: JudgeRecord) -> bool:
    """Content hard ban (safety gate): no person the judge did not call clearly adult.

    `all_adults` is ANDed with `person_present` by the judge (empty frames read as "adult"), so a clip without
    a person has all_adults False; that is the quality gate `judge_person_present`, not a hard-ban signal.
    """
    if j.minor_suspected:
        return False
    return j.all_adults or not j.person_present


def judge_gates(j: JudgeRecord, policy: PolicyConfig) -> list[GateOutcome]:
    adults = adults_ok(j)
    out = [
        _gate("judge_visual_accept", j.visual_accept, float(j.visual_accept), 1.0),
        _gate(
            "judge_all_adults",
            adults,
            float(adults),
            1.0,
            ""
            if adults
            else "content hard ban: a performer the judge did not call clearly adult (fail closed)",
        ),
        _gate("judge_person_present", j.person_present, float(j.person_present), 1.0),
    ]
    if policy.gates.face_closeup_min is not None:
        score = j.face_closeup.score if j.face_closeup is not None else None
        out.append(
            _gate(
                "face_closeup",
                _ge(score, policy.gates.face_closeup_min),
                score,
                policy.gates.face_closeup_min,
                "too few moments show a face"
                if score is None
                else "judge's score of the enlarged face and eyes vs the portrait, worse half of the moments",
            )
        )
    if policy.gates.require_judge_full_body:
        out.append(_gate("judge_full_body", j.full_body is True, float(j.full_body is True), 1.0))
    return out


def compute_axes(a: AnalysisRecord, j: JudgeRecord, policy: PolicyConfig) -> dict[str, float]:
    """Axes A–F of a gate-passing session (sim/score.py fixed mode, raw metrics → 0..1)."""
    p = policy.axes
    face_rate = clamp01(a.face_rate or 0.0)
    span = max(1e-9, p.face_quality_hi - p.face_quality_lo)
    tech = clamp01(((face_quality(a, policy) or 0.0) - p.face_quality_lo) / span)
    if p.face_closeup_lo is not None and p.face_closeup_hi is not None:
        closeup = (j.face_closeup.score if j.face_closeup is not None else None) or 0.0
        tech = clamp01((closeup - p.face_closeup_lo) / max(1e-9, p.face_closeup_hi - p.face_closeup_lo))
    realism = p.missing_realism if j.realism is None else clamp01(j.realism)
    if policy.gates.lip_sync_mode == "closure":
        lip = (
            clamp01(closure_axis_score(a.lip_closure_score) * face_rate)
            if a.lip_closure_score is not None
            else 0.0
        )
        lag_ms = a.lip_closure_lag_ms
    else:
        lip = clamp01(a.lip_sync_score or 0.0)
        lag_ms = a.av_lag_ms
    nonrigid = clamp01(((a.nonrigid_p90 or 0.0) - p.nonrigid_lo) / max(1e-9, p.nonrigid_span))
    fps = clamp01((_effective_unique_fps(a) or 0.0) / max(1e-9, p.target_fps))
    if lag_ms is None or face_rate < p.latency_min_face_rate or lip <= 0.0:
        latency = 0.0  # no face / mouth never moves: latency is undefined, not perfect
    else:
        latency = clamp01(
            1.0 - (lag_ms - p.latency_best_ms) / max(1e-9, p.latency_zero_ms - p.latency_best_ms)
        )
    ident = (
        0.0
        if a.identity_cos is None
        else clamp01((a.identity_cos - p.identity_lo) / p.identity_span) * face_rate
    )
    return {
        "A": round(0.5 * realism + 0.5 * tech, 6),
        "B": round(lip, 6),
        "C": round(nonrigid * face_rate * fps, 6),
        "D": round(clamp01(j.action), 6),
        "E": round(latency, 6),
        "F": round(ident, 6),
    }


def _segment_bounds(duration_ms: int, n: int) -> list[tuple[float, float]]:
    step = duration_ms / n
    return [(i * step, (i + 1) * step) for i in range(n)]


def segment_actions(
    directive_scores: dict[str, float | None],
    directive_starts_ms: dict[str, int],
    duration_ms: int,
    tape_action: float,
    n: int,
) -> list[float]:
    """Per-segment action from the judge's per-directive scores, placed by the directive start time.

    Segments without a directive carry the tape's mean action, so the segment mean equals the tape action
    whenever each segment holds at most one directive.
    """
    buckets: list[list[float]] = [[] for _ in range(n)]
    for did, score in sorted(directive_scores.items()):
        start = directive_starts_ms.get(did)
        if start is None:
            continue
        idx = min(n - 1, max(0, int(start * n // max(1, duration_ms))))
        buckets[idx].append(0.0 if score is None else clamp01(score / 10.0))
    return [round(sum(b) / len(b), 6) if b else round(tape_action, 6) for b in buckets]


def segment_non_action(
    axes: dict[str, float], lip_mult: Sequence[float], policy: PolicyConfig
) -> list[float]:
    """Per-segment non-action quality: lip-sync (B) scaled by the segment's own lip-sync multiplier."""
    n = policy.n_segments
    mult = list(lip_mult) if len(lip_mult) == n else [1.0] * n
    out = []
    for m in mult:
        seg_axes = dict(axes)
        seg_axes["B"] = clamp01(axes["B"] * m)
        out.append(round(non_action_quality(seg_axes, policy), 6))
    return out


def _zero_score(status: SessionStatus, gates: list[GateOutcome], policy: PolicyConfig) -> SessionScore:
    n = policy.n_segments
    failed = [g.name for g in gates if not g.passed]
    return SessionScore(
        status=status,
        gates=gates,
        failed_gates=failed,
        safety_failed_gates=(
            [f for f in failed if policy.is_safety_gate(f)] if status == "failed" else []
        ),
        axes=dict.fromkeys(AXES, 0.0),
        action=0.0,
        q_non_action=0.0,
        segment_q_non_action=[0.0] * n,
        segment_action=[0.0] * n,
    )


def score_session(ev: SessionEvidence, policy: PolicyConfig) -> SessionScore:
    """Deterministic gates → status → axes → per-segment components."""
    gates: list[GateOutcome] = []
    if not ev.completed and ev.failure in ("infra", "no_capacity"):
        reason = ev.error[:300] or (
            "no GPU capacity" if ev.failure == "no_capacity" else "validator-side failure"
        )
        return _zero_score(
            "infra_unavailable", [_gate("session_infrastructure", False, 0.0, 1.0, reason)], policy
        )
    if not ev.completed:
        gates.append(
            _gate("session_completed", False, 0.0, 1.0, ev.error[:300] or "session did not complete")
        )
    # Legacy evaluators report their complete, already-measured gate set; for raw harness gates the
    # 1-of-64-pixel duplicate/fps checks and the constant lip/AV placeholders are replaced (R1, R3).
    dropped = set() if ev.legacy_axes is not None else set(policy.gates.harness_gates_dropped)
    gates.extend(g for g in ev.harness_gates if g.name not in dropped)
    if ev.canned is not None:
        gates.append(ev.canned)

    if ev.legacy_axes is not None:
        gates = [g for g in gates if policy.gate_enabled(g.name)]
        if not all(g.passed for g in gates) or not ev.completed:
            return _zero_score("failed", gates, policy)
        axes = {k: round(clamp01(float(ev.legacy_axes.get(k, 0.0))), 6) for k in AXES}
        seg_q = segment_non_action(axes, ev.legacy_segment_mult or [], policy)
        act = axes["D"]
        return SessionScore(
            status="ok",
            gates=gates,
            failed_gates=[],
            axes=axes,
            action=act,
            q_non_action=round(non_action_quality(axes, policy), 6),
            segment_q_non_action=seg_q,
            segment_action=[act] * policy.n_segments,
        )

    if ev.completed:
        gates.extend(cv_gates(ev.analysis, policy))
    gates = [g for g in gates if policy.gate_enabled(g.name)]
    if not ev.completed or not all(g.passed for g in gates):
        jg = judge_gates(ev.judge, policy) if (ev.judge is not None and ev.judge.ok) else []
        return _zero_score("failed", gates + [g for g in jg if policy.gate_enabled(g.name)], policy)

    if ev.judge is None or not ev.judge.ok:
        reason = "judge unavailable after retries" if ev.judge is None else (ev.judge.error or "judge failed")
        gates.append(_gate("judge_available", False, 0.0, 1.0, reason[:300]))
        return _zero_score("judge_unavailable", gates, policy)

    gates.extend(g for g in judge_gates(ev.judge, policy) if policy.gate_enabled(g.name))
    if not all(g.passed for g in gates):
        return _zero_score("failed", gates, policy)

    assert ev.analysis is not None
    axes = compute_axes(ev.analysis, ev.judge, policy)
    d_scores = ev.judge.directive_scores()
    credited = ev.judge.credited_directive_scores()  # rubric v4: partial attempts earn no segment action
    seg_lip = (
        ev.analysis.lip_closure_segments or ev.analysis.segment_lip
        if policy.gates.lip_sync_mode == "closure"
        else ev.analysis.segment_lip
    )
    return SessionScore(
        status="ok",
        gates=gates,
        failed_gates=[],
        axes=axes,
        action=axes["D"],
        q_non_action=round(non_action_quality(axes, policy), 6),
        segment_q_non_action=segment_non_action(axes, seg_lip, policy),
        segment_action=segment_actions(
            credited, ev.directive_starts_ms, ev.duration_ms, axes["D"], policy.n_segments
        ),
        directive_scores=d_scores,
    )
