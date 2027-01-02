"""Launch-stage scoring policy as a typed, versioned config (docs/scoring-policy.md, 2026-12-19).

Everything a window decision depends on lives in `PolicyConfig`: hard gates and their thresholds, the
portrait-anchored technical floor, the full-body requirement, axis formulas and weights, eligibility, the
single ranking value, the additive cost term, pay/burn rules and the published ratchet schedule. The config is
serialised into every window's audit inputs and its SHA-256 into the bundle, so `verify-bundle` recomputes the
decision with exactly the policy that produced it, and miners can read the thresholds in their report cards.

Changing any field is a new policy version. Thresholds only move through the ratchet schedule (announced at
least `notice_days` ahead, never retroactive).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from livecam.common.hashing import canonical_json, sha256_bytes
from livecam.common.ids import FAIR_QUEUE_FROM_WINDOW, window_open_at
from livecam.common.optional_fields import OmitUnset

AXES: tuple[str, ...] = ("A", "B", "C", "D", "E", "F")
NON_ACTION_AXES: tuple[str, ...] = ("A", "B", "C", "E", "F")
ACTION_AXIS = "D"

# Burn hotkey of SN136 (UID 24, owner-controlled): every unpaid share of the miner emission goes here.
SN136_BURN_HOTKEY = "5F1yrAtXxeXtqCgRYyVtJHZfTEQ1oxZPZ891QejsCMxZXYkQ"
SN136_BURN_UID = 24

AXIS_DESCRIPTIONS: dict[str, str] = {
    "A": "visual realism: 1/2 judge realism + 1/2 face quality relative to the persona portrait",
    "B": "lip-sync: how reliably the mouth closes on p, b and m at the measured A/V lag",
    "C": "liveness: non-rigid upper-face motion x real-time unique frame rate",
    "D": "actions: judge score of every directive (0-10 -> 0-1)",
    "E": "latency: measured speech-to-lips delay (0.2 s -> 1, 3 s -> 0)",
    "F": "identity: face embedding cosine vs the persona portrait",
}


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# Safety gates: a single failing session makes the candidate ineligible for the whole window (content hard
# bans, replays of canned output, typed protocol / miner faults incl. frame floods). Every other hard gate
# is a measurement near a threshold and is judged by the share of clean sessions
# (`min_clean_session_share`).
SAFETY_GATES: tuple[str, ...] = (
    "judge_all_adults",
    "no_canned_clips",
    "session_completed",
    "frame_rate_cap",
)


class GatePolicy(OmitUnset, _Frozen):
    """Hard gates. A session that fails any of them scores 0 on every axis (K3).

    Eligibility over a set of sessions (king/duel/confirm; screen; replica): no safety gate may fail on any
    session, and at least `min_clean_session_share` of the sessions must pass every gate ("clean").
    """

    # Share of a candidate's sessions that must pass every gate (2026-12-20, O1 stress test: the best real
    # full-body model passed all gates in 22 of 33 sessions; "every session" gave it ~2 % per window).
    # 0.66, not 0.67: two of three clean sessions (and 7 of 10) must qualify.
    min_clean_session_share: float = Field(default=0.66, ge=0.0, le=1.0)
    # Screening runs every screen tape (2 per window by default): one clean screen session of two is enough,
    # so one near-threshold measurement does not drop a capable model before the duels; cheats fail both.
    screen_min_clean_session_share: float = Field(default=0.5, ge=0.0, le=1.0)
    safety_gates: tuple[str, ...] = SAFETY_GATES
    # Live-call latency: speech-to-lips delay measured on the decoded recording (lag of the correlation peak).
    av_lag_max_ms: float = Field(default=8000.0, ge=0.0)
    # A correlation peak this close to the end of the lag search is "lag not measured" (the true lag may lie
    # beyond the window): the session fails the lip-sync gate.
    av_lag_boundary_ms: float = Field(default=250.0, ge=0.0)
    # Search window of analyses that do not record theirs (sim/analyze.py and analyze_recording before
    # 2026-12-20 searched 0..8 s).
    av_lag_search_max_ms_default: float = Field(default=8000.0, gt=0.0)
    # Robust lag (2026-12-20, w9301): the lag is the median of per-speech-window correlation peaks; fewer
    # than this share of windows with a significant peak = "lag not measured" (fails lip_sync_corr and
    # av_lag like the search-boundary rule). Analyses without the share (older) skip this check.
    av_lag_min_sig_share: float = Field(default=0.5, ge=0.0, le=1.0)
    # Time to live frame (2026-12-20, owner on w9301): first frame after which the decoded recording keeps
    # moving − start of the companion's first word. A frozen hold frame passes `first_frame_ms_250` in
    # milliseconds while the avatar comes alive seconds after the voice; hold / black / static frames before
    # the onset do not count. Not a safety gate. Not measured (older analyses) → fails closed.
    live_start_max_ms: float = Field(default=3000.0, ge=0.0)
    face_present_min: float = Field(default=0.80, ge=0.0, le=1.0)
    nonrigid_p90_min: float = Field(default=0.0055, ge=0.0)
    blinks_per_min_min: float = Field(default=2.0, ge=0.0)
    lip_sync_corr_min: float = Field(default=0.15, ge=-1.0, le=1.0)
    # Lip-sync mode: None = legacy RMS/mouth correlation ("lip_sync_corr"), "closure" = bilabial lip closure
    # P(mouth on p/b/m < mouth on vowels) over forced-aligned companion letters (audit/b, 2026-12-24).
    lip_sync_mode: Literal["closure"] | None = None
    lip_closure_min: float | None = Field(default=None, ge=0.0, le=1.0)
    unique_fps_min: float = Field(default=20.0, ge=0.0)
    dup_ratio_max: float = Field(default=0.35, ge=0.0, le=1.0)
    # Longest allowed consecutive freeze/duplicate run (seconds); None = unchecked (legacy policies).
    max_freeze_s: float | None = Field(default=None, ge=0.0)
    # Technical floor: TOPIQ-NR face IQA of the recording / the same metric on the persona portrait.
    face_quality_rel_min: float = Field(default=0.75, ge=0.0, le=2.0)
    # Which statistic of the face samples is compared with it: "p25" = the 25th percentile (at most a
    # quarter may be worse), None = the median (policies before 2026-12-22). With the median a model that
    # holds the clean portrait for half of the call and melts in the other half passes at any threshold.
    face_quality_stat: Literal["p25"] | None = None
    # Judge's close-ups of the face and the eyes (0-10, mean of the worse half of the moments of a
    # call, `livecam.judges.face_closeup`). None = not asked (policies before 2026-12-31). The sharpness floor
    # above stays: it is cheap and catches blurred faces, but it reads grain in the irises as detail.
    face_closeup_min: float | None = Field(default=None, ge=0.0, le=10.0)
    # Owner requirement: the companion is always visible in full body (head, shoulders, hips, knees).
    full_body_rate_min: float = Field(default=0.70, ge=0.0, le=1.0)
    body_height_ratio_min: float = Field(default=0.45, ge=0.0, le=1.0)
    require_judge_full_body: bool = False
    # Developer harness gates that are replaced by measurements on the decoded recording (R1, R3):
    # the 1-of-64-pixel duplicate/effective-fps checks and the constant lip/AV placeholders.
    harness_gates_dropped: tuple[str, ...] = (
        "duplicate_ratio_0_05",
        "effective_fps_20",
        "audio_to_lips_p95_120ms",
        "av_offset_bounds",
    )
    # Gates switched off for a controlled experiment. Must stay empty in production; every disabled gate is
    # listed in the report cards and changes the policy hash.
    disabled: tuple[str, ...] = ()

    OMIT_IF_NONE: ClassVar[frozenset[str]] = frozenset(
        {
            "face_quality_stat",
            "face_closeup_min",
            "lip_sync_mode",
            "lip_closure_min",
            "max_freeze_s",
        }
    )


class AxisPolicy(OmitUnset, _Frozen):
    """Axis formulas (sim/score.py fixed mode) and weights (sum 1)."""

    weights: dict[str, float] = Field(
        default_factory=lambda: {"A": 0.20, "B": 0.15, "C": 0.10, "D": 0.35, "E": 0.10, "F": 0.10}
    )
    action_target: float = Field(default=0.60, gt=0.0, le=1.0)
    face_quality_lo: float = 0.50  # face_quality_rel at which the technical half of A is 0
    face_quality_hi: float = 1.00  # ... and 1
    # Close-up score at which the face half of A is 0 and 1; None = that half is the sharpness metric above.
    face_closeup_lo: float | None = Field(default=None, ge=0.0, le=10.0)
    face_closeup_hi: float | None = Field(default=None, ge=0.0, le=10.0)
    missing_realism: float = Field(default=0.0, ge=0.0, le=1.0)  # fail-closed when the judge gives none
    nonrigid_lo: float = 0.0045
    nonrigid_span: float = 0.0075
    target_fps: float = 24.0
    latency_best_ms: float = 200.0
    latency_zero_ms: float = 3000.0
    latency_min_face_rate: float = 0.5
    identity_lo: float = 0.30
    identity_span: float = 0.60

    OMIT_IF_NONE: ClassVar[frozenset[str]] = frozenset({"face_closeup_lo", "face_closeup_hi"})

    @field_validator("weights")
    @classmethod
    def _check_weights(cls, v: dict[str, float]) -> dict[str, float]:
        if set(v) != set(AXES):
            raise ValueError(f"axis weights must cover exactly {AXES}, got {sorted(v)}")
        if any(w < 0 for w in v.values()):
            raise ValueError("axis weights must be >= 0")
        if abs(sum(v.values()) - 1.0) > 1e-6:
            raise ValueError(f"axis weights must sum to 1, got {sum(v.values())}")
        return v

    @property
    def w_action(self) -> float:
        return float(self.weights[ACTION_AXIS])


class EligibilityPolicy(OmitUnset, _Frozen):
    """Who may hold the crown: the gate rule on the king/duel/confirm sessions (safety gates on every session,
    every gate on >= `gates.min_clean_session_share` of them) plus these floors, which are checked on the mean
    over the CLEAN sessions only — a capable but flaky model stays eligible and simply ranks lower."""

    min_non_action_quality: float = Field(default=0.45, ge=0.0, le=1.0)
    action_floor: float = Field(default=0.0, ge=0.0, le=1.0)  # ratchets to 0.3 (see schedule)
    axis_floors: dict[str, float] = Field(default_factory=dict)  # per-axis floors replace K4's 0.05 rule
    screen_min_non_action_quality: float = Field(default=0.40, ge=0.0, le=1.0)
    # Idle stop (2026-12-29, owner): a challenger whose first this many judged calls contain no performed
    # request at all is not measured any further and earns nothing, the consolation included. A model that
    # performs 30 % of the requests is stopped by bad luck in about 1 % of the cases with 3 calls (2: 4 %).
    # None = every challenger that passes the screening plays all its calls.
    idle_stop_calls: int | None = Field(default=None, ge=1)

    OMIT_IF_NONE: ClassVar[frozenset[str]] = frozenset({"idle_stop_calls"})

    @field_validator("axis_floors")
    @classmethod
    def _check_floors(cls, v: dict[str, float]) -> dict[str, float]:
        bad = set(v) - set(AXES)
        if bad:
            raise ValueError(f"unknown axes in axis_floors: {sorted(bad)}")
        return v


class RankingPolicy(OmitUnset, _Frozen):
    """One ranking value everywhere: screening order, duels, multi-winner crowning (K5).

    rank = (1 - w_D) * Q_non_action + w_D * min(1, action / action_target) - kappa * ln(c / c_ref)
    """

    kappa: float = Field(default=0.015, ge=0.0)
    cost_floor_usd_hr: float = Field(default=0.15, gt=0.0)  # same floor as the E factor (TZ §7.4)
    require_verified_streams: bool = True  # n_streams > 1 is credited only after a concurrent-stream run
    duel_delta: float = Field(default=0.02, ge=0.0)
    duel_delta_stale: float = Field(default=0.01, ge=0.0)
    stale_king_windows: int = Field(default=30, ge=1)
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)
    early_stop_min_tapes: int = Field(default=3, ge=1)
    # Who wins among several candidates for the crown (or the consolation) of one window. None = the best rank
    # (policies before 2026-12-28). Otherwise they are compared in commit order, and a later one takes the
    # lead only by a proven win (LCB(Δrank) > δ, as against a king) or by a rank gap of at least `tie_margin`.
    # A slightly changed copy of somebody's model, committed after it, then does not win on noise.
    # 0.10: two runs of one model that performs half of its ~45 directives differ by ~0.06 in rank (1 sigma).
    tie_margin: float | None = Field(default=None, ge=0.0, le=1.0)

    OMIT_IF_NONE: ClassVar[frozenset[str]] = frozenset({"tie_margin"})


class PayRampStep(_Frozen):
    """From this many windows with a paid king on, `scale` of every payout is paid; the rest is burned."""

    after_paid_windows: int = Field(ge=0)
    scale: float = Field(gt=0.0, le=1.0)


class PayPolicy(OmitUnset, _Frozen):
    """Payout: king 80 % x max(pay_min, min(1, action/target)); places 15/5 only to
    gate-passing seat holders."""

    king_share: float = Field(default=0.80, ge=0.0, le=1.0)
    place_shares: tuple[float, float] = (0.15, 0.05)
    pay_min: float = Field(default=0.25, ge=0.0, le=1.0)
    record_bonus_share: float = Field(default=0.10, ge=0.0, le=0.10)  # no-king consolation, capped at 10 %
    record_margin: float = Field(default=0.02, ge=0.0)
    # The no-king consolation ("record bonus") is judged without these quality gates: safety and anti-cheat
    # (face, liveness, blinks, real time, full body, judge accept) still apply. 2026-12-21, owner: no king
    # when the output is not usable, but a consolation prize keeps miners working toward it at launch.
    record_bonus_waived_gates: tuple[str, ...] = (
        "lip_sync_corr",
        "av_lag",
        "live_start",
        "face_quality_vs_portrait",
    )
    burn_hotkey: str = SN136_BURN_HOTKEY
    burn_uid: int = SN136_BURN_UID
    # Launch ramp (2026-12-28, owner): the first paid windows are drafts, so they pay a part. It counts
    # windows in which a king earned something, not calendar time: with no king for weeks a calendar ramp
    # would pay the first king, the least tested payout of all, in full. None = no ramp.
    ramp: tuple[PayRampStep, ...] | None = None
    # A window moves the ramp only when its king performed at least this share of the requests (owner,
    # 2026-12-28). Otherwise nine windows of a king that hardly performs any would open full pay before a
    # model that does the job exists. None = any king that earned something.
    ramp_min_action: float | None = Field(default=None, gt=0.0, le=1.0)

    # King and former kings are paid for explicit requests only: the share of the calls' explicit requests
    # they performed, in place of the share of all requests (owner, 2027-01-02). In window 1 nobody performed
    # one, and the king was paid for waving. Explicit = the catalog does not allow it in a dressed call.
    explicit_only: bool | None = None

    OMIT_IF_NONE: ClassVar[frozenset[str]] = frozenset({"ramp", "ramp_min_action", "explicit_only"})

    @field_validator("ramp")
    @classmethod
    def _check_ramp(cls, v: tuple[PayRampStep, ...] | None) -> tuple[PayRampStep, ...] | None:
        if v is None:
            return v
        starts, scales = [s.after_paid_windows for s in v], [s.scale for s in v]
        if not v or starts[0] != 0 or starts != sorted(set(starts)) or scales != sorted(scales):
            raise ValueError("ramp steps must start at 0 paid windows, in rising order, and never pay less")
        return v

    @model_validator(mode="after")
    def _check_total(self) -> PayPolicy:
        total = self.king_share + sum(self.place_shares)
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"king_share + place_shares must equal 1.0, got {total}")
        return self


class JudgePolicy(_Frozen):
    """Judge failures are judge failures, never miner failures (P1-5)."""

    retries: int = Field(default=1, ge=0, le=3)
    min_coverage: float = Field(default=0.5, ge=0.0, le=1.0)  # below -> window void, previous payout kept


class CannedPolicy(_Frozen):
    """Canned-clip detection only against exact replays of the miner's own history (K6)."""

    max_hamming: int = Field(default=2, ge=0, le=16)
    min_run: int = Field(default=5, ge=2)
    min_distinct: int = Field(default=2, ge=1)
    history_sessions: int = Field(default=64, ge=0)


class ReplicationPolicy(_Frozen):
    """Optional: replay every session that would change the crown on a second Lium host (another country) and
    compare — counters a host that is itself a miner (SN125 bars Lium from scoring for this reason)."""

    enabled: bool = False
    max_rank_drop: float = Field(default=0.05, ge=0.0)
    require_different_host: bool = True


RatchetTrigger = Literal[
    "first_king",
    "any_face_quality_rel_at_least",
    "king_action_at_least",
    "king_median_lag_ms_at_most",
    "king_median_live_start_ms_at_most",
]


class RatchetStep(_Frozen):
    """A published future threshold change; announced `notice_days` ahead, never retroactive."""

    id: str
    param: str  # dotted path into PolicyConfig, e.g. "gates.face_quality_rel_min"
    value: float
    trigger: RatchetTrigger
    trigger_value: float | None = None
    notice_days: int = Field(default=14, ge=0)
    # "raise": the step tightens by increasing the value (floors); "lower": by decreasing it (ceilings).
    direction: Literal["raise", "lower"] = "raise"
    note: str = ""


def _launch_ratchets() -> tuple[RatchetStep, ...]:
    return (
        RatchetStep(
            id="tech-floor-0.80",
            param="gates.face_quality_rel_min",
            value=0.80,
            trigger="first_king",
            note="technical floor 0.80 x portrait after the first king",
        ),
        RatchetStep(
            id="tech-floor-0.85",
            param="gates.face_quality_rel_min",
            value=0.85,
            trigger="any_face_quality_rel_at_least",
            trigger_value=0.90,
            note="0.85 once any model reaches 0.90: rejects 480p-class output at any price",
        ),
        RatchetStep(
            id="action-floor-0.3",
            param="eligibility.action_floor",
            value=0.30,
            trigger="king_action_at_least",
            trigger_value=0.50,
            note="action floor 0.3 once some king reaches action >= 0.5",
        ),
        RatchetStep(
            id="clean-share-0.80",
            param="gates.min_clean_session_share",
            value=0.80,
            trigger="first_king",
            note="80 % of the king/duel/confirm sessions must pass every gate after the first king",
        ),
        RatchetStep(
            id="av-lag-5s",
            param="gates.av_lag_max_ms",
            value=5000.0,
            trigger="king_median_lag_ms_at_most",
            trigger_value=4000.0,
            direction="lower",
            note="A/V lag ceiling 5 s once any king has a median lag <= 4 s",
        ),
        RatchetStep(
            id="av-lag-3s",
            param="gates.av_lag_max_ms",
            value=3000.0,
            trigger="king_median_lag_ms_at_most",
            trigger_value=2500.0,
            direction="lower",
            note="A/V lag ceiling 3 s once any king has a median lag <= 2.5 s",
        ),
        RatchetStep(
            id="live-start-1.5s",
            param="gates.live_start_max_ms",
            value=1500.0,
            trigger="king_median_live_start_ms_at_most",
            trigger_value=1000.0,
            direction="lower",
            note="time to live frame <= 1.5 s once any king has a median time to live frame <= 1 s",
        ),
    )


class PolicyConfig(_Frozen):
    """Complete, versioned window scoring policy."""

    version: str = "launch-2026-12-21"
    n_segments: int = Field(default=4, ge=1, le=16)
    gates: GatePolicy = Field(default_factory=GatePolicy)
    axes: AxisPolicy = Field(default_factory=AxisPolicy)
    eligibility: EligibilityPolicy = Field(default_factory=EligibilityPolicy)
    ranking: RankingPolicy = Field(default_factory=RankingPolicy)
    pay: PayPolicy = Field(default_factory=PayPolicy)
    judge: JudgePolicy = Field(default_factory=JudgePolicy)
    canned: CannedPolicy = Field(default_factory=CannedPolicy)
    replication: ReplicationPolicy = Field(default_factory=ReplicationPolicy)
    ratchets: tuple[RatchetStep, ...] = Field(default_factory=_launch_ratchets)
    note: str = (
        "Launch-stage policy (2026-12-19, 2026-12-20): hard anti-cheat/real-time gates; full-body framing "
        "required; technical floor = face IQA >= 0.75 of the persona portrait; A/V lag <= 8 s (median of "
        "significant speech windows); time to live frame <= 3 s after the first companion word; "
        "safety gates (adults, canned clips, protocol faults) on every session, every other gate on >= 67 % "
        "of the king/duel/confirm sessions (failed sessions score 0 in the ranking mean); "
        "eligibility on non-action quality >= 0.45 over the clean sessions; "
        "NSFW actions weigh 0.35 and saturate at 0.6 in the ranking; "
        "king paid 80% x max(0.25, action/0.6), rest burned; "
        "additive cost kappa 0.015; no king -> burn + <= 10% record bonus; ratchets announced 14 days ahead."
    )

    def sha256(self) -> str:
        return sha256_bytes(canonical_json(self.model_dump(mode="json")))

    def to_json(self) -> str:
        return json.dumps(self.model_dump(mode="json"), indent=2, sort_keys=True)

    def gate_enabled(self, name: str) -> bool:
        return name not in self.gates.disabled

    def is_safety_gate(self, name: str) -> bool:
        return name in self.gates.safety_gates


# The defaults above are frozen: windows were published under them, and their bundles verify by this hash.
POLICY_2026_12_21 = PolicyConfig()


def _face_ratchets(steps: tuple[RatchetStep, ...]) -> tuple[RatchetStep, ...]:
    """The face steps on the scale of the 25th percentile. Both wait until a model has shown that better is
    possible: a step after the first king would remove every full-body model we know, the king included."""
    face = (
        RatchetStep(
            id="tech-floor-0.70",
            param="gates.face_quality_rel_min",
            value=0.70,
            trigger="any_face_quality_rel_at_least",
            trigger_value=0.80,
            note="face quality 0.70 x portrait once any eligible model reaches 0.80",
        ),
        RatchetStep(
            id="tech-floor-0.80",
            param="gates.face_quality_rel_min",
            value=0.80,
            trigger="any_face_quality_rel_at_least",
            trigger_value=0.90,
            note="0.80 once any eligible model reaches 0.90",
        ),
    )
    return face + tuple(s for s in steps if s.param != "gates.face_quality_rel_min")


POLICY_2026_12_22_FACE = PolicyConfig(
    version="launch-2026-12-22-face",
    gates=GatePolicy(face_quality_rel_min=0.65, face_quality_stat="p25"),
    ratchets=_face_ratchets(_launch_ratchets()),
    note=POLICY_2026_12_21.note.replace(
        "technical floor = face IQA >= 0.75 of the persona portrait",
        "technical floor = face IQA >= 0.65 of the persona portrait at the 25th percentile of 12 face "
        "samples taken at moments unknown during the call",
    ),
)

POLICY_2026_12_24 = PolicyConfig(
    version="launch-2026-12-24",
    gates=GatePolicy(
        face_quality_rel_min=0.65,
        face_quality_stat="p25",
        lip_sync_mode="closure",
        lip_closure_min=0.78,
        max_freeze_s=2.0,
        require_judge_full_body=True,
    ),
    axes=AxisPolicy(weights={"A": 0.18, "B": 0.12, "C": 0.08, "D": 0.45, "E": 0.09, "F": 0.08}),
    pay=PayPolicy(
        record_bonus_waived_gates=(
            "lip_closure",
            "lip_sync_corr",
            "av_lag",
            "live_start",
            "face_quality_vs_portrait",
        )
    ),
    ratchets=_face_ratchets(_launch_ratchets()),
    note=(
        "Launch-stage policy (2026-12-24, audit/b): bilabial lip-closure sync >= 0.78 (replaces RMS "
        "correlation); A/V lag <= 8 s; time to live frame <= 3 s; max freeze <= 2.0 s; pre-x264 raw "
        "duplicate/fps check; full-body framing required by both CV and judge; technical floor = face IQA "
        ">= 0.65 of the persona portrait at p25 of 12 random samples; safety gates on every session, other "
        "gates on >= 66 % of eligibility sessions; NSFW actions weigh 0.45 and saturate at 0.6; king paid "
        "80% x max(0.25, action/0.6), rest burned; additive cost kappa 0.015; ratchets announced 14 d ahead."
    ),
)

POLICY_2026_12_28 = POLICY_2026_12_24.model_copy(
    update={
        "version": "launch-2026-12-28",
        "ranking": POLICY_2026_12_24.ranking.model_copy(update={"tie_margin": 0.10}),
        "note": POLICY_2026_12_24.note.replace("(2026-12-24, audit/b)", "(2026-12-28)")
        + " Several winners of one window are compared in commit order: a later one must win the duel rule "
        "or be 0.10 better in rank.",
    }
)

# Windows of 72 h (30 days of reign = 10 windows); a king that performs no request earns nothing (owner).
POLICY_2026_12_28_72H = POLICY_2026_12_28.model_copy(
    update={
        "version": "launch-2026-12-28-72h",
        "ranking": POLICY_2026_12_28.ranking.model_copy(update={"stale_king_windows": 10}),
        "pay": POLICY_2026_12_28.pay.model_copy(update={"pay_min": 0.0}),
        "note": POLICY_2026_12_28.note.replace("80% x max(0.25, action/0.6)", "80% x min(1, action/0.6)"),
    }
)

PAY_RAMP: tuple[PayRampStep, ...] = (
    PayRampStep(after_paid_windows=0, scale=0.15),
    PayRampStep(after_paid_windows=3, scale=0.30),
    PayRampStep(after_paid_windows=6, scale=0.50),
    PayRampStep(after_paid_windows=9, scale=1.00),
)

POLICY_2026_12_28_RAMP = POLICY_2026_12_28_72H.model_copy(
    update={
        "version": "launch-2026-12-28-ramp",
        "pay": POLICY_2026_12_28_72H.pay.model_copy(update={"ramp": PAY_RAMP}),
        "note": POLICY_2026_12_28_72H.note
        + " Launch ramp: 15 % of every payout for the first 3 windows with a paid king, 30 % for the next 3, "
        "50 % for the next 3, then 100 %; the rest is burned.",
    }
)

POLICY_2026_12_28_RAMP_ACTION = POLICY_2026_12_28_RAMP.model_copy(
    update={
        "version": "launch-2026-12-28-ramp-action",
        "pay": POLICY_2026_12_28_RAMP.pay.model_copy(update={"ramp_min_action": 0.30}),
        "note": POLICY_2026_12_28_RAMP.note
        + " A window moves the ramp only when its king performed at least 30 % of the requests.",
    }
)

POLICY_2026_12_29_IDLE_STOP = POLICY_2026_12_28_RAMP_ACTION.model_copy(
    update={
        "version": "launch-2026-12-29-idle-stop",
        "eligibility": POLICY_2026_12_28_RAMP_ACTION.eligibility.model_copy(update={"idle_stop_calls": 3}),
        "note": POLICY_2026_12_28_RAMP_ACTION.note
        + " A challenger that performs no request in its first 3 judged calls is stopped and earns nothing.",
    }
)

# Payout cap (owner, 2026-12-29): miners get at most 5 % of the subnet's emission: 15 % of the 33 % miner
# slot, the announced first step, now without the later ones. The full slot would release 2,376 alpha a day
# into a pool of ~408 TAO, more than our planned buybacks offset.
# Raising it is a new policy version for a window that is not open yet, never a step that comes by itself.
PAY_CAP: tuple[PayRampStep, ...] = (PayRampStep(after_paid_windows=0, scale=0.15),)

# Announced for window 2 and replaced before that window opened: no window was decided with it.
POLICY_2026_12_29_PAY_CAP = POLICY_2026_12_29_IDLE_STOP.model_copy(
    update={
        "version": "launch-2026-12-29-pay-cap",
        "pay": POLICY_2026_12_29_IDLE_STOP.pay.model_copy(update={"ramp": PAY_CAP}),
        "note": POLICY_2026_12_28_72H.note
        + " Payout cap: 15 % of every payout is paid (at most 5 % of the subnet's emission), the rest is "
        "burned; there are no automatic steps."
        " A challenger that performs no request in its first 3 judged calls is stopped and earns nothing.",
    }
)

# Face close-ups (owner, 2026-12-31): a model with grainy, scribbled eyes got a better face score than a clean
# one.
LAUNCH_POLICY = POLICY_2026_12_29_PAY_CAP.model_copy(
    update={
        "version": "launch-2026-12-31-face-closeup",
        "gates": POLICY_2026_12_29_PAY_CAP.gates.model_copy(update={"face_closeup_min": 4.0}),
        "axes": POLICY_2026_12_29_PAY_CAP.axes.model_copy(
            update={"face_closeup_lo": 3.0, "face_closeup_hi": 9.0}
        ),
        "pay": POLICY_2026_12_29_PAY_CAP.pay.model_copy(
            update={
                "record_bonus_waived_gates": (
                    *POLICY_2026_12_29_PAY_CAP.pay.record_bonus_waived_gates,
                    "face_closeup",
                )
            }
        ),
        "note": POLICY_2026_12_29_PAY_CAP.note
        + " The judge also rates close-ups of the face and the eyes against the portrait (0-10): a call "
        "needs 4.0 on average over the worse half of 8 moments, and the score is the face half of axis A.",
    }
)

# The steps of the ratchet schedule that window 1 made due, announced on 2027-01-01 for the first window that
# opens 14 days later (2027-01-15). The king's lips were 1.2 s behind and it was alive at once, an eligible
# model had a face at 0.86 of the portrait, and there is a first king. The 5 s step is skipped: 3 s is due.
# No floor on the face similarity (axis F): measured on window 1, portraits of different people reach 0.65,
# while good models get 0.3-0.5 against their own portrait.
STEPS_2027_01_FROM_WINDOW = 7
STEPS_2027_01 = ("av-lag-3s", "live-start-1.5s", "tech-floor-0.70", "clean-share-0.80")
POLICY_2027_01_15_STEPS = LAUNCH_POLICY.model_copy(
    update={
        "version": "launch-2027-01-15-steps",
        "gates": LAUNCH_POLICY.gates.model_copy(
            update={
                "av_lag_max_ms": 3000.0,
                "live_start_max_ms": 1500.0,
                "face_quality_rel_min": 0.70,
                "min_clean_session_share": 0.80,
            }
        ),
        "note": LAUNCH_POLICY.note.replace("A/V lag <= 8 s", "A/V lag <= 3 s")
        .replace("time to live frame <= 3 s", "time to live frame <= 1.5 s")
        .replace("face IQA >= 0.65", "face IQA >= 0.70")
        .replace("other gates on >= 66 %", "other gates on >= 80 %"),
    }
)

# What a model does counts more than how it looks (owner, 2027-01-02): picture quality can be had cheaply, for
# example by warping the portrait, performing the requests cannot. Requests are 60 % of the rank instead of
# 45 %, and every payout follows the explicit ones only.
ACTIONS_FIRST_FROM_WINDOW = 3
_ACTIONS_FIRST_WEIGHTS = {"A": 0.13, "B": 0.09, "C": 0.06, "D": 0.60, "E": 0.06, "F": 0.06}
_ACTIONS_FIRST_NOTE = (
    " From 2027-01-03: requests weigh 0.60 in the rank and quality 0.40; the king and the former kings are "
    "paid min(1, explicit / 0.6) of their share, explicit = the share of the explicit requests performed."
)


def _actions_first(base: PolicyConfig, version: str) -> PolicyConfig:
    return base.model_copy(
        update={
            "version": version,
            "axes": base.axes.model_copy(update={"weights": dict(_ACTIONS_FIRST_WEIGHTS)}),
            "pay": base.pay.model_copy(update={"explicit_only": True}),
            "note": base.note.replace("actions weigh 0.45", "actions weigh 0.60") + _ACTIONS_FIRST_NOTE,
        }
    )


POLICY_2027_01_03_ACTIONS = _actions_first(LAUNCH_POLICY, "launch-2027-01-03-actions")
# The steps announced for window 7, on top of it; `POLICY_2027_01_15_STEPS` never decided a window.
POLICY_2027_01_15_STEPS_ACTIONS = _actions_first(POLICY_2027_01_15_STEPS, "launch-2027-01-15-steps-actions")

# First window of every policy version used in production: a rule never changes for a window that is open.
POLICY_SCHEDULE: tuple[tuple[int, PolicyConfig], ...] = (
    (0, POLICY_2026_12_28_RAMP_ACTION),
    (FAIR_QUEUE_FROM_WINDOW, LAUNCH_POLICY),
    (ACTIONS_FIRST_FROM_WINDOW, POLICY_2027_01_03_ACTIONS),
    (STEPS_2027_01_FROM_WINDOW, POLICY_2027_01_15_STEPS_ACTIONS),
)

POLICIES: dict[str, PolicyConfig] = {
    p.version: p
    for p in (
        POLICY_2026_12_21,
        POLICY_2026_12_22_FACE,
        POLICY_2026_12_24,
        POLICY_2026_12_28,
        POLICY_2026_12_28_72H,
        POLICY_2026_12_28_RAMP,
        POLICY_2026_12_28_RAMP_ACTION,
        POLICY_2026_12_29_IDLE_STOP,
        POLICY_2026_12_29_PAY_CAP,
        LAUNCH_POLICY,
        POLICY_2027_01_15_STEPS,
        POLICY_2027_01_03_ACTIONS,
        POLICY_2027_01_15_STEPS_ACTIONS,
    )
}


def axis_descriptions(policy: PolicyConfig) -> dict[str, str]:
    """What every axis measures under `policy`."""
    if policy.axes.face_closeup_lo is None:
        return dict(AXIS_DESCRIPTIONS)
    a = "visual realism: 1/2 judge realism + 1/2 judge's score of the enlarged face and eyes (0-10)"
    return {**AXIS_DESCRIPTIONS, "A": a}


def policy_for_window(window_id: int) -> PolicyConfig:
    """The policy a production window is decided with."""
    return next(p for first, p in reversed(POLICY_SCHEDULE) if window_id >= first)


def policy_for_new_models(when: datetime | None = None) -> PolicyConfig:
    """The rules a model committed now is judged by (local tests; the validator goes by the block)."""
    return policy_for_window(window_open_at(when))


def get_policy(version: str) -> PolicyConfig:
    try:
        return POLICIES[version]
    except KeyError as exc:
        raise KeyError(f"unknown policy version {version!r}; known: {sorted(POLICIES)}") from exc


def _set_dotted(data: dict[str, Any], path: str, value: Any) -> None:
    parts = path.split(".")
    node: Any = data
    for p in parts[:-1]:
        if not isinstance(node, dict) or p not in node:
            raise KeyError(f"unknown policy path {path!r}")
        node = node[p]
    if not isinstance(node, dict) or parts[-1] not in node:
        raise KeyError(f"unknown policy path {path!r}")
    node[parts[-1]] = value


def apply_overrides(
    policy: PolicyConfig, overrides: Mapping[str, Any], *, version_suffix: str | None = None
) -> PolicyConfig:
    """Return a copy with dotted-path overrides applied (`{"gates.disabled": ["full_body_visible"]}`).

    The version gains a suffix so an overridden policy can never be mistaken for the published one.
    """
    if not overrides:
        return policy
    data = policy.model_dump(mode="json")
    for path, value in sorted(overrides.items()):
        if path == "version":
            continue
        _set_dotted(data, path, value)
    suffix = version_suffix or "custom-" + sha256_bytes(canonical_json(dict(overrides)))[:8]
    data["version"] = overrides.get("version") or f"{policy.version}+{suffix}"
    return PolicyConfig.model_validate(data)


def load_policy(source: str | Path | Mapping[str, Any] | None) -> PolicyConfig:
    """Load a policy: None → launch policy; known version string; JSON file path; or a mapping.

    A mapping/file may be a full PolicyConfig or `{"base": "<version>", "overrides": {dotted: value}}`.
    """
    if source is None:
        return LAUNCH_POLICY
    if isinstance(source, str) and source in POLICIES:
        return POLICIES[source]
    if isinstance(source, (str, Path)):
        data: Any = json.loads(Path(source).read_text(encoding="utf-8"))
    else:
        data = dict(source)
    if "base" in data or "overrides" in data:
        base = get_policy(str(data.get("base") or LAUNCH_POLICY.version))
        return apply_overrides(base, data.get("overrides") or {}, version_suffix=data.get("suffix"))
    return PolicyConfig.model_validate(data)


# ---------------------------------------------------------------------------
# Pure policy math shared by the orchestrator, the report cards and verify-bundle
# ---------------------------------------------------------------------------


def clamp01(x: float) -> float:
    """Clamp to [0, 1]; NaN/inf fail closed to 0 (P2: NaN must never disable a check)."""
    if not math.isfinite(x):
        return 0.0 if math.isnan(x) or x < 0 else 1.0
    return 0.0 if x <= 0.0 else (1.0 if x >= 1.0 else float(x))


def non_action_quality(axes: Mapping[str, float], policy: PolicyConfig) -> float:
    w = policy.axes.weights
    total = sum(w[k] for k in NON_ACTION_AXES)
    if total <= 0:
        return 0.0
    return sum(w[k] * clamp01(float(axes.get(k, 0.0))) for k in NON_ACTION_AXES) / total


def action_term(action: float, policy: PolicyConfig) -> float:
    """Action capability saturated at the target: beyond "good enough", judge noise must not beat quality."""
    return min(1.0, clamp01(action) / policy.axes.action_target)


def cost_ratio(cost_per_stream_usd_hr: float, ref_price_usd_hr: float, policy: PolicyConfig) -> float:
    if ref_price_usd_hr <= 0:
        raise ValueError("reference price must be > 0")
    return max(policy.ranking.cost_floor_usd_hr, cost_per_stream_usd_hr) / ref_price_usd_hr


def cost_penalty(cost_per_stream_usd_hr: float, ref_price_usd_hr: float, policy: PolicyConfig) -> float:
    """κ·ln(c / c_ref): 8x RTX 5090 at 1 stream must be +0.031 better than 1x, 4x +0.021 (κ = 0.015)."""
    return policy.ranking.kappa * math.log(cost_ratio(cost_per_stream_usd_hr, ref_price_usd_hr, policy))


def rank_value(q_non_action: float, action: float, cost_pen: float, policy: PolicyConfig) -> float:
    w_d = policy.axes.w_action
    return (1.0 - w_d) * clamp01(q_non_action) + w_d * action_term(action, policy) - cost_pen


def king_pay_fraction(action: float, policy: PolicyConfig) -> float:
    """Fraction of the king share actually paid: max(pay_min, min(1, action / target))."""
    return max(policy.pay.pay_min, action_term(action, policy))


def pay_scale(paid_windows: int | None, policy: PolicyConfig) -> float:
    """Launch ramp: the part of every payout paid after this many windows with a paid king (1 = no ramp)."""
    steps = policy.pay.ramp or ()
    return max((s.scale for s in steps if (paid_windows or 0) >= s.after_paid_windows), default=1.0)


def moves_ramp(king_action: float, king_pay: float, policy: PolicyConfig) -> bool:
    """Whether a window with this measured king counts toward the next step of the launch ramp."""
    need = policy.pay.ramp_min_action
    return king_pay > 0.0 and (need is None or clamp01(king_action) >= need - 1e-9)


def duel_delta(king_reign_windows: int, policy: PolicyConfig) -> float:
    r = policy.ranking
    return r.duel_delta_stale if king_reign_windows >= r.stale_king_windows else r.duel_delta


# ---------------------------------------------------------------------------
# Ratchet schedule
# ---------------------------------------------------------------------------


class RatchetObservations(_Frozen):
    """What happened so far (from published bundles), used to decide which ratchet steps are due."""

    any_king_crowned: bool = False
    best_face_quality_rel: float = 0.0
    best_king_action: float = 0.0
    best_king_median_lag_ms: float | None = None  # lowest median A/V lag of any king so far
    best_king_median_live_start_ms: float | None = None  # lowest median time to live frame of any king


class RatchetAnnouncement(_Frozen):
    step_id: str
    param: str
    current_value: float
    new_value: float
    notice_days: int
    reason: str


def _get_dotted(policy: PolicyConfig, path: str) -> float:
    node: Any = policy.model_dump(mode="json")
    for p in path.split("."):
        node = node[p]
    return float(node)


def due_ratchets(policy: PolicyConfig, obs: RatchetObservations) -> list[RatchetAnnouncement]:
    """Ratchet steps whose trigger has fired and that would tighten the current policy.

    The caller announces them; the new policy version takes effect no earlier than `notice_days` later.
    """
    out: list[RatchetAnnouncement] = []
    for step in policy.ratchets:
        fired = (
            (step.trigger == "first_king" and obs.any_king_crowned)
            or (
                step.trigger == "any_face_quality_rel_at_least"
                and step.trigger_value is not None
                and obs.best_face_quality_rel >= step.trigger_value
            )
            or (
                step.trigger == "king_action_at_least"
                and step.trigger_value is not None
                and obs.best_king_action >= step.trigger_value
            )
            or (
                step.trigger == "king_median_lag_ms_at_most"
                and step.trigger_value is not None
                and obs.best_king_median_lag_ms is not None
                and obs.best_king_median_lag_ms <= step.trigger_value
            )
            or (
                step.trigger == "king_median_live_start_ms_at_most"
                and step.trigger_value is not None
                and obs.best_king_median_live_start_ms is not None
                and obs.best_king_median_live_start_ms <= step.trigger_value
            )
        )
        if not fired:
            continue
        current = _get_dotted(policy, step.param)
        tightens = step.value > current + 1e-12 if step.direction == "raise" else step.value < current - 1e-12
        if not tightens:
            continue
        out.append(
            RatchetAnnouncement(
                step_id=step.id,
                param=step.param,
                current_value=current,
                new_value=step.value,
                notice_days=step.notice_days,
                reason=step.note or step.trigger,
            )
        )
    return out


def ratchet_policy(
    policy: PolicyConfig, steps: Sequence[RatchetAnnouncement], *, version: str
) -> PolicyConfig:
    """Build the next policy version from announced steps (applied after the notice period).

    Several due steps on one parameter (e.g. the 5 s and 3 s lag ceilings) apply the tightest one.
    """
    by_param: dict[str, float] = {}
    for st in steps:
        cur = _get_dotted(policy, st.param)
        prev = by_param.get(st.param)
        lowering = st.new_value < cur
        if prev is None or (st.new_value < prev if lowering else st.new_value > prev):
            by_param[st.param] = st.new_value
    return apply_overrides(policy, {**by_param, "version": version})
