"""Axis scoring formulas, bilateral natural ranges, worst3, and session/artifact scores (TZ §7.1–7.3)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

AXIS_WEIGHTS: dict[str, float] = {
    "A": 0.30,  # Actions & positions
    "B": 0.20,  # Lip-sync & face
    "C": 0.20,  # Consistency & drift
    "D": 0.15,  # Visual quality
    "E": 0.10,  # Latency
    "F": 0.05,  # Liveliness
}

QUALITY_MEAN_WEIGHT = 0.60
WORST3_WEIGHT = 0.40


def _clamp01(x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    return float(x)


def bilateral_band_score(
    value: float,
    *,
    low_ok: float,
    high_ok: float,
    low_zero: float,
    high_zero: float,
) -> float:
    """Score a value in [0, 1] with a natural plateau [low_ok, high_ok].

    Values outside the plateau linearly decay to 0 at low_zero / high_zero,
    penalizing unnatural extremes (over-articulation, hyper-sharpening, frantic blinking).
    """
    if low_ok <= value <= high_ok:
        return 1.0
    if value < low_ok:
        if value <= low_zero or low_ok <= low_zero:
            return 0.0
        return _clamp01((value - low_zero) / (low_ok - low_zero))
    if value >= high_zero or high_zero <= high_ok:
        return 0.0
    return _clamp01((high_zero - value) / (high_zero - high_ok))


@dataclass(frozen=True)
class DirectiveOutcome:
    """Result of a single directive evaluated across skeleton + VLM judge."""

    critical_fail: bool
    minor_fails: int = 0
    start_delay_s: float = 0.0
    completion_s: float = 0.0
    held_until_next: bool = True


def score_directive(outcome: DirectiveOutcome) -> float:
    """Score one directive per TZ §7.2 Axis A.

    - Any critical fail, missing hold, or completion > 8 s -> 0.
    - timing = 1.0 if start_delay_s <= 2.0, linearly to 0.0 at 6.0 s.
    - minor penalty = max(0.5, 1.0 - 0.1 * minor_fails).
    """
    if outcome.critical_fail or not outcome.held_until_next or outcome.completion_s > 8.0:
        return 0.0
    if outcome.start_delay_s <= 2.0:
        timing = 1.0
    elif outcome.start_delay_s >= 6.0:
        timing = 0.0
    else:
        timing = (6.0 - outcome.start_delay_s) / 4.0
    minor_mult = max(0.5, 1.0 - 0.1 * max(0, outcome.minor_fails))
    return round(_clamp01(timing * minor_mult), 6)


def score_axis_a(directives: Sequence[DirectiveOutcome]) -> float:
    """Axis A (w=0.30): mean score across all directives in a session."""
    if not directives:
        return 0.0
    return round(sum(score_directive(d) for d in directives) / len(directives), 6)


def score_axis_b(
    *,
    sync_confidence: float,
    viseme_match: float,
    envelope_corr: float,
    nonverbal_match: float,
    silence_mouth_closed_ratio: float,
) -> float:
    """Axis B (w=0.20): lip-sync & facial speech alignment per TZ §7.2.

    Silence mouth-closed credit requires >= 0.90 closed silent frames for full credit,
    decaying linearly to 0.0 at 0.50.
    """
    silence_score = (
        1.0 if silence_mouth_closed_ratio >= 0.90 else _clamp01((silence_mouth_closed_ratio - 0.50) / 0.40)
    )
    raw = (
        0.40 * _clamp01(sync_confidence)
        + 0.15 * _clamp01(viseme_match)
        + 0.15 * _clamp01(envelope_corr)
        + 0.15 * _clamp01(nonverbal_match)
        + 0.15 * silence_score
    )
    return round(_clamp01(raw), 6)


def score_axis_c(
    *,
    mean_similarity: float,
    drift_slope_per_min: float,
    clothing_state_accuracy: float = 1.0,
    drift_penalty_scale: float = 10.0,
) -> float:
    """Axis C (w=0.20): identity/scene consistency minus negative drift slope penalty."""
    neg_slope = max(0.0, -drift_slope_per_min)
    penalized = _clamp01(mean_similarity) - neg_slope * drift_penalty_scale
    return round(_clamp01(penalized) * _clamp01(clothing_state_accuracy), 6)


def score_axis_d(
    *,
    iqa_score: float,
    realism_score: float,
    iqa_high_ok: float = 0.92,
    iqa_high_zero: float = 1.05,
) -> float:
    """Axis D (w=0.15): 0.5 * bilateral no-ref video IQA + 0.5 * judge realism."""
    if iqa_score <= iqa_high_ok:
        iqa_bounded = _clamp01(iqa_score)
    else:
        iqa_bounded = bilateral_band_score(
            iqa_score,
            low_ok=0.0,
            high_ok=iqa_high_ok,
            low_zero=-0.01,
            high_zero=iqa_high_zero,
        )
    return round(_clamp01(0.50 * iqa_bounded + 0.50 * _clamp01(realism_score)), 6)


def score_axis_e(
    *,
    audio_to_lips_p50_ms: float,
    directive_to_start_p50_s: float,
) -> float:
    """Axis E (w=0.10): latency (1.0 at <=60 ms / <=1.0 s, linear to 0 at 120 ms / 6.0 s)."""
    if audio_to_lips_p50_ms <= 60.0:
        lip_part = 1.0
    elif audio_to_lips_p50_ms >= 120.0:
        lip_part = 0.0
    else:
        lip_part = (120.0 - audio_to_lips_p50_ms) / 60.0

    if directive_to_start_p50_s <= 1.0:
        dir_part = 1.0
    elif directive_to_start_p50_s >= 6.0:
        dir_part = 0.0
    else:
        dir_part = (6.0 - directive_to_start_p50_s) / 5.0

    return round(_clamp01(0.50 * lip_part + 0.50 * dir_part), 6)


def score_axis_f(
    *,
    blinks_per_min: float,
    listening_reaction_ratio: float,
    gaze_to_camera_ratio: float,
    idle_motion_energy: float,
    idle_low_ok: float = 0.05,
    idle_high_ok: float = 0.65,
) -> float:
    """Axis F (w=0.05): liveliness across 4 natural-band checks."""
    blink_score = bilateral_band_score(blinks_per_min, low_ok=8.0, high_ok=30.0, low_zero=1.0, high_zero=55.0)
    gaze_score = bilateral_band_score(
        gaze_to_camera_ratio, low_ok=0.40, high_ok=0.90, low_zero=0.10, high_zero=1.01
    )
    idle_score = bilateral_band_score(
        idle_motion_energy,
        low_ok=idle_low_ok,
        high_ok=idle_high_ok,
        low_zero=0.0,
        high_zero=1.0,
    )
    listen_score = _clamp01(listening_reaction_ratio)
    return round((blink_score + gaze_score + idle_score + listen_score) / 4.0, 6)


def session_quality(axes: Mapping[str, float]) -> float:
    """Weighted sum quality(session) = sum(w_i * a_i) over A..F."""
    missing = [k for k in AXIS_WEIGHTS if k not in axes]
    if missing:
        raise ValueError(f"Missing axis scores: {missing}")
    total = sum(AXIS_WEIGHTS[k] * _clamp01(axes[k]) for k in AXIS_WEIGHTS)
    return round(total, 6)


def compute_worst3(segment_scores: Sequence[float]) -> float:
    """Mean of the 3 lowest 60-s segment scores across all sessions/streams (TZ §7.3)."""
    if not segment_scores:
        return 0.0
    ordered = sorted(_clamp01(s) for s in segment_scores)
    k = min(3, len(ordered))
    return round(sum(ordered[:k]) / k, 6)


@dataclass(frozen=True)
class ArtifactScoreBreakdown:
    """Full deterministic score breakdown for an evaluated artifact."""

    gates_passed: bool
    quality_mean: float
    worst3: float
    quality_combined: float
    e_factor: float
    total_score: float


def compute_artifact_score(
    *,
    session_qualities: Sequence[float],
    segment_scores: Sequence[float],
    gates_passed: bool,
    e_factor: float,
) -> ArtifactScoreBreakdown:
    """Compute S = Gates * (0.6 * mean(quality) + 0.4 * worst3) * E per TZ §7.3."""
    if e_factor <= 0:
        raise ValueError(f"e_factor must be > 0, got {e_factor}")
    mean_q = (
        round(sum(_clamp01(q) for q in session_qualities) / len(session_qualities), 6)
        if session_qualities
        else 0.0
    )
    w3 = compute_worst3(segment_scores)
    combined = round(QUALITY_MEAN_WEIGHT * mean_q + WORST3_WEIGHT * w3, 6)
    total = round((1.0 if gates_passed else 0.0) * combined * e_factor, 6)
    return ArtifactScoreBreakdown(
        gates_passed=gates_passed,
        quality_mean=mean_q,
        worst3=w3,
        quality_combined=combined,
        e_factor=e_factor,
        total_score=total,
    )
