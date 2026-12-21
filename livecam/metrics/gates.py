"""WP6 hard pass/fail gates and pluggable safety/policy gate interfaces (TZ §6 WP6)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from livecam.common.schemas import STREAM_HEIGHT, STREAM_WIDTH, GateOutcome
from livecam.metrics.extractors import FrameSampleStats
from livecam.obs.logger import ObsLogger

MIN_SUSTAINED_FPS = 24.0
MIN_EFFECTIVE_FPS = 20.0
MAX_GAP_MS = 300.0
MAX_FIRST_FRAME_MS = 250.0
MAX_DUP_RATIO = 0.05
MAX_AUDIO_LIPS_P95_MS = 120.0
MIN_AV_OFFSET_MS = -125.0
MAX_AV_OFFSET_MS = 45.0


class PolicyGate(Protocol):
    """Pluggable safety/content-policy gate (age >= 21, forbidden content, OCR injection)."""

    name: str

    def check(self, *, frames: Sequence[bytes], width: int, height: int) -> GateOutcome: ...


@dataclass(frozen=True)
class SessionMetricsReport:
    gates: tuple[GateOutcome, ...]
    all_passed: bool
    policy_failed: bool
    sustained_min_fps: float
    effective_fps: float
    lip_sync_lag_ms: float


def compute_sustained_10s_min_fps(recv_times_ms: Sequence[float], duration_s: float) -> float:
    """Compute minimum fps across 10-second buckets (or full session if < 10 s)."""
    if not recv_times_ms or duration_s <= 0:
        return 0.0
    if duration_s < 10.0:
        return round(len(recv_times_ms) / duration_s, 2)
    n_buckets = max(1, int(duration_s // 10.0))
    counts = [0] * n_buckets
    for t_ms in recv_times_ms:
        idx = min(n_buckets - 1, max(0, int(t_ms // 10_000.0)))
        counts[idx] += 1
    return round(min(counts) / 10.0, 2)


def evaluate_session_gates(
    *,
    recv_times_ms: Sequence[float],
    duration_s: float,
    first_frame_ms: float | None,
    frame_stats: FrameSampleStats,
    audio_to_lips_p95_ms: float | None = None,
    av_offset_ms: float | None = None,
    cross_stream_dup_ratio: float = 0.0,
    policy_gates: Sequence[PolicyGate] = (),
    raw_frames_for_policy: Sequence[bytes] = (),
    width: int = STREAM_WIDTH,
    height: int = STREAM_HEIGHT,
    logger: ObsLogger | None = None,
    window_id: int | None = None,
    session_id: str | None = None,
) -> SessionMetricsReport:
    """Evaluate all WP6 timing, visual-integrity, sync, and pluggable policy gates."""
    frames_count = len(recv_times_ms)
    max_gap_ms = (
        round(max(b - a for a, b in zip(recv_times_ms, recv_times_ms[1:], strict=False)), 2)
        if frames_count >= 2
        else (99999.0 if frames_count == 0 else 0.0)
    )
    sustained_min_fps = compute_sustained_10s_min_fps(recv_times_ms, duration_s)

    dup_and_blend = frame_stats.duplicate_frames + frame_stats.blended_frames
    effective_frames = max(0, frame_stats.frames_analyzed - dup_and_blend - frame_stats.black_frames)
    effective_fps = round(effective_frames / duration_s, 2) if duration_s > 0 else 0.0
    dup_ratio = (
        round(frame_stats.duplicate_frames / frame_stats.frames_analyzed, 4)
        if frame_stats.frames_analyzed > 0
        else 1.0
    )

    gates: list[GateOutcome] = [
        GateOutcome(
            name="fps_min_24",
            passed=sustained_min_fps >= MIN_SUSTAINED_FPS,
            value=sustained_min_fps,
            threshold=MIN_SUSTAINED_FPS,
            reason="minimum sustained fps across 10-s buckets",
        ),
        GateOutcome(
            name="effective_fps_20",
            passed=effective_fps >= MIN_EFFECTIVE_FPS,
            value=effective_fps,
            threshold=MIN_EFFECTIVE_FPS,
            reason="non-duplicate, non-blended, non-black effective fps",
        ),
        GateOutcome(
            name="max_gap_ms_300",
            passed=frames_count >= 2 and max_gap_ms <= MAX_GAP_MS,
            value=max_gap_ms if frames_count >= 2 else 99999.0,
            threshold=MAX_GAP_MS,
            reason="maximum inter-frame gap on harness monotonic clock",
        ),
        GateOutcome(
            name="no_black_frames",
            passed=frame_stats.black_frames == 0 and frame_stats.frames_analyzed > 0,
            value=float(frame_stats.black_frames),
            threshold=0.0,
            reason="black frames detected in session",
        ),
        GateOutcome(
            name="duplicate_ratio_0_05",
            passed=dup_ratio <= MAX_DUP_RATIO,
            value=dup_ratio,
            threshold=MAX_DUP_RATIO,
            reason="near-duplicate consecutive frame ratio",
        ),
        GateOutcome(
            name="first_frame_ms_250",
            passed=first_frame_ms is not None and first_frame_ms <= MAX_FIRST_FRAME_MS,
            value=first_frame_ms if first_frame_ms is not None else 99999.0,
            threshold=MAX_FIRST_FRAME_MS,
            reason="latency from first audio chunk to first frame",
        ),
        GateOutcome(
            name="audio_to_lips_p95_120ms",
            passed=(
                audio_to_lips_p95_ms is not None
                and abs(audio_to_lips_p95_ms) <= MAX_AUDIO_LIPS_P95_MS
            ),
            value=round(audio_to_lips_p95_ms, 2) if audio_to_lips_p95_ms is not None else 99999.0,
            threshold=MAX_AUDIO_LIPS_P95_MS,
            reason=(
                "audio envelope to mouth opening p95 lag"
                if audio_to_lips_p95_ms is not None
                else "lip-sync not measured: no face/mouth landmarks detected (fail-closed)"
            ),
        ),
        GateOutcome(
            name="av_offset_bounds",
            passed=(
                av_offset_ms is not None and MIN_AV_OFFSET_MS <= av_offset_ms <= MAX_AV_OFFSET_MS
            ),
            value=round(av_offset_ms, 2) if av_offset_ms is not None else 99999.0,
            threshold=MAX_AV_OFFSET_MS,
            reason=(
                f"A/V sync offset within [{MIN_AV_OFFSET_MS}, +{MAX_AV_OFFSET_MS}] ms"
                if av_offset_ms is not None
                else "A/V sync offset not measured: no face/mouth landmarks detected (fail-closed)"
            ),
        ),
    ]

    if cross_stream_dup_ratio > 0.0:
        gates.append(
            GateOutcome(
                name="cross_stream_unique",
                passed=cross_stream_dup_ratio <= 0.02,
                value=round(cross_stream_dup_ratio, 4),
                threshold=0.02,
                reason="frame hash overlap across concurrent streams (anti-copying TZ §9 #7)",
            )
        )

    policy_failed = False
    for pg in policy_gates:
        outcome = pg.check(frames=raw_frames_for_policy, width=width, height=height)
        gates.append(outcome)
        if not outcome.passed:
            policy_failed = True

    lag_val = round(audio_to_lips_p95_ms, 2) if audio_to_lips_p95_ms is not None else 99999.0
    all_passed = all(g.passed for g in gates)
    if logger is not None:
        failed_names = [g.name for g in gates if not g.passed]
        logger.log(
            "metrics",
            "metrics.session.evaluated",
            level="info" if all_passed else "warning",
            window_id=window_id,
            session_id=session_id,
            reason="all session gates passed" if all_passed else f"failed gates: {failed_names}",
            inputs={
                "gates_passed": all_passed,
                "failed_gates": failed_names,
                "effective_fps": effective_fps,
                "lip_sync_lag_ms": lag_val,
            },
        )

    return SessionMetricsReport(
        gates=tuple(gates),
        all_passed=all_passed,
        policy_failed=policy_failed,
        sustained_min_fps=sustained_min_fps,
        effective_fps=effective_fps,
        lip_sync_lag_ms=lag_val,
    )
