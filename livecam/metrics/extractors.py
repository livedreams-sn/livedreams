"""WP6 pure-Python frame & audio metric extractors (+ optional MediaPipe backend)."""

from __future__ import annotations

import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass

from livecam.common.schemas import PixelFormat

BLACK_LUMA_THRESHOLD = 4.0  # mean luma <= 4/255 -> black frame
DUP_MAE_THRESHOLD = 0.5  # mean abs pixel diff <= 0.5/255: a repeat, unless something in the picture moved
# A calm full-body call changes little on average (still room, small movements), and the less the higher the
# frame rate, so the mean alone called up to 78 % of new frames repeats (window 1: two models failed for it).
# A held frame changes nowhere: fewer than 0.02 % of the sampled points (3 of 14,400 at 720x1280) by 4 levels.
# Live frames of the same calls change 100 points and more.
MOVED_LEVEL = 4
MOVED_SHARE = 0.0002
BLEND_RESIDUAL_THRESHOLD = 0.75  # residual to linear midpoint of neighbors <= 0.75 -> interpolated


@dataclass(frozen=True)
class FrameSampleStats:
    """Lightweight frame quality/motion metrics extracted from sampled frame bytes."""

    frames_analyzed: int
    black_frames: int
    duplicate_frames: int
    blended_frames: int
    mean_motion_mae: float
    non_rigid_motion_ratio: float
    longest_dup_run: int = 0


def _sample_luma(frame: bytes, width: int, height: int, pixfmt: PixelFormat, stride: int = 32) -> list[int]:
    """Subsample luma bytes deterministically for fast pure-Python analysis."""
    if not frame:
        return []
    if pixfmt == "NV12":
        y_len = min(len(frame), width * height)
        return [frame[i] for i in range(0, y_len, stride)]
    # RGB24: Rec.601 luma so pure red/blue frames are not misclassified as black
    limit = min(len(frame), width * height * 3)
    return [
        (frame[i] * 77 + frame[i + 1] * 150 + frame[i + 2] * 29) >> 8
        for i in range(0, limit - 2, stride * 3)
    ]


def _is_repeat(cur: Sequence[int], prev: Sequence[int], mean_diff: float) -> bool:
    """Is `cur` the frame `prev` again (bit-identical or with invisible noise), not a small movement?"""
    if mean_diff > DUP_MAE_THRESHOLD:
        return False
    moved = sum(1 for a, b in zip(cur, prev, strict=True) if abs(a - b) >= MOVED_LEVEL)
    return moved < max(1, round(MOVED_SHARE * len(cur)))


class FrameStatsAccumulator:
    """Streaming form of `analyze_frame_sequence`: identical results, O(1) memory.

    The harness feeds every received frame as it arrives instead of keeping all raw frames (a 60 fps flood
    grew the harness by ~1.2 GB in 40 s); only the luma samples of the last two frames are kept.
    """

    def __init__(self, *, width: int, height: int, pixfmt: PixelFormat, sample_stride: int = 64) -> None:
        self._w, self._h, self._pixfmt, self._stride = width, height, pixfmt, sample_stride
        self._prev2: list[int] | None = None
        self._prev: list[int] | None = None
        self.frames = 0
        self._black = 0
        self._dup = 0
        self._cur_dup_run = 0
        self._max_dup_run = 0
        self.last_was_dup = False
        self._blended = 0
        self._mae_sum = 0.0
        self._mae_n = 0
        self._non_rigid = 0

    def add(self, frame: bytes) -> None:
        cur = _sample_luma(frame, self._w, self._h, self._pixfmt, stride=self._stride)
        prev, prev2 = self._prev, self._prev2
        self.last_was_dup = False
        if not cur:
            self._black += 1
            self._cur_dup_run = 0
        else:
            if sum(cur) / len(cur) <= BLACK_LUMA_THRESHOLD:
                self._black += 1
            if prev is not None and len(cur) == len(prev):
                diff = sum(abs(a - b) for a, b in zip(cur, prev, strict=True)) / len(cur)
                self._mae_sum += diff
                self._mae_n += 1
                if _is_repeat(cur, prev, diff):
                    self._dup += 1
                    self._cur_dup_run += 1
                    self._max_dup_run = max(self._max_dup_run, self._cur_dup_run)
                    self.last_was_dup = True
                else:
                    self._cur_dup_run = 0
                    if diff > 1.5:
                        self._non_rigid += 1
        # linear frame blending of the middle frame: f[i] ≈ 0.5 * (f[i-1] + f[i+1]) while f[i-1] != f[i+1]
        if prev2 is not None and prev is not None and prev and len(prev2) == len(prev) == len(cur):
            endpoint_diff = sum(abs(a - b) for a, b in zip(prev2, cur, strict=True)) / len(prev)
            if endpoint_diff > DUP_MAE_THRESHOLD * 4:
                blend_err = sum(
                    abs(c - 0.5 * (p + n)) for p, c, n in zip(prev2, prev, cur, strict=True)
                ) / len(prev)
                if blend_err <= BLEND_RESIDUAL_THRESHOLD:
                    self._blended += 1
        self._prev2, self._prev = prev, cur
        self.frames += 1

    def result(self) -> FrameSampleStats:
        if self.frames == 0:
            return FrameSampleStats(0, 0, 0, 0, 0.0, 0.0)
        mean_mae = round(self._mae_sum / self._mae_n, 4) if self._mae_n else 0.0
        non_rigid_ratio = round(self._non_rigid / max(1, self._mae_n), 4) if self._mae_n else 0.0
        return FrameSampleStats(
            frames_analyzed=self.frames,
            black_frames=self._black,
            duplicate_frames=self._dup,
            blended_frames=self._blended,
            mean_motion_mae=mean_mae,
            non_rigid_motion_ratio=non_rigid_ratio,
            longest_dup_run=self._max_dup_run,
        )


def analyze_frame_sequence(
    frames: Sequence[bytes],
    *,
    width: int,
    height: int,
    pixfmt: PixelFormat,
    sample_stride: int = 64,
) -> FrameSampleStats:
    """Analyze frames for black frames, near-duplicates, linear blends, and non-rigid motion."""
    acc = FrameStatsAccumulator(width=width, height=height, pixfmt=pixfmt, sample_stride=sample_stride)
    for f in frames:
        acc.add(f)
    return acc.result()


def extract_audio_envelope(
    pcm_s16le: bytes, *, sample_rate: int = 24_000, frame_hz: float = 25.0
) -> list[float]:
    """Compute normalized RMS amplitude envelope at `frame_hz` (default 25 Hz = 40 ms windows)."""
    if not pcm_s16le:
        return []
    n_samples = len(pcm_s16le) // 2
    samples = struct.unpack(f"<{n_samples}h", pcm_s16le[: n_samples * 2])
    win = max(1, int(round(sample_rate / frame_hz)))
    env: list[float] = []
    for off in range(0, len(samples), win):
        chunk = samples[off : off + win]
        if not chunk:
            continue
        rms = math.sqrt(sum(s * s for s in chunk) / len(chunk)) / 32768.0
        env.append(round(rms, 6))
    return env


def cross_correlation_lag_ms(
    audio_env: Sequence[float],
    mouth_open: Sequence[float],
    *,
    frame_hz: float = 25.0,
    max_lag_frames: int = 10,
) -> tuple[float, float]:
    """Compute (lag_ms, max_corr) where positive lag_ms means mouth lags behind audio."""
    n = min(len(audio_env), len(mouth_open))
    if n < 5:
        return 0.0, 0.0
    a = list(audio_env[:n])
    m = list(mouth_open[:n])
    best_corr = -2.0
    best_lag = 0

    for lag in range(-max_lag_frames, max_lag_frames + 1):
        if lag >= 0:
            a_slice = a[: n - lag]
            m_slice = m[lag:]
        else:
            a_slice = a[-lag:]
            m_slice = m[: n + lag]
        if len(a_slice) < 3:
            continue
        mean_a = sum(a_slice) / len(a_slice)
        mean_m = sum(m_slice) / len(m_slice)
        num = sum((x - mean_a) * (y - mean_m) for x, y in zip(a_slice, m_slice, strict=True))
        den_a = math.sqrt(sum((x - mean_a) ** 2 for x in a_slice))
        den_m = math.sqrt(sum((y - mean_m) ** 2 for y in m_slice))
        corr = num / (den_a * den_m) if den_a > 1e-9 and den_m > 1e-9 else 0.0
        if corr > best_corr:
            best_corr = corr
            best_lag = lag

    lag_ms = round((best_lag / frame_hz) * 1000.0, 2)
    return lag_ms, round(max(-1.0, min(1.0, best_corr)), 4)
