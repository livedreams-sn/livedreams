"""Time to live frame: when the recording starts to move, relative to the companion's first word.

A real-time engine may stream a frozen "hold" frame (or black / static frames) while it warms up; the harness
then sees a first frame within milliseconds (`first_frame_ms_250` passes) although the avatar only comes alive
seconds later — the user hears the voice before anything moves (owner, w9301: realita-fp8 streams a hold frame
at once and starts moving at 3.3-4.4 s while the companion speaks from 0.1 / 1.8 s).

`live_onset_s` finds the first frame after which the picture genuinely moves. Per frame, the mean absolute
luma difference to the previous frame is taken on a 160×90 thumbnail, inside the person region when one was
detected. The stream is live from the first frame whose difference exceeds `LIVE_DIFF_MIN` and keeps
exceeding it on ≥ `LIVE_MOVING_SHARE` of the frames of the following `LIVE_SUSTAIN_S`; the onset is then moved
back to the end of the last held stretch before it (≥ `STATIC_RUN_S` of frames at or below
`STATIC_DIFF_MAX`), so a calm first second of a live stream does not delay it. Hold frames, encoded
duplicates, black frames and a still picture with codec noise are static; an encoder warm-up blip or a single
scene cut is not sustained. `live_start_ms` = onset − start of the companion's first word (≥ 0); a recording
that never comes alive scores the whole call.

Calibration (w9301, 84 recordings, 7 candidates; sim w9102 oracle): static / held frames ≤ 0.011 grey levels
in the person region (exact duplicates 0.000); live frames p10 0.05-0.32, median 0.20-0.75. First live frame:
realita-fp8 3.76-4.88 s (hold frame, then a cut), realita-nvfp4 3.89-4.47 s, flashhead 1.24 s, vidu
1.19-1.25 s (static picture before), oracle / photo-sway / colour bars 0.04-0.05 s."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

LIVE_BLOCK = 10  # px of the 160×90 thumbnail per block → a 16×9 grid of block differences per frame
LIVE_DIFF_MIN = 0.03  # grey levels (0-255): mean |Δluma| in the person region above this = a moving frame
LIVE_SUSTAIN_S = 1.0  # the motion must last this long ...
LIVE_MOVING_SHARE = 0.7  # ... on at least this share of its frames ...
LIVE_MIN_FRAMES = 10  # ... with at least this many frames in the window (a slideshow is not live)
STATIC_DIFF_MAX = 0.015  # grey levels: a held / duplicated / still frame (codec noise ≤ 0.011 measured)
STATIC_RUN_S = 0.3  # this long a stretch of static frames = the picture is held
PERSON_MARGIN = 0.05  # person box margin (share of the frame) on every side
PERSON_HEAD_MARGIN = 0.08  # extra margin above the highest pose landmark (top of the head)
POSE_MIN_VISIBILITY = 0.5


class MotionMeter:
    """Per-frame block differences of consecutive luma thumbnails, with the frame times.

    Feed it the thumbnail `DuplicateMeter.update` returns (no second resize); `diffs(box)` gives the mean
    absolute difference inside a normalised box (x0, y0, x1, y1), or over the whole frame for None."""

    def __init__(self, block: int = LIVE_BLOCK) -> None:
        self.block = block
        self._prev: np.ndarray | None = None
        self._times: list[float] = []
        self._blocks: list[np.ndarray] = []

    def update(self, thumb: np.ndarray, t_s: float) -> None:
        cur = np.asarray(thumb, dtype=np.int16)
        if self._prev is not None and self._prev.shape == cur.shape:
            d = np.abs(cur - self._prev).astype(np.float32)
            h, w = d.shape
            b = self.block
            gh, gw = h // b, w // b
            self._blocks.append(d[: gh * b, : gw * b].reshape(gh, b, gw, b).mean(axis=(1, 3)))
            self._times.append(float(t_s))
        self._prev = cur

    @property
    def times(self) -> np.ndarray:
        return np.asarray(self._times, dtype=np.float64)

    def diffs(self, box: tuple[float, float, float, float] | None = None) -> np.ndarray:
        if not self._blocks:
            return np.zeros(0)
        grid = np.stack(self._blocks)  # (n, gh, gw)
        if box is None:
            return np.asarray(grid.mean(axis=(1, 2)), dtype=np.float64)
        _, gh, gw = grid.shape
        x0, y0, x1, y1 = box
        c0, c1 = int(np.floor(max(0.0, x0) * gw)), int(np.ceil(min(1.0, x1) * gw))
        r0, r1 = int(np.floor(max(0.0, y0) * gh)), int(np.ceil(min(1.0, y1) * gh))
        if c1 <= c0 or r1 <= r0:
            return np.asarray(grid.mean(axis=(1, 2)), dtype=np.float64)
        return np.asarray(grid[:, r0:r1, c0:c1].mean(axis=(1, 2)), dtype=np.float64)


def pose_box(landmarks: np.ndarray, *, min_visibility: float = POSE_MIN_VISIBILITY
             ) -> tuple[float, float, float, float] | None:
    """Normalised box of the visible MediaPipe Pose landmarks (x, y, z, visibility rows); None if < 4."""
    vis = landmarks[:, 3] >= min_visibility
    if int(vis.sum()) < 4:
        return None
    xs, ys = landmarks[vis, 0], landmarks[vis, 1]
    return float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())


def person_region(boxes: Iterable[tuple[float, float, float, float]]
                  ) -> tuple[float, float, float, float] | None:
    """Union of the person boxes seen during the call (normalised), with a margin and room for the head;
    None (whole frame) when no person was found."""
    bs = [b for b in boxes if b[2] > b[0] and b[3] > b[1]]
    if not bs:
        return None
    arr = np.array(bs, dtype=np.float64)
    x0, y0 = float(arr[:, 0].min()), float(arr[:, 1].min())
    x1, y1 = float(arr[:, 2].max()), float(arr[:, 3].max())
    return (
        max(0.0, x0 - PERSON_MARGIN),
        max(0.0, y0 - PERSON_MARGIN - PERSON_HEAD_MARGIN),
        min(1.0, x1 + PERSON_MARGIN),
        min(1.0, y1 + PERSON_MARGIN),
    )


def live_onset_s(
    times: np.ndarray,
    diffs: np.ndarray,
    *,
    diff_min: float = LIVE_DIFF_MIN,
    sustain_s: float = LIVE_SUSTAIN_S,
    moving_share: float = LIVE_MOVING_SHARE,
    min_frames: int = LIVE_MIN_FRAMES,
) -> float | None:
    """Time of the first live frame (see module doc); None if the picture never keeps moving."""
    t = np.asarray(times, dtype=np.float64)
    d = np.nan_to_num(np.asarray(diffs, dtype=np.float64), nan=0.0)
    n = min(len(t), len(d))
    if n == 0:
        return None
    t, d = t[:n], d[:n]
    moving = d > diff_min
    ends = np.searchsorted(t, t + sustain_s, side="left")
    csum = np.concatenate([[0], np.cumsum(moving)])
    first: int | None = None
    for k in (int(x) for x in np.flatnonzero(moving)):
        cnt = int(ends[k]) - k
        if cnt >= min_frames and (csum[ends[k]] - csum[k]) >= moving_share * cnt:
            first = k
            break
    if first is None:
        return None
    # back to the end of the last held stretch before the sustained motion
    onset = 0
    run_start: int | None = None
    for j in range(first):
        if d[j] <= STATIC_DIFF_MAX:
            if run_start is None:
                run_start = j
            if t[j] - t[run_start] >= STATIC_RUN_S:
                onset = j + 1
        else:
            run_start = None
    return float(t[min(onset, first)])


def companion_speech_start_s(timeline_events: Iterable[Mapping[str, Any]]) -> float | None:
    """Start (s, tape clock) of the companion's first aligned word (`companion_alignment` events)."""
    starts = [
        float(w["start_ms"])
        for e in timeline_events
        if e.get("type") == "companion_alignment"
        for w in (e.get("words") or ())
        if isinstance(w, Mapping) and w.get("start_ms") is not None
    ]
    return min(starts) / 1000.0 if starts else None


@dataclass(frozen=True)
class LiveStart:
    live_at_s: float | None  # first live frame on the session clock (None: never came alive)
    speech_start_s: float  # first companion word on the tape clock
    live_start_ms: float  # max(0, live_at − speech_start); never live → the rest of the call
    region: tuple[float, float, float, float] | None  # person region the motion was measured in


def live_start(
    meter: MotionMeter,
    *,
    speech_start_s: float,
    duration_s: float,
    person_boxes: Sequence[tuple[float, float, float, float]] = (),
) -> LiveStart:
    region = person_region(person_boxes)
    onset = live_onset_s(meter.times, meter.diffs(region))
    end = onset if onset is not None else max(duration_s, speech_start_s)
    return LiveStart(
        live_at_s=onset,
        speech_start_s=speech_start_s,
        live_start_ms=max(0.0, end - speech_start_s) * 1000.0,
        region=region,
    )
