"""Winks, measured from the eye landmarks.

A video judge sees about one frame per second of a full-body call, and a wink lasts 0.2-2 s. In window 1 all
three judges missed a wink of 1.6 s. Asking them again with eight enlarged frames per second did not help: the
answers changed from run to run, and a blink caught in one frame was called a wink. The landmarks tell them
apart: in a blink both eyes close together, in a wink one eye is shut while the other stays half open at
least. So a requested wink that the judges did not credit is looked for in the recording itself.

The result only ever raises a score. On 14 recordings of window 1 it finds the winks of the three calls that
have one and nothing in the other eleven.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    import numpy as np

# Acts of the catalog with a wink in them, and the score a wink alone earns (rubric v4: 8 = the outcome is
# there, 6 = one of two acts is clearly done).
WINK_ACTS: Final[dict[str, float]] = {"wink_at_camera": 8.0, "bite_lip_and_wink": 6.0}

SAMPLE_FPS: Final[float] = 12.5
LEAD_S: Final[float] = 5.0  # seconds before the request that help to learn how open the eyes normally are
# Openness of an eye as a share of its own median.
SHUT_MAX: Final[float] = 0.30  # a squint of both eyes reads 0.35 / 0.69
OPEN_MIN: Final[float] = 0.45
GAP_MIN: Final[float] = 0.25
MIN_S: Final[float] = 0.15  # three samples in a row; an uneven blink lasts one
# Two lid distances over the eye's width, for each eye (FaceMesh points).
_EYES: Final[tuple[tuple[tuple[int, int], ...], ...]] = (
    ((33, 133), (160, 144), (158, 153)),
    ((362, 263), (385, 380), (387, 373)),
)


@dataclass(frozen=True)
class Wink:
    start_s: float
    end_s: float

    @property
    def length_s(self) -> float:
        return self.end_s - self.start_s


def eye_openness(landmarks: np.ndarray) -> tuple[float, float]:
    """How open each eye is: lid distance over the eye's width."""
    import numpy as np

    def dist(pair: tuple[int, int]) -> float:
        return float(np.linalg.norm(landmarks[pair[0]] - landmarks[pair[1]]))

    first, second = ((dist(a) + dist(b)) / (2.0 * dist(width) + 1e-6) for width, a, b in _EYES)
    return first, second


def winks_in(times_s: Sequence[float], openness: Sequence[tuple[float, float]]) -> list[Wink]:
    """Winks in a series of (one eye, the other eye) openness values."""
    import numpy as np

    if len(times_s) < 20:
        return []
    values = np.asarray(openness, dtype=np.float64)
    share = values / np.maximum(np.median(values, axis=0), 1e-6)
    out: list[Wink] = []
    for shut, other in ((0, 1), (1, 0)):
        on = (share[:, shut] < SHUT_MAX) & (share[:, other] > OPEN_MIN)
        on &= share[:, other] - share[:, shut] > GAP_MIN
        start: int | None = None
        for i, hit in enumerate([*on.tolist(), False]):
            if hit and start is None:
                start = i
            elif not hit and start is not None:
                if times_s[i - 1] - times_s[start] >= MIN_S:
                    out.append(Wink(round(times_s[start], 2), round(times_s[i - 1], 2)))
                start = None
    return sorted(out, key=lambda w: w.start_s)


def find_winks(mp4: Path, start_s: float, end_s: float) -> list[Wink]:
    """Winks that begin in [start_s, end_s] of a recording. Raises when the file is unreadable."""
    import cv2

    from livecam.metrics.assets import resolve_cv_assets
    from livecam.metrics.face import FaceTracker

    cap = cv2.VideoCapture(str(mp4))
    times: list[float] = []
    eyes: list[tuple[float, float]] = []
    try:
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if w <= 0 or h <= 0:
            raise RuntimeError(f"cannot read {mp4.name}")
        due = max(0.0, start_s - LEAD_S)
        cap.set(cv2.CAP_PROP_POS_MSEC, due * 1000.0)
        with FaceTracker(resolve_cv_assets().require(), w, h) as tracker:
            while cap.grab():
                t = float(cap.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0  # recordings keep the real receive times
                if t > end_s:
                    break
                if t + 1e-6 < due:
                    continue
                due = max(due + 1.0 / SAMPLE_FPS, t)
                ok, frame = cap.retrieve()
                obs = tracker(frame) if ok else None
                if obs is not None:
                    times.append(t)
                    eyes.append(eye_openness(obs.landmarks))
    finally:
        cap.release()
    return [x for x in winks_in(times, eyes) if x.start_s >= start_s]
