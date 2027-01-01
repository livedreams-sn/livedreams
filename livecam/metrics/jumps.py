"""Sudden changes of the whole picture inside a call: a pose that snaps back, a flash, a new clip spliced in.

A jump is one frame that differs from the one before it far more than its neighbours do, so neither a fast
gesture nor a noisy picture counts. Shown to miners with the recorded call; it does not change a score. In
window 1 it finds the three jumps of the call whose picture the judge rejected.
"""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Final

W: Final[int] = 180
H: Final[int] = 320
MIN_CHANGE: Final[float] = 1.5  # mean change of the 8-bit grey picture
MIN_RATIO: Final[float] = 8.0  # times the median change of the second around it
FLOOR: Final[float] = 0.15  # a still picture: everything would be many times zero
REACH: Final[int] = 12  # frames on each side
MERGE_S: Final[float] = 0.5
TIMEOUT_S: Final[float] = 120.0


def jumps_in(changes: Sequence[float], fps: float) -> list[float]:
    """Seconds at which the picture jumps, from the change of every frame against the one before it."""
    import numpy as np

    d = np.asarray(changes, dtype=np.float64)
    out: list[float] = []
    for i in np.flatnonzero(d > MIN_CHANGE):
        around = np.r_[d[max(0, i - REACH) : i], d[i + 1 : i + 1 + REACH]]
        if len(around) < REACH or d[i] < MIN_RATIO * max(FLOOR, float(np.median(around))):
            continue
        t = round(float(i + 1) / fps, 1)
        if not out or t - out[-1] > MERGE_S:
            out.append(t)
    return out


def picture_jumps(mp4: Path) -> list[float]:
    """Jumps of a recording, in seconds. Raises when the file is unreadable."""
    import numpy as np

    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=avg_frame_rate",
         "-of", "csv=p=0", str(mp4)],
        capture_output=True, text=True, timeout=TIMEOUT_S, check=True,
    ).stdout.strip().strip(",")  # fmt: skip
    num, _, den = probe.partition("/")
    fps = float(num) / float(den or 1)
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(mp4), "-vf", f"scale={W}:{H}", "-pix_fmt", "gray",
           "-f", "rawvideo", "-"]  # fmt: skip
    changes: list[float] = []
    last: np.ndarray | None = None
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        assert proc.stdout is not None
        while len(raw := proc.stdout.read(W * H)) == W * H:
            frame = np.frombuffer(raw, np.uint8).astype(np.int16)
            if last is not None:
                changes.append(float(np.abs(frame - last).mean()))
            last = frame
    if proc.returncode != 0 or not changes:
        raise RuntimeError(f"cannot read {mp4.name}")
    return jumps_in(changes, fps)
