"""ffmpeg helpers for recording analysis: frame timestamps, streaming decode, H.264 round trip of stills."""

from __future__ import annotations

import functools
import shutil
import subprocess
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from livecam.harness.recorder import TIMING_TAG_RECV, TIMING_TAG_WALLCLOCK, passthrough_args

TIMING_TAG_PREFIX = "livecam-timing="
__all__ = ["TIMING_TAG_RECV", "TIMING_TAG_WALLCLOCK", "DuplicateMeter", "FrameTimes", "h264_roundtrip",
           "iter_yuv_frames", "measure_duplicates", "passthrough_args", "probe_frame_times"]

Timing = Literal["harness-recv", "legacy-cfr"]


def _bin(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise RuntimeError(f"{name} binary not found in PATH")
    return path


@dataclass(frozen=True)
class FrameTimes:
    """Presentation time (s, session clock) of every encoded video frame, in decode output order."""

    pts_s: np.ndarray
    timing: Timing
    width: int
    height: int

    @property
    def n_frames(self) -> int:
        return len(self.pts_s)


def probe_frame_times(mp4: Path, duration_s: float) -> FrameTimes:
    """Frame times from the container when the recorder stamped harness receive times, else the legacy
    mapping.

    Legacy recordings (fixed `-r 24` while models deliver ~25 fps) drift ~4 % from the audio; frame k is then
    mapped to k · duration / n_frames on the real timeline (what sim/analyze.py did)."""
    ffprobe = _bin("ffprobe")
    meta = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height:format_tags=comment", "-of", "default=nw=1", str(mp4)],
        capture_output=True, text=True, check=True,
    ).stdout
    fields = dict(line.split("=", 1) for line in meta.splitlines() if "=" in line)
    width, height = int(fields.get("width", 0)), int(fields.get("height", 0))
    comment = fields.get("TAG:comment", "")
    pkts = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time",
         "-of", "csv=p=0", str(mp4)],
        capture_output=True, text=True, check=True,
    ).stdout.split()
    vals = [p.strip(",") for p in pkts]
    pts = np.array(sorted(float(v) for v in vals if v not in ("", "N/A")), dtype=np.float64)
    if comment.startswith(TIMING_TAG_PREFIX) and len(pts):
        return FrameTimes(pts_s=pts, timing="harness-recv", width=width, height=height)
    n = len(pkts)
    legacy = np.arange(n, dtype=np.float64) * (duration_s / max(1, n))
    return FrameTimes(pts_s=legacy, timing="legacy-cfr", width=width, height=height)


def iter_yuv_frames(mp4: Path, width: int, height: int) -> Iterator[np.ndarray]:
    """Decode every frame (no frame-rate conversion) as I420 arrays of shape (height·3/2, width)."""
    vf = [] if (width, height) == probe_size(mp4) else ["-vf", f"scale={width}:{height}"]
    cmd = [_bin("ffmpeg"), "-v", "error", "-i", str(mp4), "-map", "0:v:0", *vf, *passthrough_args(),
           "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"]
    size = width * height * 3 // 2
    # stdin=DEVNULL: ffmpeg otherwise reads (and eats) the caller's stdin for its interactive commands
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdout is not None
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield np.frombuffer(buf, np.uint8).reshape(height * 3 // 2, width)
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()


@functools.lru_cache(maxsize=64)
def probe_size(mp4: Path) -> tuple[int, int]:
    out = subprocess.run(
        [_bin("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
         "-of", "csv=p=0", str(mp4)],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    w, h = out.split(",")[:2]
    return int(w), int(h)


def h264_roundtrip(rgb: np.ndarray) -> np.ndarray:
    """Push one RGB image through the recorder's codec path (libx264 ultrafast, yuv420p, 1 s still clip) and
    return the decoded middle frame — the persona portrait seen through the same codec loss as the miner's
    stream."""
    h, w = rgb.shape[:2]
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "still.mp4"
        subprocess.run(
            [_bin("ffmpeg"), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
             "-framerate", "25", "-i", "-", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
             str(out)],
            input=np.ascontiguousarray(rgb).tobytes() * 25, check=True,
        )
        raw = subprocess.run(
            [_bin("ffmpeg"), "-v", "error", "-i", str(out), "-vf", r"select=eq(n\,12)", *passthrough_args(),
             "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            capture_output=True, check=True,
        ).stdout
    return np.frombuffer(raw[: w * h * 3], np.uint8).reshape(h, w, 3).copy()


DUP_THUMB = (160, 90)
DUP_THRESHOLD = 0.02  # mean |Δ| of 160×90 luma thumbnails; encoded duplicates and ±1 LSB noise are below


class DuplicateMeter:
    """Encoded-duplicate detector on the decoded recording.

    A frame is a duplicate when the mean absolute difference of its 160×90 luma thumbnail to the previous
    frame's is below 0.02 grey levels. Hold/padding frames and a still photo with ±1 LSB noise (flattened by
    the encoder) count; calm but live frames do not."""

    def __init__(self, threshold: float = DUP_THRESHOLD) -> None:
        self.threshold = threshold
        self._prev: np.ndarray | None = None
        self.diffs: list[float] = []

    def update(self, luma: np.ndarray) -> np.ndarray:
        """Add a frame; returns its 160×90 luma thumbnail (int16) for other per-frame meters."""
        import cv2

        thumb = cv2.resize(luma, DUP_THUMB, interpolation=cv2.INTER_AREA).astype(np.int16)
        if self._prev is not None:
            self.diffs.append(float(np.abs(thumb - self._prev).mean()))
        self._prev = thumb
        return thumb

    @property
    def flags(self) -> np.ndarray:
        return np.array(self.diffs) < self.threshold

    @property
    def ratio(self) -> float:
        f = self.flags
        return float(f.mean()) if len(f) else 0.0

    @property
    def longest_run(self) -> int:
        longest = cur = 0
        for d in self.flags:
            cur = cur + 1 if d else 0
            longest = max(longest, cur)
        return longest


def measure_duplicates(mp4: Path, width: int, height: int,
                       threshold: float = DUP_THRESHOLD) -> tuple[float, int, int]:
    """(duplicate ratio, longest duplicate run, frames decoded) of a recording."""
    meter = DuplicateMeter(threshold)
    n = 0
    for yuv in iter_yuv_frames(mp4, width, height):
        meter.update(yuv[:height])
        n += 1
    return meter.ratio, meter.longest_run, n
