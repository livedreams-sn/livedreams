"""WP3 ffmpeg H.264 MP4 recorder with audio muxing and SHA-256 integrity.

Frames are stamped with the harness receive time (variable frame rate), so the video timeline matches the tape
audio exactly — a fixed `-r` would stretch a 25 fps stream recorded "at 24 fps" to 41.7 s for a 40 s tape and
drift lips away from speech. Raw frames are wrapped in a minimal Matroska stream (V_UNCOMPRESSED, 1 ms
timestamps) on ffmpeg's stdin; libx264 ultrafast encodes them with their timestamps (`-copyts`, passthrough),
and the MP4 `comment` tag records the timing mode for the analysis (`livecam.metrics.recording`). If the local
ffmpeg cannot demux that stream, the recorder falls back to ffmpeg's own wall-clock stamping."""

from __future__ import annotations

import contextlib
import functools
import re
import shutil
import struct
import subprocess
import time
from pathlib import Path

from livecam.common.hashing import sha256_file
from livecam.common.schemas import PixelFormat

TIMING_TAG_RECV = "livecam-timing=harness-recv-v1"
TIMING_TAG_WALLCLOCK = "livecam-timing=harness-wallclock-v1"
_FOURCC = {"RGB24": b"RGB\x18", "NV12": b"NV12"}


def _ffmpeg_bin() -> str:
    path = shutil.which("ffmpeg")
    if path is None:
        raise RuntimeError("ffmpeg binary not found in PATH")
    return path


@functools.cache
def ffmpeg_version() -> tuple[int, int]:
    """(major, minor) of the ffmpeg in PATH; git builds (`N-…`) count as new."""
    out = subprocess.run([_ffmpeg_bin(), "-version"], capture_output=True, text=True, check=False).stdout
    m = re.search(r"ffmpeg version n?(\d+)\.(\d+)", out)
    return (int(m.group(1)), int(m.group(2))) if m else (99, 0)


def passthrough_args() -> list[str]:
    """Keep every frame with its own timestamp: `-fps_mode` since ffmpeg 5.1, `-vsync` before (4.4 on Ubuntu
    22.04)."""
    return ["-fps_mode", "passthrough"] if ffmpeg_version() >= (5, 1) else ["-vsync", "passthrough"]


# --- minimal Matroska (EBML) writer for raw frames ---------------------------------------------------------


def _vint_size(n: int) -> bytes:
    for length in range(1, 9):
        if n < (1 << (7 * length)) - 1:
            return ((1 << (7 * length)) | n).to_bytes(length, "big")
    raise ValueError(f"EBML element too large: {n}")


def _el(eid: int, payload: bytes) -> bytes:
    return eid.to_bytes((eid.bit_length() + 7) // 8, "big") + _vint_size(len(payload)) + payload


def _uint(eid: int, value: int) -> bytes:
    return _el(eid, value.to_bytes(max(1, (value.bit_length() + 7) // 8), "big"))


def mkv_header(width: int, height: int, pixfmt: PixelFormat) -> bytes:
    """EBML header + live (unknown-size) Segment + Info (1 ms timestamps) + one V_UNCOMPRESSED video track."""
    ebml = _el(0x1A45DFA3, _uint(0x4286, 1) + _uint(0x42F7, 1) + _uint(0x42F2, 4) + _uint(0x42F3, 8)
               + _el(0x4282, b"matroska") + _uint(0x4287, 4) + _uint(0x4285, 2))
    segment = bytes.fromhex("18538067") + bytes.fromhex("01FFFFFFFFFFFFFF")
    info = _el(0x1549A966, _uint(0x2AD7B1, 1_000_000) + _el(0x4D80, b"livecam") + _el(0x5741, b"livecam"))
    video = _el(0xE0, _uint(0xB0, width) + _uint(0xBA, height) + _el(0x2EB524, _FOURCC[pixfmt]))
    track = _el(
        0xAE, _uint(0xD7, 1) + _uint(0x73C5, 1) + _uint(0x83, 1) + _el(0x86, b"V_UNCOMPRESSED") + video
    )
    return ebml + segment + info + _el(0x1654AE6B, track)


def _el_head(eid: int, size: int) -> bytes:
    return eid.to_bytes((eid.bit_length() + 7) // 8, "big") + _vint_size(size)


def mkv_frame_parts(t_ms: int, frame_len: int, duration_ms: int | None = None) -> tuple[bytes, bytes]:
    """(prefix, suffix) around the raw frame bytes of one Cluster (absolute timestamp) holding one keyframe —
    a SimpleBlock, or a BlockGroup with BlockDuration for the last frame. The frame itself is never copied."""
    block_head = b"\x81" + struct.pack(">hB", 0, 0x80 if duration_ms is None else 0x00)
    stamp = _uint(0xE7, t_ms)
    if duration_ms is None:
        inner = _el_head(0xA3, len(block_head) + frame_len) + block_head  # SimpleBlock
        suffix = b""
    else:
        suffix = _uint(0x9B, max(1, duration_ms))  # BlockGroup(Block, BlockDuration)
        block = _el_head(0xA1, len(block_head) + frame_len) + block_head
        inner = _el_head(0xA0, len(block) + frame_len + len(suffix)) + block
    cluster = _el_head(0x1F43B675, len(stamp) + len(inner) + frame_len + len(suffix)) + stamp
    return cluster + inner, suffix


def mkv_frame(t_ms: int, frame: bytes, duration_ms: int | None = None) -> bytes:
    prefix, suffix = mkv_frame_parts(t_ms, len(frame), duration_ms)
    return prefix + frame + suffix


@functools.cache
def mkv_pipe_supported() -> bool:
    """Whether the local ffmpeg demuxes the raw Matroska stream (checked once per process)."""
    frame = bytes(16 * 16 * 3)
    data = mkv_header(16, 16, "RGB24") + mkv_frame(0, frame) + mkv_frame(40, frame, 40)
    try:
        proc = subprocess.run(
            [_ffmpeg_bin(), "-v", "error", "-f", "matroska", "-i", "pipe:0", "-f", "null", "-"],
            input=data, capture_output=True, timeout=20, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return proc.returncode == 0


class FfmpegVideoRecorder:
    """Streams raw RGB24 or NV12 frames into ffmpeg to produce an H.264 MP4 timed by harness receive time.

    `write_frame(frame, t_s)` takes the receive time in seconds since session start (audio t = 0); without it
    the recorder uses its own monotonic clock from `clock_origin` (default: the first frame). `fps` is the
    nominal rate, used only as the duration of the last frame when `close()` gets no end time."""

    def __init__(
        self,
        output_path: Path,
        *,
        width: int,
        height: int,
        fps: int,
        pixfmt: PixelFormat,
        audio_wav_path: Path | None = None,
        clock_origin: float | None = None,
    ) -> None:
        ffmpeg_bin = _ffmpeg_bin()
        self.output_path = output_path
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._frame_ms = max(1, round(1000 / max(1, fps)))
        self._origin = clock_origin
        self.mode = "recv" if mkv_pipe_supported() else "wallclock"

        in_pixfmt = "rgb24" if pixfmt == "RGB24" else "nv12"
        if self.mode == "recv":
            cmd = [ffmpeg_bin, "-y", "-v", "error", "-f", "matroska", "-i", "pipe:0"]
        else:
            cmd = [ffmpeg_bin, "-y", "-v", "error", "-use_wallclock_as_timestamps", "1", "-f", "rawvideo",
                   "-pix_fmt", in_pixfmt, "-s", f"{width}x{height}", "-i", "pipe:0"]
        has_audio = audio_wav_path is not None and audio_wav_path.is_file()
        if has_audio:
            cmd.extend(["-i", str(audio_wav_path), "-map", "0:v:0", "-map", "1:a:0"])
        cmd.extend(["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", *passthrough_args()])
        if self.mode == "recv":
            cmd.extend(["-copyts", "-enc_time_base:v", "1:1000", "-video_track_timescale", "1000"])
        if has_audio:
            cmd.extend(["-c:a", "aac", "-b:a", "128k"])
        tag = TIMING_TAG_RECV if self.mode == "recv" else TIMING_TAG_WALLCLOCK
        cmd.extend(["-metadata", f"comment={tag}", "-movflags", "+faststart", str(self.output_path)])

        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        self._closed = False
        self.frames_written = 0
        self._pending: tuple[int, bytes] | None = None  # last frame, written when its duration is known
        self._last_ms = -1
        if self.mode == "recv":
            self._write(mkv_header(width, height, pixfmt))

    def _write(self, data: bytes) -> None:
        if self._proc.stdin is None:
            raise RuntimeError("Recorder already closed")
        self._proc.stdin.write(data)

    def _write_frame_block(self, t_ms: int, frame: bytes, duration_ms: int | None = None) -> None:
        prefix, suffix = mkv_frame_parts(t_ms, len(frame), duration_ms)
        self._write(prefix)
        self._write(frame)
        if suffix:
            self._write(suffix)

    def write_frame(self, raw_frame: bytes, t_s: float | None = None) -> None:
        """Append a frame received at `t_s` seconds after session start (None: now on the recorder clock)."""
        if self._closed or self._proc.stdin is None:
            raise RuntimeError("Recorder already closed")
        if self.mode == "wallclock":
            self._write(raw_frame)
            self.frames_written += 1
            return
        if t_s is None:
            now = time.monotonic()
            if self._origin is None:
                self._origin = now
            t_s = now - self._origin
        t_ms = max(0, round(t_s * 1000.0), self._last_ms + 1)  # strictly increasing, 1 ms resolution
        if self._pending is not None:
            self._write_frame_block(*self._pending)
        self._pending = (t_ms, raw_frame)
        self._last_ms = t_ms
        self.frames_written += 1

    def close(self, end_s: float | None = None) -> str | None:
        """Finalize the MP4 and return its SHA-256 hex digest (None if zero frames were written).

        `end_s` (session end on the same clock) sets how long the last frame stays on screen."""
        if self._closed:
            return sha256_file(self.output_path) if self.output_path.is_file() else None
        self._closed = True
        try:
            if self._pending is not None:
                t_ms, frame = self._pending
                last = round(end_s * 1000.0) - t_ms if end_s is not None else self._frame_ms
                self._write_frame_block(t_ms, frame, max(1, last))
                self._pending = None
        except BrokenPipeError:
            pass
        if self._proc.stdin is not None:
            with contextlib.suppress(BrokenPipeError):
                self._proc.stdin.close()
        stderr_bytes = self._proc.stderr.read() if self._proc.stderr is not None else b""
        rc = self._proc.wait(timeout=30)
        if self.frames_written == 0:
            if self.output_path.is_file():
                self.output_path.unlink()
            return None
        if rc != 0:
            raise RuntimeError(
                f"ffmpeg exited with code {rc}: {stderr_bytes.decode('utf-8', errors='replace')[:400]}"
            )
        return sha256_file(self.output_path)
