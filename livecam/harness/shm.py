"""Cross-platform file-backed mmap 8-slot frame ring buffer (ADR-002 / TZ §5.3).

Ownership (edge-cases §1, C2/C5): in the sandbox the model runs as an unprivileged uid with every capability
dropped, so a ring created by the harness (root, mode 0600) is unreadable for it (`EACCES`). `create(...,
owner=(uid, gid))` hands the file to the sandbox uid (mode stays 0600: nobody else can map it). The ring
directory itself stays harness-owned (0711), so the model cannot create files next to the rings.

Read errors are typed: `SlotOverwrittenError` = the slot already holds a newer frame (the reader lagged; the
frame is simply dropped), `SlotCorruptError` = the writer broke the slot contract (announced a frame it never
published, wrong payload length) — a protocol violation by the model.
"""

from __future__ import annotations

import mmap
import os
import struct
import time
from pathlib import Path

from livecam.common.schemas import PixelFormat

MAGIC = b"LCFB"
VERSION = 1
DEFAULT_SLOTS = 8
GLOBAL_HEADER_SIZE = 64
SLOT_HEADER_SIZE = 64

_PIXFMT_TO_ID: dict[PixelFormat, int] = {"RGB24": 1, "NV12": 2}
_ID_TO_PIXFMT: dict[int, PixelFormat] = {1: "RGB24", 2: "NV12"}

# 4 + 4*6 + 8*2 + 20 = 64 bytes
_GLOBAL_STRUCT = struct.Struct("<4sIIIIIIQQ20s")
# 8 + 8 + 4 + 4 + 40 = 64 bytes
_SLOT_STRUCT = struct.Struct("<QQII40s")


def frame_byte_size(width: int, height: int, pixfmt: PixelFormat) -> int:
    """Return raw frame byte size for RGB24 or NV12."""
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be > 0")
    if pixfmt == "RGB24":
        return width * height * 3
    if pixfmt == "NV12":
        if width % 2 != 0 or height % 2 != 0:
            raise ValueError("NV12 requires even width and height")
        return width * height * 3 // 2
    raise ValueError(f"Unsupported pixel format: {pixfmt}")


def ring_buffer_path(shm_dir: Path, stream: int) -> Path:
    return shm_dir / f"livecam_frames_{stream}"


class SlotReadError(RuntimeError):
    """A frame could not be read from its ring slot."""


class SlotOverwrittenError(SlotReadError):
    """The slot was overwritten by a newer frame before (or while) it was read: drop the frame."""


class SlotCorruptError(SlotReadError):
    """The slot header contradicts the announcement (never published, older seq, wrong payload length)."""


class ShmRingBuffer:
    """8-slot mmap ring buffer shared between harness and model artifact."""

    def __init__(
        self,
        *,
        path: Path,
        fd: int,
        mm: mmap.mmap,
        width: int,
        height: int,
        pixfmt: PixelFormat,
        slots: int,
        slot_stride: int,
        owner: bool,
    ) -> None:
        self.path = path
        self._fd = fd
        self._mm = mm
        self.width = width
        self.height = height
        self.pixfmt: PixelFormat = pixfmt
        self.slots = slots
        self.slot_stride = slot_stride
        self._owner = owner
        self._closed = False

    @classmethod
    def create(
        cls,
        shm_dir: Path,
        stream: int,
        *,
        width: int,
        height: int,
        pixfmt: PixelFormat = "RGB24",
        slots: int = DEFAULT_SLOTS,
        owner: tuple[int, int] | None = None,
    ) -> ShmRingBuffer:
        """Create and initialize a new mmap ring buffer file (mode 0600).

        `owner=(uid, gid)` chowns the file to the sandboxed model's uid so it can map the ring read-write;
        needs privileges (the node harness runs as root) and raises `PermissionError` otherwise.
        """
        shm_dir.mkdir(parents=True, exist_ok=True)
        path = ring_buffer_path(shm_dir, stream)
        stride = frame_byte_size(width, height, pixfmt)
        total_size = GLOBAL_HEADER_SIZE + slots * (SLOT_HEADER_SIZE + stride)
        path.unlink(missing_ok=True)  # never reuse a file (or symlink) someone else prepared
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
        try:
            os.fchmod(fd, 0o600)  # independent of the process umask
            if owner is not None:
                os.fchown(fd, owner[0], owner[1])
            os.ftruncate(fd, total_size)
            mm = mmap.mmap(fd, total_size, access=mmap.ACCESS_WRITE)
            header = _GLOBAL_STRUCT.pack(
                MAGIC,
                VERSION,
                slots,
                width,
                height,
                _PIXFMT_TO_ID[pixfmt],
                stride,
                GLOBAL_HEADER_SIZE,
                SLOT_HEADER_SIZE,
                b"\x00" * 20,
            )
            mm[0:GLOBAL_HEADER_SIZE] = header
            return cls(
                path=path,
                fd=fd,
                mm=mm,
                width=width,
                height=height,
                pixfmt=pixfmt,
                slots=slots,
                slot_stride=stride,
                owner=True,
            )
        except Exception:
            os.close(fd)
            raise

    @classmethod
    def attach(cls, shm_dir: Path, stream: int) -> ShmRingBuffer:
        """Attach to an existing mmap ring buffer created by the harness."""
        path = ring_buffer_path(shm_dir, stream)
        fd = os.open(path, os.O_RDWR)
        try:
            size = os.fstat(fd).st_size
            if size < GLOBAL_HEADER_SIZE:
                raise ValueError(f"Ring buffer file too small: {size}")
            mm = mmap.mmap(fd, size, access=mmap.ACCESS_WRITE)
            magic, ver, slots, width, height, pixfmt_id, stride, hdr_sz, slot_hdr_sz, _ = (
                _GLOBAL_STRUCT.unpack_from(mm, 0)
            )
            if magic != MAGIC or ver != VERSION:
                raise ValueError(f"Invalid ring buffer header: magic={magic!r}, version={ver}")
            if hdr_sz != GLOBAL_HEADER_SIZE or slot_hdr_sz != SLOT_HEADER_SIZE:
                raise ValueError("Unexpected ring buffer header geometry")
            pixfmt = _ID_TO_PIXFMT.get(pixfmt_id)
            if pixfmt is None:
                raise ValueError(f"Unknown pixfmt id: {pixfmt_id}")
            expected_size = GLOBAL_HEADER_SIZE + slots * (SLOT_HEADER_SIZE + stride)
            if size < expected_size:
                raise ValueError(f"Truncated ring buffer: {size} < {expected_size}")
            return cls(
                path=path,
                fd=fd,
                mm=mm,
                width=width,
                height=height,
                pixfmt=pixfmt,
                slots=slots,
                slot_stride=stride,
                owner=False,
            )
        except Exception:
            os.close(fd)
            raise

    def _slot_offset(self, seq: int) -> int:
        slot_idx = seq % self.slots
        return GLOBAL_HEADER_SIZE + slot_idx * (SLOT_HEADER_SIZE + self.slot_stride)

    def write_frame(self, seq: int, frame_bytes: bytes) -> int:
        """Write a raw frame into slot `seq % slots` and publish its header."""
        if len(frame_bytes) != self.slot_stride:
            raise ValueError(f"Frame byte length {len(frame_bytes)} != slot_stride {self.slot_stride}")
        off = self._slot_offset(seq)
        payload_off = off + SLOT_HEADER_SIZE
        # Mark slot writing (state=0), copy payload, then publish seq & state=1
        self._mm[off : off + SLOT_HEADER_SIZE] = _SLOT_STRUCT.pack(seq, 0, len(frame_bytes), 0, b"\x00" * 40)
        self._mm[payload_off : payload_off + len(frame_bytes)] = frame_bytes
        ts_ns = time.monotonic_ns()
        self._mm[off : off + SLOT_HEADER_SIZE] = _SLOT_STRUCT.pack(
            seq, ts_ns, len(frame_bytes), 1, b"\x00" * 40
        )
        return ts_ns

    def read_frame(self, seq: int) -> tuple[int, bytes]:
        """Read frame for `seq`, returning `(write_ts_ns, raw_bytes)`.

        Raises `SlotOverwrittenError` if a newer frame already took the slot (also mid-copy) and
        `SlotCorruptError` if the slot was never published for `seq` or its header is malformed.
        """
        off = self._slot_offset(seq)
        slot_seq, ts_ns, payload_len, state, _ = _SLOT_STRUCT.unpack_from(self._mm, off)
        if slot_seq > seq and state in (0, 1):
            raise SlotOverwrittenError(f"slot for seq={seq} already holds seq={slot_seq} (overwritten)")
        if state != 1 or slot_seq != seq:
            raise SlotCorruptError(f"slot for seq={seq} not published: header seq={slot_seq}, state={state}")
        if payload_len != self.slot_stride:
            raise SlotCorruptError(f"unexpected payload_len {payload_len} != {self.slot_stride} (seq={seq})")
        payload_off = off + SLOT_HEADER_SIZE
        data = bytes(self._mm[payload_off : payload_off + payload_len])
        # Re-check slot sequence after copy to guard against mid-copy overwrite
        slot_seq_after, _, _, state_after, _ = _SLOT_STRUCT.unpack_from(self._mm, off)
        if state_after != 1 or slot_seq_after != seq:
            raise SlotOverwrittenError(f"torn read for seq={seq} (slot rewritten during the copy)")
        return ts_ns, data

    def close(self, *, unlink: bool | None = None) -> None:
        if self._closed:
            return
        self._closed = True
        self._mm.close()
        os.close(self._fd)
        should_unlink = self._owner if unlink is None else unlink
        if should_unlink and self.path.exists():
            self.path.unlink()

    def __enter__(self) -> ShmRingBuffer:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
