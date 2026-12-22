"""Reference dummy artifact server implementing the protocol (docs/SPEC.md §6) over Unix WebSocket + mmap shm.

Generates lightweight, deterministic, non-static 720p frames at >= 25 fps in RGB24 or NV12.
Intended as both the Week 1 contract smoke target and the starting template for miner containers.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import platform
import signal
import time
from pathlib import Path

import websockets

from livecam.common.schemas import (
    FrameReadyMsg,
    ModelErrorMsg,
    ModelReadyMsg,
    PixelFormat,
    SessionEndMsg,
    SessionStartMsg,
)
from livecam.harness.protocol import decode_audio_chunk, encode_json_msg, parse_harness_msg
from livecam.harness.shm import ShmRingBuffer, frame_byte_size


def _default_socket_path() -> Path:
    env = os.environ.get("LIVECAM_SOCKET_PATH")
    if env:
        return Path(env)
    if platform.system() == "Linux":
        return Path("/run/livecam/model.sock")
    return Path("/tmp/livecam/model.sock")


def _default_shm_dir() -> Path:
    env = os.environ.get("LIVECAM_SHM_DIR")
    if env:
        return Path(env)
    return Path("/dev/shm") if platform.system() == "Linux" else Path("/tmp/livecam/shm")


def _build_dummy_frame(buf: bytearray, seq: int, width: int, height: int, pixfmt: PixelFormat) -> None:
    """Mutate a pre-allocated frame buffer deterministically per frame index."""
    # Update a high-contrast moving horizontal band so every frame is clearly distinct
    band_h = 64
    y = (seq * 29) % max(1, height - band_h)
    color_byte = 110 + ((seq * 53) % 140)
    if pixfmt == "RGB24":
        row_bytes = width * 3
        stripe = bytes([color_byte, (255 - color_byte) if seq % 2 else color_byte, 200]) * width
        start = y * row_bytes
        for r in range(band_h):
            off = start + r * row_bytes
            buf[off : off + row_bytes] = stripe
    else:  # NV12: Y plane (w*h) followed by interleaved UV plane (w*h//2)
        stripe = bytes([220 if seq % 2 == 0 else 115]) * width
        start = y * width
        for r in range(band_h):
            off = start + r * width
            buf[off : off + width] = stripe


async def handle_connection(
    ws: websockets.ServerConnection,
    *,
    shm_dir: Path,
    fps_override: int | None = None,
) -> None:
    ring: ShmRingBuffer | None = None
    producer_task: asyncio.Task[None] | None = None
    stop_event = asyncio.Event()

    async def _produce(active_ring: ShmRingBuffer, stream: int, fps: int) -> None:
        interval = 1.0 / fps
        # Initialize with non-black neutral background so frame 0 passes black-frame gate
        frame_buf = bytearray(
            bytes([48]) * frame_byte_size(active_ring.width, active_ring.height, active_ring.pixfmt)
        )
        seq = 0
        t_start = time.monotonic()
        while not stop_event.is_set():
            _build_dummy_frame(frame_buf, seq, active_ring.width, active_ring.height, active_ring.pixfmt)
            active_ring.write_frame(seq, bytes(frame_buf))
            pts_ms = int((time.monotonic() - t_start) * 1000)
            await ws.send(encode_json_msg(FrameReadyMsg(stream=stream, seq=seq, pts_ms=pts_ms)))
            seq += 1
            next_t = t_start + seq * interval
            sleep_for = next_t - time.monotonic()
            if sleep_for > 0:
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(stop_event.wait(), timeout=sleep_for)

    try:
        async for message in ws:
            if isinstance(message, bytes):
                decode_audio_chunk(message)
                continue
            msg = parse_harness_msg(message)
            if isinstance(msg, SessionStartMsg):
                stop_event.clear()
                ring = ShmRingBuffer.attach(shm_dir, msg.stream)
                fps = fps_override or max(25, msg.persona.target_fps + 1)
                await ws.send(
                    encode_json_msg(
                        ModelReadyMsg(
                            stream=msg.stream,
                            width=ring.width,
                            height=ring.height,
                            pixfmt=ring.pixfmt,
                        )
                    )
                )
                producer_task = asyncio.create_task(_produce(ring, msg.stream, fps))
            elif isinstance(msg, SessionEndMsg):
                stop_event.set()
                if producer_task is not None:
                    await producer_task
                    producer_task = None
                break
    except Exception as exc:
        with contextlib.suppress(Exception):
            await ws.send(encode_json_msg(ModelErrorMsg(stream=0, code="internal", msg=str(exc))))
    finally:
        stop_event.set()
        if producer_task is not None:
            producer_task.cancel()
        if ring is not None:
            ring.close(unlink=False)


async def serve(
    *,
    socket_path: Path | None = None,
    shm_dir: Path | None = None,
    fps_override: int | None = None,
    stop_signal: asyncio.Event | None = None,
) -> None:
    """Start the Unix-domain WebSocket server until stopped."""
    sock = socket_path or _default_socket_path()
    shm = shm_dir or _default_shm_dir()
    sock.parent.mkdir(parents=True, exist_ok=True)
    if sock.exists():
        sock.unlink()

    async def _handler(ws: websockets.ServerConnection) -> None:
        await handle_connection(ws, shm_dir=shm, fps_override=fps_override)

    server = await websockets.unix_serve(_handler, path=str(sock))
    async with server:
        if stop_signal is not None:
            await stop_signal.wait()
        else:
            await asyncio.Future()


def main() -> None:
    stop = asyncio.Event()
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)
    try:
        loop.run_until_complete(serve(stop_signal=stop))
    finally:
        loop.close()


if __name__ == "__main__":
    main()
