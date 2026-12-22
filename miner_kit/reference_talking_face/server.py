"""Positive SFW reference talking-face WebSocket + mmap shm server (protocol: docs/SPEC.md §6).

Streams real-time 720p frames of the fictional adult reference portrait at >= 25 fps,
animating mouth opening directly from incoming 24 kHz companion PCM chunks with natural
eye blinks and subtle upper-face expressions.
"""

from __future__ import annotations

import asyncio
import contextlib
import math
import os
import platform
import signal
import struct
import time
from pathlib import Path

import websockets

from livecam.common.schemas import (
    FrameReadyMsg,
    ModelErrorMsg,
    ModelReadyMsg,
    SessionEndMsg,
    SessionStartMsg,
)
from livecam.harness.protocol import AudioKind, decode_audio_chunk, encode_json_msg, parse_harness_msg
from livecam.harness.shm import ShmRingBuffer
from miner_kit.reference_talking_face.animator import ReferenceFaceAnimator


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


def _pcm_rms(pcm: bytes) -> float:
    n = len(pcm) // 2
    if n <= 0:
        return 0.0
    samples = struct.unpack(f"<{n}h", pcm[: n * 2])
    mean_sq = sum(s * s for s in samples) / n
    return math.sqrt(mean_sq) / 32768.0


async def handle_connection(
    ws: websockets.ServerConnection,
    *,
    shm_dir: Path,
    fps_override: int | None = None,
    portrait_path: Path | None = None,
) -> None:
    ring: ShmRingBuffer | None = None
    producer_task: asyncio.Task[None] | None = None
    stop_event = asyncio.Event()
    audio_level = [0.0]  # latest smoothed companion speech RMS in [0, 1]

    async def _produce(active_ring: ShmRingBuffer, stream: int, fps: int) -> None:
        animator = ReferenceFaceAnimator(
            portrait_path=portrait_path,
            width=active_ring.width,
            height=active_ring.height,
            stream_id=stream,
        )
        interval = 1.0 / fps
        seq = 0
        t_start = time.monotonic()
        while not stop_event.is_set():
            t_s = time.monotonic() - t_start
            # Map speech RMS (~0.02..0.28) cleanly into [0, 1] mouth opening
            mouth_open = min(1.0, max(0.0, (audio_level[0] - 0.015) / 0.22))
            frame_bytes = animator.render_bytes(
                pixfmt=active_ring.pixfmt,
                t_s=t_s,
                mouth_open=mouth_open,
            )
            active_ring.write_frame(seq, frame_bytes)
            pts_ms = int(t_s * 1000)
            await ws.send(encode_json_msg(FrameReadyMsg(stream=stream, seq=seq, pts_ms=pts_ms)))
            seq += 1
            # Gentle decay if no fresh audio chunk arrived yet
            audio_level[0] *= 0.85
            next_t = t_start + seq * interval
            sleep_for = next_t - time.monotonic()
            if sleep_for > 0:
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(stop_event.wait(), timeout=sleep_for)

    try:
        async for message in ws:
            if isinstance(message, bytes):
                kind, _stream, _t_ms, pcm = decode_audio_chunk(message)
                if kind == AudioKind.COMPANION_24K:
                    rms = _pcm_rms(pcm)
                    audio_level[0] = 0.70 * rms + 0.30 * audio_level[0]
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
    portrait_path: Path | None = None,
    stop_signal: asyncio.Event | None = None,
) -> None:
    """Start the Unix-domain WebSocket server until stopped."""
    sock = socket_path or _default_socket_path()
    shm = shm_dir or _default_shm_dir()
    sock.parent.mkdir(parents=True, exist_ok=True)
    if sock.exists():
        sock.unlink()

    async def _handler(ws: websockets.ServerConnection) -> None:
        await handle_connection(ws, shm_dir=shm, fps_override=fps_override, portrait_path=portrait_path)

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
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, stop.set)
    try:
        loop.run_until_complete(serve(stop_signal=stop))
    finally:
        loop.close()


if __name__ == "__main__":
    main()
