"""WP3 replay harness: real-time tape pacing, MP4 recording, WP6 gates, Merkle chunks, multi-stream.

Robustness contract (docs/ops/edge-cases.md §4, P0-3): whatever the model does, `run_replay_session` either
returns a `SessionResult` or raises a typed fault — `SessionFault` (a `MinerFault`: protocol violation,
crash, hang, flood; `code` says which) or `HarnessFault` (an `InfraFault`: our recorder / ring / tape). It is
bounded in time (connect + ready timeouts, then tape duration + grace for the streaming phase, so a
slow-loris reader cannot stretch a 6 s session to 110 s) and in memory (model messages ≤ 64 KiB, frames are
streamed to the recorder and a running statistics accumulator instead of being kept, and frames above
`fps_cap_ratio` × target fps are dropped before they are read from the ring).
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import websockets
from websockets.frames import CloseCode

from livecam.common.hashing import merkle_root, sha256_bytes
from livecam.common.ids import new_session_id, new_trace_id
from livecam.common.schemas import (
    STREAM_HEIGHT,
    STREAM_WIDTH,
    CallEventMsg,
    DirectiveMsg,
    FrameReadyMsg,
    GateOutcome,
    ModelErrorMsg,
    ModelReadyMsg,
    PersonaPack,
    PixelFormat,
    SessionEndMsg,
    SessionResult,
    SessionStartMsg,
)
from livecam.harness.protocol import (
    AudioKind,
    ModelOutboundMsg,
    ProtocolError,
    encode_audio_chunk,
    encode_json_msg,
    parse_model_msg,
)
from livecam.harness.recorder import FfmpegVideoRecorder
from livecam.harness.shm import ShmRingBuffer, SlotCorruptError, SlotOverwrittenError
from livecam.metrics.extractors import FrameStatsAccumulator
from livecam.metrics.gates import evaluate_session_gates
from livecam.obs.logger import ObsLogger
from livecam.scheduler.faults import InfraFault, MinerFault
from livecam.tapes.demo_builder import (
    COMPANION_SAMPLE_RATE,
    USER_MIC_SAMPLE_RATE,
    LoadedTape,
    load_tape_bundle,
)

MAX_MODEL_MESSAGE_BYTES = 64 * 1024  # model → harness messages are tiny JSON (ready / frame_ready / error)
MAX_MODEL_QUEUE = 64  # messages buffered by websockets before it stops reading the socket (backpressure)
READY_TIMEOUT_S = 15.0
CLOSE_TIMEOUT_S = 2.0
FPS_CAP_RATIO = 1.5  # frames above 1.5 × target fps are dropped unread (token bucket)
FPS_CAP_BURST = 4.0  # token bucket depth (frames)
FPS_CAP_FAIL_SHARE = 0.2  # gate `frame_rate_cap` fails when > 20 % of the announced frames were over the cap


def default_session_grace_s(duration_s: float) -> float:
    """Slack of the streaming phase beyond the tape duration."""
    return max(10.0, 0.25 * duration_s)


class SessionFault(MinerFault):
    """The model broke the session: the session fails (typed `code`), the window goes on.

    Codes: connect_timeout, ready_timeout, connection_closed, message_too_big, protocol_violation,
    malformed_message, unknown_message_type, model_error, geometry_mismatch, shm_slot_corrupt,
    session_deadline.
    """

    def __init__(self, code: str, detail: str, *, frames_received: int = 0) -> None:
        super().__init__(f"{code}: {detail}"[:500])
        self.code = code
        self.detail = detail
        self.frames_received = frames_received


class HarnessFault(InfraFault):
    """Our side failed (tape bundle, frame ring, recorder): never counted against the miner."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}"[:500])
        self.code = code


def _closed_fault(exc: websockets.ConnectionClosed, frames: int) -> SessionFault:
    rcvd = exc.rcvd.code if exc.rcvd is not None else None
    sent = exc.sent.code if exc.sent is not None else None
    if CloseCode.MESSAGE_TOO_BIG in (rcvd, sent):
        return SessionFault(
            "message_too_big", f"model message above the size limit ({exc})", frames_received=frames
        )
    return SessionFault("connection_closed", f"model closed the connection mid-session ({exc})",
                        frames_received=frames)


def _parse(raw: str | bytes, frames: int) -> ModelOutboundMsg:
    if not isinstance(raw, str):
        raise SessionFault("protocol_violation", f"binary message from the model ({len(raw)} B)",
                           frames_received=frames)
    try:
        return parse_model_msg(raw)
    except ProtocolError as exc:
        raise SessionFault(exc.code, str(exc), frames_received=frames) from exc


def _abort(ws: websockets.ClientConnection) -> None:
    with contextlib.suppress(Exception):
        ws.transport.abort()


async def _close_bounded(ws: websockets.ClientConnection) -> None:
    """Closing handshake, at most CLOSE_TIMEOUT_S (a graceful close waits for the peer to read our frames)."""
    try:
        await asyncio.wait_for(ws.close(), timeout=CLOSE_TIMEOUT_S)
    except Exception:  # TimeoutError included
        _abort(ws)


def _first_fault(eg: BaseExceptionGroup[BaseException]) -> BaseException:
    """The exception to surface from a task group: a typed fault first, else the first error."""
    flat: list[BaseException] = []
    stack: list[BaseException] = [eg]
    while stack:
        e = stack.pop(0)
        if isinstance(e, BaseExceptionGroup):
            stack[0:0] = list(e.exceptions)
        else:
            flat.append(e)
    for e in flat:
        if isinstance(e, SessionFault | HarnessFault):
            return e
    return flat[0] if flat else eg


async def run_replay_session(
    *,
    socket_path: Path,
    shm_dir: Path,
    duration_s: float = 3.0,
    width: int = STREAM_WIDTH,
    height: int = STREAM_HEIGHT,
    target_fps: int = 24,
    pixfmt: PixelFormat = "RGB24",
    stream: int = 0,
    window_id: int = 0,
    tape_id: str = "synthetic-smoke",
    tape_dir: Path | None = None,
    record_mp4_path: Path | None = None,
    artifact_hash: str = "sha256:" + "0" * 64,
    logger: ObsLogger | None = None,
    connect_timeout_s: float = 10.0,
    ready_timeout_s: float = READY_TIMEOUT_S,
    session_grace_s: float | None = None,
    max_message_bytes: int = MAX_MODEL_MESSAGE_BYTES,
    fps_cap_ratio: float = FPS_CAP_RATIO,
    ring_owner: tuple[int, int] | None = None,
    _collect_frame_hashes: list[str] | None = None,
) -> SessionResult:
    """Run a real-time replay session against an artifact Unix WebSocket server.

    All fps, first-frame latency, and gap timings are measured strictly on the harness
    monotonic clock; model-reported `pts_ms` is ignored for scoring (TZ §9 #10).
    When `tape_dir` is provided, plays the verified tape audio and timeline in memory
    with zero look-ahead. When `record_mp4_path` is provided, muxes H.264 MP4 via ffmpeg.
    `ring_owner=(uid, gid)` hands the frame ring to a sandboxed model's uid (needs root).
    Raises `SessionFault` (miner) or `HarnessFault` (infra); see the module docstring.
    """
    loaded_tape: LoadedTape | None = None
    if tape_dir is not None:
        try:
            loaded_tape = load_tape_bundle(tape_dir, width=width, height=height, target_fps=target_fps)
            persona = loaded_tape.session_persona(pixfmt=pixfmt)  # portrait inlined as a data URI
        except Exception as exc:
            raise HarnessFault("tape_unreadable", f"{type(exc).__name__}: {exc}") from exc
        duration_s = loaded_tape.meta.duration_ms / 1000.0
        tape_id = loaded_tape.meta.tape_id
    else:
        persona = PersonaPack(
            persona_id="synthetic-persona-01",
            body_description="fictional adult test persona",
            clothing="casual dress",
            hair="dark",
            width=width,
            height=height,
            target_fps=target_fps,
            pixfmt=pixfmt,
        )
    grace_s = default_session_grace_s(duration_s) if session_grace_s is None else session_grace_s

    session_id = new_session_id()
    trace_id = new_trace_id()
    recorder: FfmpegVideoRecorder | None = None
    if record_mp4_path is not None:
        try:
            recorder = FfmpegVideoRecorder(
                record_mp4_path,
                width=width,
                height=height,
                fps=target_fps,
                pixfmt=pixfmt,
                audio_wav_path=loaded_tape.companion_wav_path if loaded_tape is not None else None,
            )
        except Exception as exc:
            raise HarnessFault("recorder_failed", f"{type(exc).__name__}: {exc}") from exc

    stats = FrameStatsAccumulator(width=width, height=height, pixfmt=pixfmt)
    recv_times_ms: list[float] = []
    frame_hashes: list[str] = []
    chunk_buckets: dict[int, list[str]] = defaultdict(list)
    first_audio_ts: list[float] = []
    counters = {"announced": 0, "over_cap": 0, "overwritten": 0, "stale_seq": 0, "other_stream": 0}
    raw_dup_state: dict[str, Any] = {
        "prev_fh": None,
        "prev_ms": None,
        "dup_count": 0,
        "freeze_start_ms": None,
        "max_freeze_ms": 0.0,
        "opening": True,  # still the first picture: start-up time, limited by the live_start gate
        "opening_ms": 0.0,
    }
    t0 = 0.0
    cap_rate = max(1.0, fps_cap_ratio * target_fps)

    def _log_failure(exc: BaseException) -> None:
        if logger is not None:
            logger.log(
                "harness",
                "harness.session.failed",
                level="error",
                window_id=window_id,
                session_id=session_id,
                tape_id=tape_id,
                stream=stream,
                artifact_hash=artifact_hash,
                trace_id=trace_id,
                reason=str(exc)[:500],
                inputs={
                    "error_code": getattr(exc, "code", type(exc).__name__),
                    "frames_received": len(frame_hashes),
                },
            )

    try:
        try:
            ring = ShmRingBuffer.create(
                shm_dir, stream, width=width, height=height, pixfmt=pixfmt, owner=ring_owner
            )
        except FileExistsError as exc:  # someone planted a file / link where our ring goes
            raise SessionFault("protocol_violation", f"ring path occupied: {exc}") from exc
        except OSError as exc:
            raise HarnessFault("ring_unavailable", f"{type(exc).__name__}: {exc}") from exc
        with ring:
            try:
                ws = await _connect_with_retry(
                    socket_path, timeout_s=connect_timeout_s, max_size=max_message_bytes
                )
            except TimeoutError as exc:
                raise SessionFault("connect_timeout", str(exc)) from exc
            try:
                start_msg = SessionStartMsg(t_ms=0, stream=stream, persona=persona)
                try:
                    await asyncio.wait_for(ws.send(encode_json_msg(start_msg)), timeout=ready_timeout_s)
                    raw_ready = await asyncio.wait_for(ws.recv(), timeout=ready_timeout_s)
                except TimeoutError as exc:
                    raise SessionFault(
                        "ready_timeout", f"no 'ready' within {ready_timeout_s:.0f} s of session_start"
                    ) from exc
                except websockets.ConnectionClosed as exc:
                    raise _closed_fault(exc, 0) from exc
                ready = _parse(raw_ready, 0)
                if isinstance(ready, ModelErrorMsg):
                    raise SessionFault(
                        "model_error", f"artifact error during startup: {ready.code}: {ready.msg}"
                    )
                if not isinstance(ready, ModelReadyMsg):
                    raise SessionFault("protocol_violation", f"expected 'ready', got {ready.type!r}")
                if (ready.width, ready.height, ready.pixfmt) != (width, height, pixfmt):
                    raise SessionFault(
                        "geometry_mismatch",
                        f"artifact geometry {(ready.width, ready.height, ready.pixfmt)} "
                        f"!= {(width, height, pixfmt)}",
                    )

                if logger is not None:
                    logger.log(
                        "harness",
                        "harness.session.started",
                        window_id=window_id,
                        session_id=session_id,
                        tape_id=tape_id,
                        stream=stream,
                        artifact_hash=artifact_hash,
                        trace_id=trace_id,
                        reason="artifact handshake ready",
                        inputs={
                            "width": width,
                            "height": height,
                            "target_fps": target_fps,
                            "pixfmt": pixfmt,
                            "duration_s": round(duration_s, 3),
                        },
                    )

                t0 = time.monotonic()
                last_seq = -1
                stop_receiving = asyncio.Event()
                end_sent = asyncio.Event()

                async def _send(data: str | bytes) -> None:
                    try:
                        await ws.send(data)
                    except websockets.ConnectionClosed as exc:
                        raise _closed_fault(exc, len(frame_hashes)) from exc

                async def _sender() -> None:
                    step_s = 0.1
                    steps = max(1, int(round(duration_s / step_s)))
                    comp_bytes_per_step = int(COMPANION_SAMPLE_RATE * 2 * step_s)  # 4800 bytes
                    mic_bytes_per_step = int(USER_MIC_SAMPLE_RATE * 2 * step_s)  # 3200 bytes
                    default_comp = b"\x01\x00" * (comp_bytes_per_step // 2)
                    default_mic = b"\x00\x00" * (mic_bytes_per_step // 2)

                    pending_events = (
                        sorted(loaded_tape.timeline_events, key=lambda e: int(e.get("t_ms", 0)))
                        if loaded_tape is not None
                        else []
                    )
                    ev_idx = 0

                    for i in range(steps):
                        target_t = t0 + i * step_s
                        sleep_for = target_t - time.monotonic()
                        if sleep_for > 0:
                            await asyncio.sleep(sleep_for)
                        now_ms = int((time.monotonic() - t0) * 1000)
                        if not first_audio_ts:
                            first_audio_ts.append(time.monotonic())

                        if loaded_tape is not None:
                            c_off = i * comp_bytes_per_step
                            m_off = i * mic_bytes_per_step
                            comp_chunk = (
                                loaded_tape.companion_pcm[c_off : c_off + comp_bytes_per_step] or default_comp
                            )
                            mic_chunk = (
                                loaded_tape.user_mic_pcm[m_off : m_off + mic_bytes_per_step] or default_mic
                            )
                        else:
                            comp_chunk = default_comp
                            mic_chunk = default_mic

                        await _send(encode_audio_chunk(AudioKind.COMPANION_24K, stream, now_ms, comp_chunk))
                        if loaded_tape is not None or i % 2 == 0:
                            await _send(encode_audio_chunk(AudioKind.USER_MIC_16K, stream, now_ms, mic_chunk))

                        if loaded_tape is not None:
                            while (
                                ev_idx < len(pending_events)
                                and int(pending_events[ev_idx].get("t_ms", 0)) <= now_ms
                            ):
                                ev = pending_events[ev_idx]
                                ev_idx += 1
                                if ev.get("type") == "directive":
                                    await _send(
                                        encode_json_msg(
                                            DirectiveMsg(
                                                t_ms=now_ms,
                                                stream=stream,
                                                act=str(ev["act"]),
                                                position=str(ev["position"]),
                                                framing=str(ev["framing"]),
                                                intensity=float(ev.get("intensity", 0.5)),
                                                clothing=str(ev.get("clothing", "")),
                                                text=str(ev.get("text", "")),
                                            )
                                        )
                                    )
                                elif ev.get("type") == "event":
                                    await _send(
                                        encode_json_msg(
                                            CallEventMsg(
                                                t_ms=now_ms,
                                                stream=stream,
                                                name=ev["name"],
                                            )
                                        )
                                    )
                        else:
                            if i == steps // 3:
                                await _send(
                                    encode_json_msg(
                                        DirectiveMsg(
                                            t_ms=now_ms,
                                            stream=stream,
                                            act="smile",
                                            position="seated",
                                            framing="medium_closeup",
                                            intensity=0.5,
                                            clothing="casual dress",
                                        )
                                    )
                                )
                            if i == (2 * steps) // 3:
                                await _send(
                                    encode_json_msg(
                                        CallEventMsg(
                                            t_ms=now_ms,
                                            stream=stream,
                                            name="user_speaking_start",
                                        )
                                    )
                                )

                    remaining = (t0 + duration_s) - time.monotonic()
                    if remaining > 0:
                        await asyncio.sleep(remaining)
                    end_ms = int((time.monotonic() - t0) * 1000)
                    await _send(encode_json_msg(SessionEndMsg(t_ms=end_ms, stream=stream)))
                    end_sent.set()
                    await asyncio.sleep(0.15)
                    stop_receiving.set()

                async def _receiver() -> None:
                    nonlocal last_seq
                    tokens = FPS_CAP_BURST
                    t_tokens = time.monotonic()
                    while not stop_receiving.is_set():
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=0.2)
                        except TimeoutError:
                            continue
                        except websockets.ConnectionClosed as exc:
                            if end_sent.is_set():
                                break  # the model may close right after session_end
                            raise _closed_fault(exc, len(frame_hashes)) from exc
                        msg = _parse(raw, len(frame_hashes))
                        if isinstance(msg, ModelErrorMsg):
                            raise SessionFault(
                                "model_error",
                                f"artifact runtime error: {msg.code}: {msg.msg}",
                                frames_received=len(frame_hashes),
                            )
                        if not isinstance(msg, FrameReadyMsg):  # a second 'ready'
                            raise SessionFault(
                                "protocol_violation", "duplicate 'ready'", frames_received=len(frame_hashes)
                            )
                        if msg.stream != stream:
                            counters["other_stream"] += 1
                            continue
                        if msg.seq <= last_seq:
                            counters["stale_seq"] += 1
                            continue
                        counters["announced"] += 1
                        last_seq = msg.seq
                        # Harness wall clock ONLY (model pts_ms ignored for timing/scoring)
                        t_recv = time.monotonic()
                        tokens = min(FPS_CAP_BURST, tokens + (t_recv - t_tokens) * cap_rate)
                        t_tokens = t_recv
                        if tokens < 1.0:  # frame flood: drop unread (bounded CPU, RAM and recording)
                            counters["over_cap"] += 1
                            continue
                        tokens -= 1.0
                        try:
                            _, frame_data = ring.read_frame(msg.seq)
                        except SlotOverwrittenError:
                            counters["overwritten"] += 1
                            continue
                        except SlotCorruptError as exc:
                            raise SessionFault(
                                "shm_slot_corrupt", str(exc), frames_received=len(frame_hashes)
                            ) from exc
                        t_recv_ms = (t_recv - t0) * 1000.0
                        if recorder is not None:
                            try:
                                recorder.write_frame(frame_data, t_s=t_recv - t0)
                            except Exception as exc:
                                raise HarnessFault("recorder_failed", f"{type(exc).__name__}: {exc}") from exc
                        fh = sha256_bytes(frame_data)
                        stats.add(frame_data)
                        del frame_data
                        prev_fh = raw_dup_state["prev_fh"]
                        if prev_fh is not None:
                            if fh == prev_fh or stats.last_was_dup:
                                raw_dup_state["dup_count"] += 1
                                if raw_dup_state["freeze_start_ms"] is None:
                                    raw_dup_state["freeze_start_ms"] = raw_dup_state["prev_ms"]
                                freeze_ms = max(0.0, t_recv_ms - float(raw_dup_state["freeze_start_ms"]))
                                key = "opening_ms" if raw_dup_state["opening"] else "max_freeze_ms"
                                raw_dup_state[key] = max(raw_dup_state[key], freeze_ms)
                            else:
                                raw_dup_state["freeze_start_ms"] = None
                                raw_dup_state["opening"] = False
                        raw_dup_state["prev_fh"] = fh
                        raw_dup_state["prev_ms"] = t_recv_ms
                        recv_times_ms.append(t_recv_ms)
                        frame_hashes.append(fh)
                        sec_bucket = max(0, int(t_recv_ms // 1000.0))
                        chunk_buckets[sec_bucket].append(fh)

                deadline_s = duration_s + grace_s
                try:
                    async with asyncio.timeout(deadline_s):
                        async with asyncio.TaskGroup() as tg:
                            tg.create_task(_sender())
                            tg.create_task(_receiver())
                except TimeoutError as exc:
                    raise SessionFault(
                        "session_deadline",
                        f"session exceeded {deadline_s:.1f} s ({duration_s:.1f} s tape + "
                        f"{grace_s:.1f} s grace): model too slow to read the stream or to finish",
                        frames_received=len(frame_hashes),
                    ) from exc
                except BaseExceptionGroup as eg:
                    raise _first_fault(eg) from eg
            except BaseException:
                _abort(ws)  # no graceful close on failure: a peer that stops reading would block it
                raise
            else:
                await _close_bounded(ws)
    except BaseException as exc:
        _log_failure(exc)
        if recorder is not None:
            with contextlib.suppress(Exception):
                recorder.close(end_s=duration_s)
        raise
    try:
        recording_sha = recorder.close(end_s=duration_s) if recorder is not None else None
    except Exception as exc:
        raise HarnessFault("recorder_failed", f"{type(exc).__name__}: {exc}") from exc

    if _collect_frame_hashes is not None:
        _collect_frame_hashes.extend(frame_hashes)

    elapsed_s = max(duration_s, (recv_times_ms[-1] / 1000.0) if recv_times_ms else duration_s)
    frames_count = len(recv_times_ms)
    max_gap_ms = (
        round(max(b - a for a, b in zip(recv_times_ms, recv_times_ms[1:], strict=False)), 2)
        if frames_count >= 2
        else 0.0
    )
    first_frame_ms: float | None = None
    if recv_times_ms and first_audio_ts:
        audio_rel_ms = (first_audio_ts[0] - t0) * 1000.0
        first_frame_ms = round(max(0.0, recv_times_ms[0] - audio_rel_ms), 2)

    frame_stats = stats.result()
    metrics_report = evaluate_session_gates(
        recv_times_ms=recv_times_ms,
        duration_s=elapsed_s,
        first_frame_ms=first_frame_ms,
        frame_stats=frame_stats,
        logger=logger,
        window_id=window_id,
        session_id=session_id,
    )
    over_share = counters["over_cap"] / counters["announced"] if counters["announced"] else 0.0
    cap_gate = GateOutcome(
        name="frame_rate_cap",
        passed=over_share <= FPS_CAP_FAIL_SHARE,
        value=round(over_share, 4),
        threshold=FPS_CAP_FAIL_SHARE,
        reason=(
            f"{counters['over_cap']} of {counters['announced']} announced frames arrived above "
            f"{cap_rate:.0f} fps ({fps_cap_ratio:g} × target) and were dropped"
        ),
    )

    chunk_hashes = [
        sha256_bytes("".join(chunk_buckets[sec]).encode("ascii")) for sec in sorted(chunk_buckets)
    ]
    root = merkle_root(chunk_hashes)

    raw_dup_ratio = (
        round(raw_dup_state["dup_count"] / (frames_count - 1), 4) if frames_count >= 2 else 0.0
    )
    raw_unique_fps = round((frames_count / max(1e-6, elapsed_s)) * (1.0 - raw_dup_ratio), 3)
    raw_opening_s = round(float(raw_dup_state["opening_ms"]) / 1000.0, 3)
    # a first picture that never changed is a freeze of the whole call, not a slow start
    raw_longest_freeze_s = (
        raw_opening_s
        if raw_dup_state["opening"]
        else round(float(raw_dup_state["max_freeze_ms"]) / 1000.0, 3)
    )

    result = SessionResult(
        session_id=session_id,
        window_id=window_id,
        tape_id=tape_id,
        stream=stream,
        artifact_hash=artifact_hash,
        frames_received=frames_count,
        duration_s=round(elapsed_s, 3),
        effective_fps=metrics_report.effective_fps,
        max_gap_ms=max_gap_ms,
        first_frame_ms=first_frame_ms,
        gates=[*metrics_report.gates, cap_gate],
        recording_sha256=recording_sha,
        chunk_merkle_root=root,
        node_info={
            "mode": "local_harness_v1",
            "pixfmt": pixfmt,
            "tape_loaded": loaded_tape is not None,
            "frames_announced": counters["announced"],
            "frames_over_cap": counters["over_cap"],
            "frames_overwritten": counters["overwritten"],
            "frames_stale_seq": counters["stale_seq"],
            "raw_dup_ratio": raw_dup_ratio,
            "raw_unique_fps": raw_unique_fps,
            "raw_longest_freeze_s": raw_longest_freeze_s,
            "raw_opening_still_s": raw_opening_s,
        },
    )

    if logger is not None:
        logger.log(
            "harness",
            "harness.session.completed",
            window_id=window_id,
            session_id=session_id,
            tape_id=tape_id,
            stream=stream,
            artifact_hash=artifact_hash,
            trace_id=trace_id,
            reason="replay session completed",
            inputs={
                "frames_received": frames_count,
                "effective_fps": metrics_report.effective_fps,
                "max_gap_ms": max_gap_ms,
                "merkle_root": root,
            },
        )
    return result


async def run_multistream_replay(
    *,
    socket_path: Path,
    shm_dir: Path,
    tape_dirs: Sequence[Path],
    seed: str = "multistream",
    max_stagger_s: float = 0.25,
    pixfmt: PixelFormat = "RGB24",
    record_dir: Path | None = None,
    window_id: int = 0,
    artifact_hash: str = "sha256:" + "0" * 64,
    logger: ObsLogger | None = None,
    ring_owner: tuple[int, int] | None = None,
) -> tuple[list[SessionResult], float]:
    """Run N concurrent streams with seeded start staggers and cross-stream frame-copy check."""
    if not tape_dirs:
        raise ValueError("tape_dirs must be non-empty")

    per_stream_hashes: list[list[str]] = [[] for _ in tape_dirs]

    async def _one(stream_idx: int, tdir: Path) -> SessionResult:
        if stream_idx > 0 and max_stagger_s > 0:
            h = hashlib.sha256(f"{seed}:{stream_idx}".encode()).digest()[0] / 255.0
            await asyncio.sleep(h * max_stagger_s)
        mp4 = (record_dir / f"stream_{stream_idx}.mp4") if record_dir is not None else None
        return await run_replay_session(
            socket_path=socket_path,
            shm_dir=shm_dir,
            stream=stream_idx,
            pixfmt=pixfmt,
            tape_dir=tdir,
            record_mp4_path=mp4,
            window_id=window_id,
            artifact_hash=artifact_hash,
            logger=logger,
            ring_owner=ring_owner,
            _collect_frame_hashes=per_stream_hashes[stream_idx],
        )

    try:
        async with asyncio.TaskGroup() as tg:
            tasks = [tg.create_task(_one(idx, tdir)) for idx, tdir in enumerate(tape_dirs)]
    except BaseExceptionGroup as eg:  # one failing stream cancels the others; surface a typed fault
        raise _first_fault(eg) from eg
    results = [t.result() for t in tasks]

    # Compute cross-stream frame hash overlap ratio (anti-attack #7)
    overlap_ratio = 0.0
    if len(per_stream_hashes) >= 2:
        total_frames = sum(len(h) for h in per_stream_hashes)
        if total_frames > 0:
            sets = [set(h) for h in per_stream_hashes]
            shared = 0
            for i in range(len(sets)):
                other_union: set[str] = set().union(*(sets[j] for j in range(len(sets)) if j != i))
                shared += sum(1 for fh in per_stream_hashes[i] if fh in other_union)
            overlap_ratio = round(shared / total_frames, 4)
    return results, overlap_ratio


async def _connect_with_retry(
    socket_path: Path, *, timeout_s: float, max_size: int = MAX_MODEL_MESSAGE_BYTES
) -> websockets.ClientConnection:
    deadline = time.monotonic() + timeout_s
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        try:
            return await websockets.unix_connect(
                str(socket_path),
                max_size=max_size,
                max_queue=MAX_MODEL_QUEUE,
                compression=None,
                close_timeout=CLOSE_TIMEOUT_S,
                open_timeout=max(1.0, min(10.0, deadline - time.monotonic())),
            )
        except (OSError, TimeoutError) as exc:
            last_err = exc
            await asyncio.sleep(0.05)
    raise TimeoutError(f"Could not connect to {socket_path} within {timeout_s}s: {last_err}")
