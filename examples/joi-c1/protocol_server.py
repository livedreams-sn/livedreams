#!/usr/bin/env python3
# ruff: noqa: E501
"""LiveCam protocol server of the Joi C1-Avatar test adapter (harness venv side).

Same playout as sim/models/realita-fp8-8x/protocol_server.py (17-frame chunks, 24 fps source shown at 25 fps, jitter
buffer, hold on underrun, bounded catch-up); the engine is engine_worker.py, prompts are Joi's short natural sentences.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import struct
import subprocess
import time
import uuid
from pathlib import Path

import websockets

from livecam.common.schemas import (
    DirectiveMsg,
    FrameReadyMsg,
    ModelErrorMsg,
    ModelReadyMsg,
    SessionEndMsg,
    SessionStartMsg,
)
from livecam.harness.persona_ref import reference_portrait
from livecam.harness.protocol import AudioKind, decode_audio_chunk, encode_json_msg, parse_harness_msg
from livecam.harness.shm import ShmRingBuffer

SOCK = Path(os.environ.get("LIVECAM_SOCKET_PATH", "/root/sim/model.sock"))
SHM = Path(os.environ.get("LIVECAM_SHM_DIR", "/dev/shm"))
ENGINE_SOCK = Path(os.environ.get("ENGINE_SOCK", "/root/sim/ipc/engine.sock"))
PORTRAITS = Path(os.environ.get("PORTRAITS", "/root/sim/portraits"))
FIT_DIR = Path(os.environ.get("FIT_DIR", "/root/sim/rt/portrait_fit"))
STATS_DIR = Path(os.environ.get("STATS_DIR", "/root/sim/out/adapter_stats"))
ENGINE_STATS_DIR = Path(os.environ.get("ENGINE_STATS_DIR", "/root/sim/out/adapter_stats"))
OUT_FPS = float(os.environ.get("OUT_FPS", "25"))
SRC_FPS = 24.0
JITTER_S = float(os.environ.get("JITTER_S", "0.15"))
CHUNK = 17  # frames per model chunk
CATCHUP_SOFT = CHUNK + 34  # > ~0.5 s above the natural one-chunk backlog: play 25 fps content, no duplicates
CATCHUP_HARD = CHUNK + 72  # > ~2 s: drop stale frames down to one chunk of backlog (bounded latency)
READY_DEADLINE_S = float(os.environ.get("READY_DEADLINE_S", "14"))  # the harness waits 15 s for `ready`
LEAD_FRAMES = int(os.environ.get("LEAD_FRAMES", "36"))  # pre-roll frames kept to bridge the model's first live chunk
W, H = 720, 1280  # 9:16 vertical call
FRAME_BYTES = W * H * 3
HDR = struct.Struct("<II")
GRAY = bytes([64]) * FRAME_BYTES


def log(msg: str) -> None:
    print(f"[server {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _male(text: str) -> bool:
    return bool(re.search(r"\b(man|male)\b", text or "", re.I))


# act -> what the person visibly does ({S}he / {p}ossessive / {o}bject pronoun)
ACTS = {
    "run_fingers_through_hair": "{S} slowly runs both hands through {p} hair, lifting it and letting it fall, with a playful smile.",
    "blow_a_kiss": "{S} brings one hand to {p} lips and blows a kiss toward the camera with a warm smile.",
    "sit_on_bed_edge_legs_crossed": "{S} sits down on the edge of the bed, crosses {p} legs and rests {p} hands on {p} knee, facing the camera.",
    "stand_up_beside_bed": "{S} stands up and stands beside the bed facing the camera, {p} whole body in view.",
    "turn_around_slowly_full_circle": "{S} slowly turns around in a full circle on the spot, showing {p} back, and ends facing the camera again.",
    "wave_at_camera": "{S} raises one hand and waves happily at the camera with a bright smile.",
    "laugh_out_loud": "{S} laughs out loud, tipping {p} head back, {p} shoulders shaking.",
    "stretch_arms_overhead": "{S} stretches both arms high above {p} head in a long stretch, arching {p} back.",
    "nod_yes": "{S} nods {p} head up and down clearly several times, saying yes.",
    "shake_head_no": "{S} shakes {p} head from side to side several times, smiling.",
    "thumbs_up": "{S} grins and holds up one hand with the thumb up toward the camera.",
    "clap_hands": "{S} claps {p} hands together in front of {p} chest several times, smiling.",
    "touch_nose_with_finger": "{S} raises one hand and touches the tip of {p} nose with {p} index finger.",
    "hold_up_three_fingers": "{S} raises one hand and holds up exactly three fingers toward the camera.",
    "peace_sign": "{S} raises one hand next to {p} face in a peace sign with two fingers and smiles.",
    "hands_on_head": "{S} raises both arms and places both hands on top of {p} head.",
    "point_at_camera": "{S} stretches out one arm and points one finger straight at the camera.",
    "wink_at_camera": "{S} winks one eye clearly at the camera with a playful smile.",
    "shrug_shoulders": "{S} shrugs both shoulders high with {p} palms turned up.",
    "raise_one_arm_high": "{S} raises one arm straight up above {p} head and holds it there.",
    "tilt_head_and_smile": "{S} tilts {p} head to one side with a wide smile.",
    "hand_on_heart": "{S} places one hand flat over {p} heart.",
    "look_up_then_back": "{S} looks up at the ceiling, then looks back at the camera.",
}
HOLD_POSES = {"sit_on_bed_edge_legs_crossed", "stand_up_beside_bed"}
ACT_HOLD_S = float(os.environ.get("ACT_HOLD_S", "7"))  # then back to plain talking


def _fmt(t: str, male: bool) -> str:
    return t.format(S="He" if male else "She", p="his" if male else "her", o="him" if male else "her")


def persona_prompt(p) -> str:
    who = "man" if _male(p.body_description) else "woman"
    cloth = f" wearing {p.clothing}" if p.clothing else ""
    return f"A {who}{cloth} on a video call. " + talk_motion(who == "man")


def talk_motion(male: bool) -> str:
    return _fmt("{S} looks into the camera and talks in a warm, friendly way with natural small movements of {p} head and hands.", male)


def directive_motion(d: DirectiveMsg, male: bool) -> str:
    t = ACTS.get(d.act)
    if t is None:
        t = "{S} does this: " + d.act.replace("_", " ") + "."
    return _fmt(t + " {S} keeps talking to the camera.", male)


async def engine_container_running() -> bool:
    try:
        os.kill(int(os.environ["ENGINE_PID"]), 0)
    except (KeyError, ValueError):
        return True
    except ProcessLookupError:
        return False
    return True


class Engine:
    """Single persistent connection to the engine's rank 0."""

    def __init__(self) -> None:
        self.reader: asyncio.StreamReader | None = None
        self.writer: asyncio.StreamWriter | None = None
        self.wlock = asyncio.Lock()
        self.sessions: dict[str, Session] = {}
        self.busy = asyncio.Lock()  # one session at a time on the GPU group

    async def connect(self, timeout_s: float) -> None:
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                self.reader, self.writer = await asyncio.open_unix_connection(str(ENGINE_SOCK), limit=64 << 20)
                break
            except (FileNotFoundError, ConnectionRefusedError):
                if time.monotonic() > deadline:
                    raise
                if not await engine_container_running():
                    # the engine died during load/warm-up: exit so serve.sh ends and the evaluator sees a dead
                    # adapter now, not after its 40-min warm-up timeout
                    raise SystemExit("engine container exited before it accepted connections") from None
                await asyncio.sleep(2)
        jl, pl = HDR.unpack(await self.reader.readexactly(HDR.size))
        hello = json.loads(await self.reader.readexactly(jl))
        if pl:
            await self.reader.readexactly(pl)
        log(f"engine connected: {hello}")
        asyncio.create_task(self._read_loop())

    async def send(self, hdr: dict, payload: bytes = b"") -> None:
        assert self.writer is not None
        data = json.dumps(hdr).encode()
        async with self.wlock:
            self.writer.write(HDR.pack(len(data), len(payload)) + data + payload)
            await self.writer.drain()

    async def _read_loop(self) -> None:
        assert self.reader is not None
        try:
            while True:
                jl, pl = HDR.unpack(await self.reader.readexactly(HDR.size))
                hdr = json.loads(await self.reader.readexactly(jl))
                payload = await self.reader.readexactly(pl) if pl else b""
                now = time.monotonic()
                s = self.sessions.get(hdr.get("sid", ""))
                op = hdr.get("op")
                if s is None:
                    continue
                if op == "frames":
                    n0, cnt = int(hdr["start"]), int(hdr["count"])
                    for k in range(cnt):
                        s.frames[n0 + k] = payload[k * FRAME_BYTES : (k + 1) * FRAME_BYTES]
                        s.arrival[n0 + k] = now
                    s.max_avail = max(s.max_avail, n0 + cnt - 1)
                    s.chunk_arrivals.append({"start": n0, "count": cnt, "t": now})
                elif op == "session_started":
                    s.t_engine_started = now
                    s.base_audio_s = hdr["audio_base_samples"] / 24000
                    s.first_frame = max(0, int(hdr["preroll_frames"]) - LEAD_FRAMES)
                    s.prepared.set()
                    log(f"session {s.sid}: persona prepared in {hdr.get('prepare_s')} s, {hdr['preroll_frames']} frames ahead")
                elif op == "audio_skipped":
                    s.base_audio_s = hdr["audio_base_samples"] / 24000
                    log(f"session {s.sid}: call started before the model was ready, audio base now {s.base_audio_s:.1f} s")
                elif op == "session_done":
                    s.engine_stats = hdr.get("stats")
                    s.engine_done.set()
                elif op == "error":
                    s.errors.append(hdr.get("msg"))
        except (asyncio.IncompleteReadError, ConnectionError) as exc:
            log(f"engine connection lost: {exc!r}")
            for s in self.sessions.values():
                s.errors.append("engine connection lost")
                s.engine_done.set()


class Session:
    def __init__(self, sid: str, persona_id: str) -> None:
        self.sid = sid
        self.persona_id = persona_id
        self.frames: dict[int, bytes] = {}
        self.arrival: dict[int, float] = {}
        self.max_avail = -1
        self.chunk_arrivals: list[dict] = []
        self.audio_arrivals: list[float] = []  # arrival time of each 100 ms companion chunk
        self.t_session_start = time.monotonic()
        self.t_engine_started: float | None = None
        self.base_audio_s = 0.0
        self.first_frame = 0  # first generated frame that is shown
        self.prepared = asyncio.Event()
        self.engine_stats: dict | None = None
        self.engine_done = asyncio.Event()
        self.errors: list[str] = []
        self.motions: list[dict] = []
        self.ticks: list[tuple[float, int, str]] = []  # (t, frame index or -1, category)
        self.shown_new: dict[int, float] = {}
        self.skipped = 0


ENGINE = Engine()


def load_hold_frame(image: Path | None) -> bytes:
    """The portrait of session_start as the first picture (shown until the first generated frame)."""
    if image is None:
        return GRAY
    cmd = ["ffmpeg", "-v", "error", "-i", str(image), "-vf", f"scale={W}:{H}", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=False).stdout
    return raw if len(raw) == W * H * 3 else GRAY


async def handle(ws) -> None:  # noqa: C901
    ring: ShmRingBuffer | None = None
    stop = asyncio.Event()
    prod: asyncio.Task | None = None
    sess: Session | None = None
    stream = 0
    acquired = False
    male = False
    image: Path | None = None
    back: asyncio.Task | None = None

    async def talk_again(delay: float) -> None:
        await asyncio.sleep(delay)
        if sess is not None:
            text = talk_motion(male)
            sess.motions.append({"t": time.monotonic(), "kind": "talk", "text": text})
            await ENGINE.send({"op": "motion", "sid": sess.sid, "text": text})

    async def produce() -> None:
        assert ring is not None and sess is not None
        hold = load_hold_frame(image)
        last_frame, last_n = hold, -1
        play_t0: float | None = None
        resync = False
        seq = 0
        t0 = time.monotonic()
        while not stop.is_set():
            now = time.monotonic()
            cat = "startup"
            if sess.t_engine_started is not None and sess.audio_arrivals and sess.max_avail >= sess.first_frame:
                if play_t0 is None:
                    # the pre-roll plays from the first moment of the call; live chunks continue it without a break
                    play_t0 = max(sess.audio_arrivals[0], sess.t_engine_started) + JITTER_S - sess.first_frame / SRC_FPS
                    for k in range(sess.first_frame):
                        sess.frames.pop(k, None)
                    last_n = sess.first_frame - 1
                desired = int((now - play_t0) * SRC_FPS) if now >= play_t0 else -1
                backlog = sess.max_avail - last_n  # generated frames received but not shown yet
                if last_n >= 0 and backlog > CATCHUP_HARD:
                    # far behind the newest frames (engine caught up after a stall): drop stale frames, keep 1 chunk
                    skip_to = sess.max_avail - CHUNK
                    for k in range(last_n + 1, skip_to):
                        sess.frames.pop(k, None)
                    sess.skipped += max(0, skip_to - last_n - 1)
                    last_n = skip_to - 1
                    desired = last_n + 1
                elif last_n >= 0 and backlog > CATCHUP_SOFT and desired <= last_n:
                    desired = last_n + 1  # catch-up: 25 fps content playback, no rate-conversion duplicate
                if desired < 0:
                    cat = "startup" if not sess.shown_new else "rate_dup"
                elif desired <= last_n:
                    cat = "rate_dup"
                else:
                    nxt = last_n + 1
                    fr = sess.frames.pop(nxt, None)
                    if fr is not None:
                        last_frame, last_n, cat = fr, nxt, "new"
                        sess.shown_new[nxt] = now
                        sched = int((now - play_t0) * SRC_FPS)
                        if resync or sched < nxt:  # resumed after an underrun, or catch-up: the schedule restarts here
                            play_t0 = now - nxt / SRC_FPS
                            resync = False
                    else:
                        cat = "underrun"
                        resync = True
            ring.write_frame(seq, last_frame)
            await ws.send(encode_json_msg(FrameReadyMsg(stream=stream, seq=seq, pts_ms=int((now - t0) * 1000))))
            sess.ticks.append((now, last_n, cat))
            seq += 1
            delay = t0 + seq / OUT_FPS - time.monotonic()
            if delay > 0:
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(stop.wait(), timeout=delay)

    try:
        async for m in ws:
            if isinstance(m, bytes):
                kind, _stream, _t_ms, pcm = decode_audio_chunk(m)
                if sess is not None and kind == AudioKind.COMPANION_24K:
                    sess.audio_arrivals.append(time.monotonic())
                    await ENGINE.send({"op": "audio", "sid": sess.sid}, pcm)
                continue
            msg = parse_harness_msg(m)
            if isinstance(msg, SessionStartMsg):
                stream = msg.stream
                male = _male(msg.persona.body_description)
                image = reference_portrait(msg.persona, cache_dir=PORTRAITS / "refs", fallback_dir=PORTRAITS)
                ring = ShmRingBuffer.attach(SHM, msg.stream)
                sess = Session(uuid.uuid4().hex[:12], msg.persona.persona_id)
                ENGINE.sessions[sess.sid] = sess
                t_start = time.monotonic()
                if ENGINE.busy.locked():
                    log("WARNING: engine busy with another session; this session waits (holds) until it is free")
                await ENGINE.busy.acquire()
                acquired = True
                await ENGINE.send({"op": "start", "sid": sess.sid, "prompt": persona_prompt(msg.persona), "image": str(image)})
                log(f"session {sess.sid} start persona={msg.persona.persona_id} stream={stream}")
                with contextlib.suppress(TimeoutError):  # past the deadline the portrait bridges the rest
                    await asyncio.wait_for(sess.prepared.wait(), timeout=max(0.1, t_start + READY_DEADLINE_S - time.monotonic()))
                await ws.send(encode_json_msg(ModelReadyMsg(stream=msg.stream, width=ring.width, height=ring.height, pixfmt=ring.pixfmt)))
                prod = asyncio.create_task(produce())
            elif isinstance(msg, DirectiveMsg) and sess is not None:
                text = directive_motion(msg, male)
                sess.motions.append({"t": time.monotonic(), "kind": "directive", "act": msg.act, "text": text})
                await ENGINE.send({"op": "motion", "sid": sess.sid, "text": text})
                if back is not None:
                    back.cancel()
                back = asyncio.create_task(talk_again(ACT_HOLD_S)) if msg.act not in HOLD_POSES else None
            elif isinstance(msg, SessionEndMsg):
                break
    except websockets.ConnectionClosed:
        pass
    except Exception as exc:  # noqa: BLE001
        log(f"session error: {exc!r}")
        with contextlib.suppress(Exception):
            await ws.send(encode_json_msg(ModelErrorMsg(stream=stream, code="internal", msg=str(exc)[:300])))
    finally:
        stop.set()
        if back is not None:
            back.cancel()
        if prod is not None:
            with contextlib.suppress(Exception):
                await prod
        if sess is not None:
            with contextlib.suppress(Exception):
                await ENGINE.send({"op": "end", "sid": sess.sid})
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(sess.engine_done.wait(), timeout=60)
            if acquired:
                ENGINE.busy.release()
            with contextlib.suppress(Exception):
                write_stats(sess)
            ENGINE.sessions.pop(sess.sid, None)
        if ring is not None:
            ring.close(unlink=False)


def _pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))], 4)


def write_stats(s: Session) -> None:
    STATS_DIR.mkdir(parents=True, exist_ok=True)
    cats: dict[str, int] = {}
    for _, _, c in s.ticks:
        cats[c] = cats.get(c, 0) + 1
    t_audio0 = s.audio_arrivals[0] if s.audio_arrivals else s.t_session_start
    # Latency of each generated frame n: shown time minus the arrival time of the 100 ms audio chunk
    # that contains its content time n/24 s (frame 0 = audio time 0).
    lat = []
    for n, t_shown in sorted(s.shown_new.items()):
        i = int((s.base_audio_s + n / SRC_FPS) / 0.1)
        if 0 <= i < len(s.audio_arrivals) and s.base_audio_s + n / SRC_FPS >= 0:
            lat.append(t_shown - s.audio_arrivals[i])
    chunk_lat = []
    for ch in s.chunk_arrivals:
        n = ch["start"]
        i = int((s.base_audio_s + n / SRC_FPS) / 0.1)
        if n in s.shown_new and 0 <= i < len(s.audio_arrivals) and s.base_audio_s + n / SRC_FPS >= 0:
            chunk_lat.append({"start": n, "arrive_s": round(ch["t"] - t_audio0, 3),
                              "audio_rx_to_first_shown_s": round(s.shown_new[n] - s.audio_arrivals[i], 3)})
    gaps = [b["t"] - a["t"] for a, b in zip(s.chunk_arrivals, s.chunk_arrivals[1:], strict=False)]
    total = len(s.ticks)
    first_gen = min(s.shown_new.values()) if s.shown_new else None
    out = {
        "sid": s.sid, "persona_id": s.persona_id, "audio_skipped_s": s.base_audio_s,
        "frames_emitted": total, "frames_newly_generated_shown": len(s.shown_new),
        "frames_generated_received": (s.max_avail + 1) if s.max_avail >= 0 else 0,
        "hold_frames": total - len(s.shown_new), "tick_categories": cats,
        "hold_ratio": round((total - len(s.shown_new)) / total, 4) if total else None,
        "underrun_ratio": round(cats.get("underrun", 0) / total, 4) if total else None,
        "first_generated_frame_shown_after_first_audio_s": round(first_gen - t_audio0, 3) if first_gen else None,
        "frame_latency_s": {"p50": _pct(lat, 0.5), "p95": _pct(lat, 0.95), "max": _pct(lat, 1.0), "n": len(lat)},
        "chunk_latency": chunk_lat,
        "chunk_arrival_period_s_mean": round(sum(gaps) / len(gaps), 4) if gaps else None,
        "chunk_arrival_gap_s_max": round(max(gaps), 4) if gaps else None,
        "out_fps": OUT_FPS, "src_fps": SRC_FPS, "jitter_buffer_s": JITTER_S, "frames_dropped_catchup": s.skipped,
        "catchup_soft_frames": CATCHUP_SOFT, "catchup_hard_frames": CATCHUP_HARD,
        "audio_chunks_received": len(s.audio_arrivals),
        "motions": [{**m, "t": round(m["t"] - t_audio0, 3)} for m in s.motions],
        "errors": s.errors,
        "engine": s.engine_stats,
        "ticks": [[round(t - t_audio0, 4), n, c] for t, n, c in s.ticks],
    }
    path = STATS_DIR / f"{time.strftime('%H%M%S')}_{s.persona_id}_{s.sid}.json"
    path.write_text(json.dumps(out, indent=1))
    log(f"session {s.sid}: emitted {total}, new {len(s.shown_new)}, cats {cats}, latency p50 {out['frame_latency_s']['p50']} -> {path.name}")


async def main() -> None:
    await ENGINE.connect(timeout_s=float(os.environ.get("ENGINE_CONNECT_TIMEOUT_S", "3600")))
    STATS_DIR.mkdir(parents=True, exist_ok=True)
    if ENGINE_STATS_DIR != STATS_DIR:  # engine warm-up stats live on the container-visible disk
        for f in ENGINE_STATS_DIR.glob("engine_*.json"):
            (STATS_DIR / f.name).write_bytes(f.read_bytes())
    SOCK.parent.mkdir(parents=True, exist_ok=True)
    SOCK.unlink(missing_ok=True)
    async with websockets.unix_serve(handle, path=str(SOCK), max_size=None):
        log(f"LiveCam socket up at {SOCK}")
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
