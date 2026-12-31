#!/usr/bin/env python3
"""Joi C1-Avatar engine for the LiveCam test adapter (own CPython 3.11 venv, one GPU).

Uses the project's real-time session loop unchanged (scripts/realtime_ws.py: run_gpu_realtime_session); only its MP4
muxer is replaced by a sink that hands raw RGB frames to protocol_server.py over ENGINE_SOCK.
Wire format: <u32 json length><u32 payload length><json><payload>.
  in : start{sid,prompt,image} audio{sid}+pcm16@24k motion{sid,text} end{sid}
  out: hello, session_started{sid,...}, frames{sid,start,count}+720x1280 RGB24, session_done{sid,stats}, error{sid,msg}
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import queue
import struct
import sys
import threading
import time
from pathlib import Path

SRC = Path(os.environ["JOI_SRC"])
sys.path.insert(0, str(SRC / "scripts"))
sys.path.insert(0, str(SRC))
os.chdir(SRC)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import realtime_ws as rt  # noqa: E402
import torch  # noqa: E402
from avatar.h3.pcm_stream import PCMFormat  # noqa: E402

logging.basicConfig(level=logging.INFO, format="[engine %(asctime)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("engine")
PROFILE = os.environ.get("PROFILE", "sr528")
ENGINE_SOCK = os.environ["ENGINE_SOCK"]
STATS = Path(os.environ.get("ENGINE_STATS_DIR", "/tmp"))
WARM_DIR = Path(os.environ["WARM_DIR"])
W, H, SR = 720, 1280, 24000
PREROLL_CHUNKS = int(os.environ.get("PREROLL_CHUNKS", "3"))
LOOKAHEAD = 19 * 600 + 120  # audio needed past a chunk: 6 tokens of lookahead + 13 of convolution context, 25 ms each
HDR = struct.Struct("<II")
CUR: Live | None = None


class Sink:
    """Stands in for realtime_ws.RealtimeMuxer."""

    def __init__(self, width, height, audio_rate=24000, audio_channels=1, *, codec=None):
        self.width, self.height, self.audio_rate, self.audio_channels = width, height, audio_rate, audio_channels
        self.frames = self.samples = 0
        self.audio = torch.empty(audio_channels, 0)
        self.mime_type, self.init_segment = "video/raw", b""

    def feed_pcm(self, pcm):
        self.samples += pcm.shape[-1]

    def encode_batch(self, rgb):
        CUR.on_frames(self.frames, rgb)
        self.frames += len(rgb)
        return []

    def finish(self):
        return []

    def _close_current(self, *, drop):
        return b""


rt.RealtimeMuxer = Sink


class HybridEncoder:
    """The project's prompt encoder with the first pass of a new portrait on the GPU.

    The ~1000 image tokens take 10-30 s on the CPU, longer than a call may take to start. PromptEncoder already
    supports a GPU prefill (one layer at a time); its keys and values are handed to the CPU encoder, which then
    encodes the short live prompts without touching the GPU, as in the stock service."""

    def __init__(self, cpu):
        from avatar.conditioning_cache import default_cache
        from elite44l.qwen_cpu import QwenStreamEncoder

        self.cpu = cpu
        self.gpu = QwenStreamEncoder(device="cuda", feature_cache=default_cache(), cpu_config=cpu.cpu)
        self.gpu.policy = cpu.policy
        self.portrait = None
        self.last_source = "miss"

    def warm(self):
        self.cpu.preload()
        if self.cpu.resident:  # page-locked weights: the GPU pass reads them at PCIe speed
            t = time.monotonic()
            with torch.inference_mode(False), torch.no_grad():
                for layer in self.cpu.layers:
                    self._page_lock(layer)
            log.info("text encoder weights page-locked in %.0f s", time.monotonic() - t)
            self.gpu._active_layer = self._from_resident
        self.gpu.preload()

    @staticmethod
    def _page_lock(layer):
        w, joined = getattr(layer, "prompt_weights", None), {}
        if w is not None:  # the projections are views of the joined tensors: keep one page-locked copy
            for name in ("qkv", "gate_up"):
                object.__setattr__(w, name, getattr(w, name).pin_memory())
            a, m = layer.self_attn, layer.mlp
            joined = {**dict(zip((a.q_proj, a.k_proj, a.v_proj), w.qkv.split(w.qkv_sizes, dim=0), strict=True)),
                      **dict(zip((m.gate_proj, m.up_proj), w.gate_up.chunk(2, dim=0), strict=True))}
        for module in layer.modules():
            for name, value in list(module._parameters.items()):
                if value is not None:
                    data = joined[module] if module in joined else value.detach().pin_memory()
                    module._parameters[name] = torch.nn.Parameter(data, requires_grad=False)

    def _from_resident(self, index):
        layer = self.gpu.layer
        state = {k: v.to("cuda", non_blocking=True) for k, v in self.cpu.layers[index].state_dict().items()}
        layer.load_state_dict(state, strict=True, assign=True)
        return layer

    def encode(self, prompt, images, labels=None, *, cancel=None):
        images = list(images)
        key = hash(b"".join(i.tobytes() for i in images))
        if key != self.portrait:
            out = self.gpu.encode(prompt, images, labels, cancel=cancel)
            if self.gpu._prefix is not None:
                self.cpu._prefix_key, self.cpu._prefix = self.gpu._prefix_key, self.gpu._prefix
            if self.gpu.vision is not None:
                self.gpu.vision.to("cpu")
            self.gpu.layer = self.gpu._empty_layer()
            torch.cuda.empty_cache()
            self.last_source = self.gpu.last_source
            self.portrait = key
            return out
        out = self.cpu.encode(prompt, images, labels, cancel=cancel)
        self.last_source = self.cpu.last_source
        return out


class PromptService:
    """The members of serve_turbo.Service that the session loop uses, with the hybrid encoder."""

    def __init__(self):
        from serve_turbo import Service

        self._s = Service(STATS, "04", 1, PROFILE, "cpu", STATS / "prep")
        self._enc = None

    def _get_prompt_encoder(self):
        if self._enc is None:
            self._enc = HybridEncoder(self._s._get_prompt_encoder())
        return self._enc

    def _preload_prompt(self):
        self._get_prompt_encoder().warm()

    def __getattr__(self, name):
        return getattr(self._s, name)


class Live:
    def __init__(self, sid: str, prompt: str, image: bytes, out):
        self.sid, self.prompt, self.image, self.out = sid, prompt, image, out
        self.t0 = time.monotonic()
        self.q: queue.Queue = queue.Queue()
        self.stop = threading.Event()
        self.events: list[dict] = []
        self.chunks: list[tuple[int, int, float]] = []
        self.outbox: queue.Queue = queue.Queue()
        self.base_samples: int | None = None  # companion samples skipped before the model was ready
        self.received = 0
        self.sess = None
        self.pending_motion: str | None = None
        self.frames_out = 0
        self.error = None

    # -- callbacks from the generation loop ---------------------------------------------------------
    def on_event(self, ev: dict):
        kind = ev.get("type")
        if kind == "input.credit":
            return
        self.events.append({"t": round(time.monotonic() - self.t0, 3), "type": kind,
                            **{k: ev[k] for k in ("event_id", "chunk_index", "effective_at_s", "message") if k in ev}})
        if kind == "input.ready":
            self.ready.set()

    def on_frames(self, start: int, rgb: np.ndarray):
        self.outbox.put((start, rgb))  # resizing and sending must not hold up the GPU loop

    def _send_frames(self):
        while (item := self.outbox.get()) is not None:
            self._send(*item)

    def _send(self, start: int, rgb: np.ndarray):
        if rgb.shape[1:3] != (H, W):
            rgb = np.stack([cv2.resize(f, (W, H), interpolation=cv2.INTER_CUBIC) for f in rgb])
        self.chunks.append((start, len(rgb), round(time.monotonic() - self.t0, 3)))
        self.frames_out = start + len(rgb)
        self.out({"op": "frames", "sid": self.sid, "start": start, "count": len(rgb)}, rgb.tobytes())

    # -- audio: a feeder thread moves companion PCM into the rolling buffer as credit allows ---------
    def feed(self, realtime: bool):
        self.ready.wait()
        # Pre-roll: a little silence before the call, so that graph capture and the first chunks are done when the
        # call starts and the persona is already moving in its first second.
        pos = PREROLL_CHUNKS * 17 * 1000 + LOOKAHEAD
        self.sess.pcm.append(0, bytes(pos * 2))
        self.sess.pcm_wake.set()
        want, t, seen = PREROLL_CHUNKS * 17 - 8, time.monotonic(), 0
        while self.frames_out < want and not self.stop.is_set() and time.monotonic() - t < 60:
            if self.frames_out > seen:
                seen, last = self.frames_out, time.monotonic()
            elif seen >= (PREROLL_CHUNKS - 1) * 16 and time.monotonic() - last > 0.5:
                break  # the upscaler keeps a few frames back
            time.sleep(0.01)
        self.out({"op": "session_started", "sid": self.sid, "audio_base_samples": -pos, "preroll_frames": self.frames_out,
                  "prepare_s": round(time.monotonic() - self.t0, 3)})
        self.base_samples = -pos
        live = False
        buf = bytearray()
        while not self.stop.is_set():
            try:
                item = self.q.get(timeout=0.05)
            except queue.Empty:
                item = b""
            if item is None:
                break
            if not live and item:
                live = True
                late = [item]  # speech that arrived while the persona was being prepared is not replayed
                while realtime:
                    try:
                        nxt = self.q.get_nowait()
                    except queue.Empty:
                        break
                    if nxt is None:
                        self.q.put(None)
                        break
                    late.append(nxt)
                keep = b"".join(late[-1:]) if realtime else b"".join(late)
                skipped = sum(map(len, late)) // 2 - len(keep) // 2
                if skipped:
                    self.base_samples += skipped
                    self.out({"op": "audio_skipped", "sid": self.sid, "audio_base_samples": self.base_samples})
                item = keep
            buf += item
            while len(buf) >= 2 and not self.stop.is_set():
                room = self.sess.pcm.allowed_until_sample - pos
                n = min(room, len(buf) // 2, SR // 10)
                if n <= 0:
                    break
                self.sess.pcm.append(pos, bytes(buf[: n * 2]))
                del buf[: n * 2]
                pos += n
                self.sess.pcm_wake.set()
        while buf and not self.stop.is_set():  # end of input: flush what is left, then close the stream
            n = min(self.sess.pcm.allowed_until_sample - pos, len(buf) // 2, SR // 10)
            if n > 0:
                self.sess.pcm.append(pos, bytes(buf[: n * 2]))
                del buf[: n * 2]
                pos += n
                self.sess.pcm_wake.set()
            else:
                time.sleep(0.02)
        if not self.stop.is_set():
            self.sess.pcm.end(pos)
            self.sess.pcm_wake.set()

    def run(self, service, runtime, *, realtime: bool):
        global CUR
        CUR = self
        self.ready = threading.Event()
        self.sess = rt._RealtimeSession(
            self.sid, image_bytes=self.image, prompt=self.prompt, pcm_format=PCMFormat(SR, 1, "s16le"), profile=PROFILE,
            window_s=rt.DEFAULT_WINDOW_S, supports_splice=False, splice_interp_frames=0, loop=None,
            emit_event=self.on_event, emit_media=lambda *a: None)
        self.sess.flow.drain()  # output is paced by the protocol server, not by a browser player
        if self.pending_motion:
            self.sess.prompts.submit("m0", self.pending_motion, live=True)
        feeder = threading.Thread(target=self._feed_safe, args=(realtime,), daemon=True)
        feeder.start()
        sender = threading.Thread(target=self._send_frames, daemon=True)
        sender.start()
        try:
            rt.run_gpu_realtime_session(self.sess, service, runtime)
        except Exception as exc:  # noqa: BLE001
            log.exception("session %s failed", self.sid)
            self.error = f"{type(exc).__name__}: {exc}"[:300]
            self.out({"op": "error", "sid": self.sid, "msg": self.error})
        self.outbox.put(None)
        sender.join(timeout=20)
        self.stop.set()
        self.ready.set()
        self.sess.request_stop()
        feeder.join(timeout=5)
        st = self.stats()
        (STATS / f"engine_{self.sid}.json").write_text(json.dumps(st))
        self.out({"op": "session_done", "sid": self.sid, "stats": st})

    def _feed_safe(self, realtime):
        try:
            self.feed(realtime)
        except Exception:  # noqa: BLE001
            log.exception("feeder")
            self.sess.request_stop()

    def stats(self) -> dict:
        c = self.chunks
        steady = None
        if len(c) > 8:
            steady = round(sum(x[1] for x in c[5:]) / (c[-1][2] - c[4][2]), 2)
        gaps = [round(b[2] - a[2], 3) for a, b in zip(c, c[1:], strict=False)]
        return {"sid": self.sid, "frames": sum(x[1] for x in c), "steady_fps": steady, "first_frame_s": c[0][2] if c else None,
                "audio_base_samples": self.base_samples, "gap_max_s": max(gaps) if gaps else None,
                "vram_peak_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2), "events": self.events,
                "chunks": c, "error": self.error}


def warm(service, runtime):
    """Fictional warm-up persona and speech prepared by setup.sh: loads weights, builds kernels, measures the speed."""
    img = (WARM_DIR / "warm.png").read_bytes()
    pcm = (WARM_DIR / "warm.pcm").read_bytes()
    out = lambda hdr, payload=b"": None  # noqa: E731
    for i, prompt in enumerate((
        "The person looks at the camera and talks in a friendly way with natural small movements.",
        "The person looks at the camera and listens with a soft smile.",
    )):
        s = Live(f"warm{i}", prompt, img, out)
        s.q.put(pcm)
        s.received = len(pcm) // 2
        s.q.put(None)
        if i == 1:
            threading.Timer(6.0, lambda s=s: s.sess and s.sess.prompts.submit(
                "wm", "The person raises one hand and waves at the camera.", live=True)).start()
        s.run(service, runtime, realtime=False)
        st = s.stats()
        log.info("warm-up %d: %s", i, json.dumps({k: v for k, v in st.items() if k != "chunks"}))
        if st["error"]:
            raise SystemExit("warm-up failed")


async def main():
    service, runtime = PromptService(), rt.RealtimeRuntime(PROFILE)
    t = time.monotonic()
    pre = service._prompt_worker().submit(service._preload_prompt)
    loop = asyncio.get_running_loop()
    from concurrent.futures import ThreadPoolExecutor

    gpu = ThreadPoolExecutor(1, thread_name_prefix="gpu")  # CUDA graphs and kernels stay on one thread
    await loop.run_in_executor(gpu, lambda: runtime.ensure_loaded(PROFILE))
    log.info("weights on the GPU after %.0f s", time.monotonic() - t)
    await loop.run_in_executor(None, pre.result)
    log.info("text encoder ready after %.0f s: %s", time.monotonic() - t, service._qwen_cpu_plan())
    await loop.run_in_executor(gpu, lambda: warm(service, runtime))

    async def client(reader, writer):
        def out(hdr, payload=b""):
            data = json.dumps(hdr).encode()
            loop.call_soon_threadsafe(writer.write, HDR.pack(len(data), len(payload)) + data + payload)

        out({"op": "hello", "profile": PROFILE, "gpu": torch.cuda.get_device_name(0)})
        live: dict[str, Live] = {}
        n = 0
        try:
            while True:
                jl, pl = HDR.unpack(await reader.readexactly(HDR.size))
                hdr = json.loads(await reader.readexactly(jl))
                payload = await reader.readexactly(pl) if pl else b""
                op, sid = hdr["op"], hdr["sid"]
                if op == "start":
                    s = live[sid] = Live(sid, hdr["prompt"], Path(hdr["image"]).read_bytes(), out)
                    loop.run_in_executor(gpu, lambda s=s: s.run(service, runtime, realtime=True))
                    continue
                s = live.get(sid)
                if s is None:
                    continue
                if op == "audio":
                    s.received += len(payload) // 2
                    s.q.put(payload)
                elif op == "motion":
                    n += 1
                    if s.sess is None:
                        s.pending_motion = hdr["text"]
                    else:
                        s.events.append({"t": round(time.monotonic() - s.t0, 3), "type": "motion", "event_id": f"m{n}"})
                        s.sess.prompts.submit(f"m{n}", hdr["text"], live=True)
                elif op == "end":
                    s.stop.set()
                    if s.sess is not None:
                        s.sess.request_stop()
                    live.pop(sid, None)
        except (asyncio.IncompleteReadError, ConnectionError):
            for s in live.values():
                s.stop.set()
                if s.sess is not None:
                    s.sess.request_stop()

    Path(ENGINE_SOCK).unlink(missing_ok=True)
    srv = await asyncio.start_unix_server(client, path=ENGINE_SOCK, limit=64 << 20)
    log.info("engine ready on %s", ENGINE_SOCK)
    async with srv:
        await srv.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())
