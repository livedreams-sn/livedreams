# Joi C1-Avatar (Tencent) as a LiveCam adapter

One RTX 5090 (`recavsr720`, 720x1280) or one RTX 4090 (`sr528`, 528x960 resized to 720x1280). `profile.conf` picks the
profile; for the 4090 set `PROFILE=sr528` and `gpu_type` "RTX 4090" in `model.json`.

- Code and weights are pinned: Tencent/Joi-C1-Avatar at `cf860e43`, weights at `2602f281` (about 80 GB on disk).
- The text encoder (Qwen3-VL-32B) runs on the CPU and needs about 55 GB of RAM, hence `min_ram_gb`: 100. A live request
  takes 1.4-2 s on a CPU with AVX512-BF16 (Zen 4 and newer, 4th gen Xeon and newer), hence `cpu_flags`; on Zen 2 one
  request took up to 52 s and half of the calls did not start.
- `engine_worker.py` (Python 3.11) runs the model; `protocol_server.py` speaks our protocol: it answers `ready` only when
  the persona is prepared and sends frames from its own thread.
- All data is in `$SIM/data`: serve.sh runs as another user than setup.sh and can write only there.
- **As it is, it does not pass.** In our test it did most of the requests in real time, but the lips stay open on p, b, m
  (every call failed `lip_closure`), it hardly blinks and the eyes are grainy. Use it as a starting point, not as an entry.
- Tested on ordinary calls only (talk, gestures, poses, dressed). How it handles explicit requests is not known.
- Before you commit your own: add `hotkey` to `model.json`.
