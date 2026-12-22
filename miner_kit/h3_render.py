#!/usr/bin/env python3
"""Offline MiniMax H3 renderer with lips driven by a given voice (runs next to ComfyUI v0.36 on a GPU).

Not a live model: one clip takes about a minute, far from real time. Use it for training or test footage. The
recipe and what we measured with it: docs/miners/README.md.

  python main.py --output-directory /workspace/out          # ComfyUI, in its own folder
  python h3_render.py --jobs jobs.json                      # resumable: clips already in --out are skipped

A job is a JSON object:
  id, prompt, width, height, length (24 fps frames, 17k + 5), seed, steps
  refs         image names in ComfyUI/input, `<Picture 1>`, `<Picture 2>` ... in the prompt
  voice        WAV in ComfyUI/input anchored on the audio stream (MiniMaxH3AddGuide)
  voice_ref    WAV given as the reference `<Audio 1>`; name the same file in both: lips follow best that way
  prev         id of an earlier job: its last 22 frames are anchored at frame 0, so motion continues
  lora, sage   optional LoRA file (strength 1) and SageAttention mode ("auto")
Writes <out>/<id>.mp4 (video + the model's decoded audio) and one line per clip in <out>/timings.jsonl.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

API = "http://127.0.0.1:8188"
FPS = 24
TAIL_FRAMES = 22  # a valid guide clip length (17k + 5)
UNET = "h3_base_ref2va_int8.safetensors"
CLIP = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
VAE = "minimax_h3_video_vae_fp16.safetensors"
AUDIO_VAE = "minimax_h3_audio_vae_fp32.safetensors"


def build_graph(j: dict[str, Any], prefix: str) -> dict[str, Any]:
    g: dict[str, Any] = {
        "unet": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": j.get("unet", UNET), "weight_dtype": "default"},
        },
        "clip": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": CLIP, "type": "minimax", "device": "default"},
        },
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": VAE}},
        "avae": {"class_type": "VAELoader", "inputs": {"vae_name": AUDIO_VAE}},
    }
    model: list[Any] = ["unet", 0]
    if j.get("lora"):
        g["lora"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": model, "lora_name": j["lora"], "strength_model": 1.0},
        }
        model = ["lora", 0]
    g["shift"] = {
        "class_type": "MiniMaxH3SigmaShift",
        "inputs": {"model": model, "shift_video": 12.0, "shift_audio": 3.0},
    }
    model = ["shift", 0]
    if j.get("sage"):
        g["sage"] = {
            "class_type": "PathchSageAttentionKJ",
            "inputs": {"model": model, "sage_attention": j["sage"]},
        }
        model = ["sage", 0]
    cond: dict[str, Any] = {
        "clip": ["clip", 0],
        "vae": ["vae", 0],
        "audio_vae": ["avae", 0],
        "prompt": j["prompt"],
        "width": j["width"],
        "height": j["height"],
        "length": j["length"],
        "ref_image_size": "match",
    }
    for i, name in enumerate(j.get("refs") or []):
        g[f"img{i}"] = {"class_type": "LoadImage", "inputs": {"image": name}}
        cond[f"ref_images.ref_image_{i}"] = [f"img{i}", 0]
    if j.get("voice_ref"):
        g["vref"] = {"class_type": "LoadAudio", "inputs": {"audio": j["voice_ref"]}}
        cond["ref_audios.ref_audio_0"] = ["vref", 0]
    g["cond"] = {"class_type": "MiniMaxH3ReferenceToVideo", "inputs": cond}
    positive: list[Any] = ["cond", 0]
    if j.get("voice"):
        g["voice"] = {"class_type": "LoadAudio", "inputs": {"audio": j["voice"]}}
        g["gvoice"] = {
            "class_type": "MiniMaxH3AddGuide",
            "inputs": {
                "positive": positive,
                "audio_vae": ["avae", 0],
                "latent": ["cond", 1],
                "audio": ["voice", 0],
                "frame_idx": 0,
            },
        }
        positive = ["gvoice", 0]
    if j.get("prev"):
        g["prev"] = {"class_type": "LoadVideo", "inputs": {"file": f"tail_{j['prev']}.mp4"}}
        g["prevf"] = {"class_type": "GetVideoComponents", "inputs": {"video": ["prev", 0]}}
        g["gprev"] = {
            "class_type": "MiniMaxH3AddGuide",
            "inputs": {
                "positive": positive,
                "vae": ["vae", 0],
                "latent": ["cond", 1],
                "image": ["prevf", 0],
                "frame_idx": 0,
            },
        }
        positive = ["gprev", 0]
    g["noise"] = {"class_type": "RandomNoise", "inputs": {"noise_seed": j["seed"]}}
    g["guider"] = {"class_type": "BasicGuider", "inputs": {"model": model, "conditioning": positive}}
    g["sampler"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": j.get("sampler", "euler")}}
    g["sigmas"] = {
        "class_type": "BasicScheduler",
        "inputs": {"model": model, "scheduler": "simple", "steps": j["steps"], "denoise": 1.0},
    }
    g["sample"] = {
        "class_type": "SamplerCustomAdvanced",
        "inputs": {
            "noise": ["noise", 0],
            "guider": ["guider", 0],
            "sampler": ["sampler", 0],
            "sigmas": ["sigmas", 0],
            "latent_image": ["cond", 1],
        },
    }
    g["dec"] = {"class_type": "VAEDecode", "inputs": {"samples": ["sample", 0], "vae": ["vae", 0]}}
    g["adec"] = {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["sample", 0], "vae": ["avae", 0]}}
    g["vid"] = {
        "class_type": "CreateVideo",
        "inputs": {"images": ["dec", 0], "audio": ["adec", 0], "fps": FPS},
    }
    g["save"] = {
        "class_type": "SaveVideo",
        "inputs": {"video": ["vid", 0], "filename_prefix": prefix, "format": "mp4", "codec": "h264"},
    }
    return g


def _call(path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
    req = urllib.request.Request(
        API + path,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            out: dict[str, Any] = json.loads(r.read())
            return out
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{path} {e.code}: {e.read()[:1500].decode(errors='replace')}") from e


def cut_tail(video: Path, dst: Path) -> None:
    """The last TAIL_FRAMES frames of `video` as a lossless clip (the motion guide of the next one)."""
    n = int(
        subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-count_frames",
                "-select_streams",
                "v",
                "-show_entries",
                "stream=nb_read_frames",
                "-of",
                "csv=p=0",
                str(video),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        .stdout.strip()
        .strip(",")
    )
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(video),
            "-vf",
            f"select='gte(n,{n - TAIL_FRAMES})',setpts=N/{FPS}/TB",
            "-r",
            str(FPS),
            "-an",
            "-c:v",
            "libx264",
            "-qp",
            "0",
            "-pix_fmt",
            "yuv444p",
            str(dst),
        ],
        check=True,
    )


def render(j: dict[str, Any], out: Path, comfy: Path, comfy_out: Path) -> dict[str, Any]:
    if j.get("prev"):
        cut_tail(out / f"{j['prev']}.mp4", comfy / "input" / f"tail_{j['prev']}.mp4")
    t0 = time.time()
    pid = _call("/prompt", {"prompt": build_graph(j, f"raw/{j['id']}")})["prompt_id"]
    while True:
        h = _call(f"/history/{pid}").get(pid)
        if h and h.get("status", {}).get("completed"):
            break
        if h and h.get("status", {}).get("status_str") == "error":
            raise RuntimeError(json.dumps(h["status"])[-1500:])
        time.sleep(0.5)
    # only the save node: a guide clip's loader lists its own preview file in the outputs too
    files = [
        f
        for key in h["outputs"]["save"].values()
        if isinstance(key, list)
        for f in key
        if isinstance(f, dict) and str(f.get("filename", "")).endswith(".mp4")
    ]
    src = comfy_out / files[0]["subfolder"] / files[0]["filename"]
    shutil.move(str(src), out / f"{j['id']}.mp4")
    return {
        "id": j["id"],
        "wall_s": round(time.time() - t0, 1),
        "steps": j["steps"],
        "length": j["length"],
        "size": f"{j['width']}x{j['height']}",
        "voice": bool(j.get("voice")),
        "prev": j.get("prev"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("/workspace/clips"))
    ap.add_argument("--comfy", type=Path, default=Path("/workspace/ComfyUI"))
    ap.add_argument(
        "--comfy-out", type=Path, default=Path("/workspace/out"), help="ComfyUI's output directory"
    )
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    failed = 0
    for j in json.loads(a.jobs.read_text()):
        if (a.out / f"{j['id']}.mp4").is_file():
            continue
        try:
            rec = render(j, a.out, a.comfy, a.comfy_out)
        except Exception as exc:  # noqa: BLE001 - keep the batch going, report at the end
            failed += 1
            print("FAILED", j["id"], str(exc)[:1500], flush=True)
            continue
        with (a.out / "timings.jsonl").open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
