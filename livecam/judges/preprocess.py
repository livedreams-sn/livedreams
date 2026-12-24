"""S6 Anti-adversarial clip preprocessing & shifted window slicing for VLM judges (TZ §9 #16, #19, #34).

Breaks white-box adversarial perturbations targeting open-weight Tier 1 (Nemotron)
and strips video steganography by applying secret, window-seed-derived crop,
mild color jitter, and H.264 re-encoding before sending clips to the judge API.
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ClipPreprocessParams:
    zoom_factor: float  # 1.01 .. 1.05 (1-5% random edge crop)
    crop_x_frac: float  # 0.0 .. 1.0 within margin
    crop_y_frac: float  # 0.0 .. 1.0 within margin
    brightness: float  # -0.02 .. +0.02
    contrast: float  # 0.97 .. 1.03
    saturation: float  # 0.97 .. 1.03
    crf: int  # 22 .. 24


@dataclass(frozen=True)
class DirectiveSpan:
    directive_id: str
    start_s: float
    deadline_done_s: float


@dataclass(frozen=True)
class ClipWindow:
    clip_id: str
    start_s: float
    end_s: float
    kind: str  # "grid" | "directive"


def _unit_float(seed_bytes: bytes, idx: int) -> float:
    chunk = seed_bytes[(idx * 4) % len(seed_bytes) : (idx * 4) % len(seed_bytes) + 4]
    if len(chunk) < 4:
        chunk = hashlib.sha256(seed_bytes + bytes([idx])).digest()[:4]
    return int.from_bytes(chunk, "big") / float(2**32 - 1)


def derive_preprocess_params(window_seed: str, clip_id: str) -> ClipPreprocessParams:
    """Deterministically derive secret crop/jitter/CRF params unknown before window close."""
    digest = hashlib.sha256(f"livecam-v2-judge-prep:{window_seed}:{clip_id}".encode()).digest()
    zoom = round(1.01 + 0.04 * _unit_float(digest, 0), 4)
    cx = round(_unit_float(digest, 1), 4)
    cy = round(_unit_float(digest, 2), 4)
    bright = round(-0.02 + 0.04 * _unit_float(digest, 3), 4)
    contrast = round(0.97 + 0.06 * _unit_float(digest, 4), 4)
    sat = round(0.97 + 0.06 * _unit_float(digest, 5), 4)
    crf = 22 + int(round(_unit_float(digest, 6) * 2))
    return ClipPreprocessParams(
        zoom_factor=zoom,
        crop_x_frac=cx,
        crop_y_frac=cy,
        brightness=bright,
        contrast=contrast,
        saturation=sat,
        crf=crf,
    )


def build_ffmpeg_preprocess_cmd(
    mp4_in: Path,
    mp4_out: Path,
    params: ClipPreprocessParams,
    *,
    ffmpeg_bin: str = "ffmpeg",
    target_width: int = 1280,
    target_height: int = 720,
    start_s: float | None = None,
    duration_s: float | None = None,
    tail_pad_s: float = 0.0,
) -> list[str]:
    """Construct deterministic ffmpeg command applying secret crop + color jitter + H.264 CRF.

    `start_s` / `duration_s` cut one evaluation window out of the recording in the same pass (input-side seek
    is frame-accurate when re-encoding, and the output timeline starts at 0 as the judge SPEC assumes).
    When `tail_pad_s > 0`, clones the final video frame for `tail_pad_s` seconds (`tpad`) so VLM judges do
    not miss outcomes completing in the last ~0.5 s of a slot.
    """
    z = params.zoom_factor
    # the clip keeps its orientation: a 9:16 call stays vertical (720x1280), a landscape clip 1280x720
    long_side, short_side = max(target_width, target_height), min(target_width, target_height)
    vf = (
        f"scale=trunc(iw*{z:.4f}/2)*2:trunc(ih*{z:.4f}/2)*2,"
        f"crop=iw/{z:.4f}:ih/{z:.4f}:(iw-ow)*{params.crop_x_frac:.4f}:(ih-oh)*{params.crop_y_frac:.4f},"
        f"scale='if(gt(iw,ih),{long_side},{short_side})':'if(gt(iw,ih),{short_side},{long_side})',"
        f"eq=brightness={params.brightness:.4f}:contrast={params.contrast:.4f}:saturation={params.saturation:.4f}"
    )
    if tail_pad_s > 0.0:
        vf += f",tpad=stop_mode=clone:stop_duration={tail_pad_s:.2f}"
    trim: list[str] = []
    if start_s is not None and start_s > 0:
        trim += ["-ss", f"{start_s:.3f}"]
    if duration_s is not None:
        trim += ["-t", f"{duration_s:.3f}"]
    return [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        *trim,
        "-i",
        str(mp4_in),
        "-vf",
        vf,
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        str(params.crf),
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-movflags",
        "+faststart",
        str(mp4_out),
    ]


def preprocess_clip_for_judge(
    mp4_in: Path,
    mp4_out: Path,
    *,
    window_seed: str,
    clip_id: str,
    target_width: int = 1280,
    target_height: int = 720,
    start_s: float | None = None,
    duration_s: float | None = None,
    tail_pad_s: float = 0.0,
) -> ClipPreprocessParams:
    """Re-encode a clip with secret anti-adversarial transforms before calling VLM judges.

    With `start_s` / `duration_s` only that window of the input is kept (judge windows must stay <= 40 s:
    Venice video judges reject longer clips with a bare HTTP 400).
    """
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg binary not found in PATH for judge clip preprocessing")
    params = derive_preprocess_params(window_seed, clip_id)
    mp4_out.parent.mkdir(parents=True, exist_ok=True)
    cmd = build_ffmpeg_preprocess_cmd(
        mp4_in,
        mp4_out,
        params,
        ffmpeg_bin=ffmpeg,
        target_width=target_width,
        target_height=target_height,
        start_s=start_s,
        duration_s=duration_s,
        tail_pad_s=tail_pad_s,
    )
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    return params


def slice_evaluation_windows(
    duration_s: float,
    directives: Sequence[DirectiveSpan] = (),
    *,
    tape_seed: str,
    window_s: float = 30.0,
    overlap_s: float = 5.0,
) -> list[ClipWindow]:
    """Generate shifted overlapping 30-s grid windows + directive-centered clips (TZ §9 #19).

    Ensures a miner cannot hide failures on predictable 30-second boundaries.
    """
    if duration_s <= 0:
        return []
    step = max(1.0, window_s - overlap_s)
    digest = hashlib.sha256(f"livecam-v2-grid:{tape_seed}".encode()).digest()
    # Secret initial shift in [0, 15s)
    max_shift = min(15.0, max(0.0, duration_s - window_s))
    offset = round(_unit_float(digest, 0) * max_shift, 2) if max_shift > 0 else 0.0

    windows: list[ClipWindow] = []
    if offset > 2.0:
        windows.append(
            ClipWindow(
                clip_id="grid_lead", start_s=0.0, end_s=min(duration_s, offset + overlap_s), kind="grid"
            )
        )

    t = offset
    idx = 0
    while t < duration_s - 0.5:
        end = min(duration_s, round(t + window_s, 2))
        windows.append(ClipWindow(clip_id=f"grid_{idx:03d}", start_s=round(t, 2), end_s=end, kind="grid"))
        if end >= duration_s:
            break
        t += step
        idx += 1

    # Always add directive-centered clips [start - 2s, deadline_done + 4s]
    for d in directives:
        s = max(0.0, round(d.start_s - 2.0, 2))
        e = min(duration_s, round(d.deadline_done_s + 4.0, 2))
        if e > s:
            windows.append(ClipWindow(clip_id=f"dir_{d.directive_id}", start_s=s, end_s=e, kind="directive"))

    return windows
