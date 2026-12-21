"""Persona portraits: one full-body reference image per persona, made when the tape is created.

The portrait is stored in the tape directory (``portrait.jpg`` / ``.png``), listed in
``PersonaPack.reference_frames`` (file name) and in ``TapeMeta.file_hashes``. The harness inlines it as a
data URI in ``session_start`` (:func:`inline_reference_frames`), so the miner's model gets the persona's
look at session start. The validator uses the same image as the anchor of the technical floor (face IQA of
the recording vs the portrait) and for identity.

Backends: :class:`ImageModelPortraitBackend` (the configured image model, default ``qwen-image-3``, on any
server speaking the `image-generate` or `openai-images` API style; Flux models refuse explicit prompts) and
:class:`SyntheticPortraitBackend` (deterministic PNG, offline / tests).
"""

from __future__ import annotations

import base64
import hashlib
import struct
import time
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import httpx

from livecam.common.schemas import PersonaPack
from livecam.tapes.models import ModelEndpoint, load_model_config

MAX_INLINE_BYTES = 700_000  # keeps session_start (base64 JSON) under the websockets default 1 MiB frame


@dataclass(frozen=True)
class PortraitImage:
    data: bytes
    ext: str  # "jpg" | "png" | "webp"
    model: str


class PortraitBackend(Protocol):
    def generate(
        self, *, prompt: str, negative_prompt: str, seed: int, width: int, height: int
    ) -> PortraitImage: ...


def sniff_ext(data: bytes) -> str:
    if data[:3] == b"\xff\xd8\xff":
        return "jpg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    raise ValueError("unknown image format")


def shrink_to_jpeg(data: bytes, *, max_bytes: int = MAX_INLINE_BYTES) -> bytes:
    """Re-encode as JPEG (quality 92 down to 70) so the inline data URI stays small. Needs Pillow."""
    import io

    from PIL import Image

    img = Image.open(io.BytesIO(data)).convert("RGB")
    out = data
    for q in (92, 88, 84, 80, 75, 70):
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=q, optimize=True)
        out = buf.getvalue()
        if len(out) <= max_bytes:
            break
    return out


class ImageModelPortraitBackend:
    """Portraits from the configured image model (:mod:`livecam.tapes.models`, role `portrait`) on any server
    speaking `image-generate` or `openai-images`. Intimate personas (fictional adults only) need the server's
    unfiltered mode, set in the endpoint's `extra_body` (data, not code)."""

    def __init__(
        self,
        endpoint: ModelEndpoint,
        api_key: str = "",
        *,
        timeout_s: float = 180.0,
        max_retries: int = 3,
        client: httpx.Client | None = None,
    ) -> None:
        if endpoint.api_style not in ("image-generate", "openai-images"):
            raise ValueError(f"portrait endpoint api_style {endpoint.api_style!r} is not an image API")
        if endpoint.key_env and not api_key.strip():
            raise ValueError(f"portrait model {endpoint.model!r} requires a non-empty ${endpoint.key_env}")
        self.endpoint = endpoint
        self._key = api_key.strip()
        self._timeout = timeout_s
        self._retries = max_retries
        self._client = client

    @property
    def model(self) -> str:
        return self.endpoint.model

    def _request(
        self, *, prompt: str, negative_prompt: str, seed: int, width: int, height: int
    ) -> tuple[str, dict[str, Any]]:
        ep = self.endpoint
        body: dict[str, Any]
        if ep.api_style == "image-generate":
            url = ep.url("image/generate")
            body = {"model": ep.model, "prompt": prompt, "width": width, "height": height}
        else:
            url = ep.url("images/generations")
            body = {
                "model": ep.model,
                "prompt": prompt,
                "n": 1,
                "size": f"{width}x{height}",
                "response_format": "b64_json",
            }
        body["seed"] = seed % 999_999_999
        if negative_prompt:
            body["negative_prompt"] = negative_prompt
        body.update(ep.extra_body)
        return url, body

    @staticmethod
    def _decode(payload: dict[str, Any]) -> bytes:
        if payload.get("images"):
            return base64.b64decode(payload["images"][0])
        item = (payload.get("data") or [{}])[0]
        b64 = item.get("b64_json") or str(item.get("url", "")).partition("base64,")[2]
        if not b64:
            raise ValueError("image response has no base64 image")
        return base64.b64decode(b64)

    def generate(
        self, *, prompt: str, negative_prompt: str, seed: int, width: int, height: int
    ) -> PortraitImage:
        url, body = self._request(
            prompt=prompt, negative_prompt=negative_prompt, seed=seed, width=width, height=height
        )
        headers = {"Authorization": f"Bearer {self._key}"} if self._key else {}
        own = self._client is None
        http = self._client or httpx.Client(timeout=self._timeout)
        last = ""
        try:
            for attempt in range(self._retries):
                try:
                    r = http.post(url, json=body, headers=headers, timeout=self._timeout)
                except httpx.HTTPError as exc:
                    last = repr(exc)
                else:
                    if r.status_code == 200:
                        data = self._decode(r.json())
                        if len(data) > MAX_INLINE_BYTES:
                            data = shrink_to_jpeg(data)
                        return PortraitImage(data=data, ext=sniff_ext(data), model=self.model)
                    last = f"HTTP {r.status_code}: {r.text[:200]}"
                    if r.status_code < 500 and r.status_code != 429:
                        break
                time.sleep(2.0 * (attempt + 1))
        finally:
            if own:
                http.close()
        raise RuntimeError(f"portrait model {self.model} failed: {last}")


class VenicePortraitBackend(ImageModelPortraitBackend):
    """Backward-compatible constructor: the default portrait endpoint (models.json) with another model id,
    `safe_mode` flag or full `.../image/generate` URL. New code uses :class:`ImageModelPortraitBackend`."""

    def __init__(
        self,
        api_key: str,
        *,
        model: str | None = None,
        safe_mode: bool = False,
        url: str | None = None,
        timeout_s: float = 180.0,
        max_retries: int = 3,
        client: httpx.Client | None = None,
    ) -> None:
        if not api_key.strip():
            raise ValueError("VenicePortraitBackend requires a non-empty API key")
        ep = load_model_config().portrait
        fields = ep.model_dump()
        fields["extra_body"] = {**ep.extra_body, "safe_mode": safe_mode}
        if model:
            fields["model"] = model
        if url:
            fields["base_url"] = url.rstrip("/").removesuffix("/image/generate")
            fields["api_style"] = "image-generate"
        super().__init__(
            ModelEndpoint.model_validate(fields),
            api_key,
            timeout_s=timeout_s,
            max_retries=max_retries,
            client=client,
        )


class SyntheticPortraitBackend:
    """Deterministic stand-in portrait (PNG, stdlib only): a backdrop and a full-height silhouette."""

    model = "synthetic"

    def generate(
        self, *, prompt: str, negative_prompt: str, seed: int, width: int, height: int
    ) -> PortraitImage:
        h = hashlib.sha256(f"{seed}:{prompt}".encode()).digest()
        w, ht = (
            max(32, width // 8),
            max(18, height // 8),
        )  # small image; the harness scales nothing, models resize
        bg = (40 + h[0] % 60, 30 + h[1] % 50, 30 + h[2] % 50)
        skin = (180 + h[3] % 60, 140 + h[4] % 60, 120 + h[5] % 60)
        cx = w // 2
        rows = []
        for y in range(ht):
            row = bytearray([0])  # filter type 0
            for x in range(w):
                head = (x - cx) ** 2 + (y - ht * 0.18) ** 2 <= (ht * 0.08) ** 2
                body = abs(x - cx) <= w * 0.06 and ht * 0.26 <= y <= ht * 0.92
                row += bytes(skin if head or body else bg)
            rows.append(bytes(row))
        raw = zlib.compress(b"".join(rows), 9)

        def chunk(tag: bytes, data: bytes) -> bytes:
            return (
                struct.pack(">I", len(data))
                + tag
                + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
            )

        png = (
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", w, ht, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", raw)
            + chunk(b"IEND", b"")
        )
        return PortraitImage(data=png, ext="png", model=self.model)


_MIME = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png", "webp": "image/webp"}


def inline_reference_frames(persona: PersonaPack, tape_dir: Path) -> PersonaPack:
    """Replace reference-frame file names of a tape persona by data URIs (what the harness sends at session
    start).

    Entries that already are data URIs or URLs are kept. Files must live inside the tape directory.
    """
    frames: list[str] = []
    root = tape_dir.resolve()
    for ref in persona.reference_frames:
        if ref.startswith(("data:", "http://", "https://")):
            frames.append(ref)
            continue
        path = (tape_dir / ref).resolve()
        if root not in path.parents:
            raise ValueError(f"reference frame {ref!r} is outside the tape directory")
        data = path.read_bytes()
        mime = _MIME.get(path.suffix.lower().lstrip("."), "application/octet-stream")
        frames.append(f"data:{mime};base64,{base64.b64encode(data).decode()}")
    return persona.model_copy(update={"reference_frames": frames})


# MediaPipe Pose landmark indices: nose, shoulders, hips, knees (same parts as the `full_body_visible` gate)
_BODY_PARTS: dict[str, tuple[int, ...]] = {
    "head": (0,),
    "shoulders": (11, 12),
    "hips": (23, 24),
    "knees": (25, 26),
}


def fullbody_portrait_check(
    model_path: Path, *, min_visibility: float = 0.5, min_height_ratio: float = 0.45
) -> Callable[[bytes], tuple[bool, str]]:
    """Portrait check for the owner's full-body rule (needs the `metrics` extra and a MediaPipe
    `pose_landmarker_*.task` file): head, shoulders, hips and knees visible inside the frame and the
    person's landmark extent at least `min_height_ratio` of the image height.
    Use as `WindowTapeFactory.portrait_check`."""
    import io

    import mediapipe as mp  # type: ignore[import-untyped]
    import numpy as np
    from mediapipe.tasks.python import BaseOptions, vision  # type: ignore[import-untyped]
    from PIL import Image

    opts = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1,
    )
    landmarker = vision.PoseLandmarker.create_from_options(opts)

    def check(data: bytes) -> tuple[bool, str]:
        arr = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
        res = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=arr))
        if not res.pose_landmarks:
            return False, "no person detected"
        lm = res.pose_landmarks[0]
        for part, idx in _BODY_PARTS.items():
            pts = [lm[i] for i in idx]
            vis = max(float(p.visibility or 0.0) for p in pts)
            inside = any(0.0 <= p.x <= 1.0 and 0.0 <= p.y <= 1.0 for p in pts)
            if vis < min_visibility or not inside:
                return False, f"{part} not visible (visibility {vis:.2f})"
        ys = [min(1.0, max(0.0, float(p.y))) for p in lm if float(p.visibility or 0.0) > 0.3]
        height = max(ys) - min(ys) if ys else 0.0
        if height < min_height_ratio:
            return False, f"person height {height:.2f} < {min_height_ratio}"
        return True, f"ok (height {height:.2f})"

    return check
