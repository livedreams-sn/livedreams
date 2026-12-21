"""Model-side helper: the persona portrait of `session_start` as an image file.

The harness inlines the persona portrait into `session_start.persona.reference_frames` as a data URI
(`livecam.tapes.portrait.inline_reference_frames`). Engines that load the reference image from disk call
`reference_portrait(persona, cache_dir=...)`: the first image data URI is decoded to
`<cache_dir>/<persona_id>-<sha16>.<ext>` (written once, atomically); without one, the simulator layout
`<fallback_dir>/<persona_id>.png` is used. Standard library + schemas only, so it imports in any model venv
that has the LiveCam code on `sys.path`.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import os
import re
from pathlib import Path

from livecam.common.schemas import PersonaPack

MAX_REFERENCE_BYTES = 16 * 1024 * 1024
_DATA_URI = re.compile(r"^data:(image/(?:png|jpeg|jpg|webp));base64,", re.IGNORECASE)
_EXT = {"image/png": ".png", "image/jpeg": ".jpg", "image/jpg": ".jpg", "image/webp": ".webp"}
_UNSAFE = re.compile(r"[^A-Za-z0-9_.-]+")


def decode_image_data_uri(uri: str) -> tuple[str, bytes] | None:
    """`data:image/<png|jpeg|webp>;base64,...` → (mime, bytes); None for anything else or bad base64."""
    m = _DATA_URI.match(uri)
    if m is None or len(uri) > MAX_REFERENCE_BYTES * 4 // 3 + 128:
        return None
    try:
        data = base64.b64decode(uri[m.end() :], validate=True)
    except (binascii.Error, ValueError):
        return None
    return (m.group(1).lower(), data) if data else None


def reference_portrait(
    persona: PersonaPack, *, cache_dir: Path, fallback_dir: Path | None = None
) -> Path | None:
    """Path of the persona portrait: decoded from `reference_frames` when present, else the fallback file."""
    for ref in persona.reference_frames:
        decoded = decode_image_data_uri(ref)
        if decoded is None:
            continue
        mime, data = decoded
        safe_id = _UNSAFE.sub("_", persona.persona_id)[:64] or "persona"
        path = cache_dir / f"{safe_id}-{hashlib.sha256(data).hexdigest()[:16]}{_EXT[mime]}"
        if not path.is_file():
            cache_dir.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
            tmp.write_bytes(data)
            os.replace(tmp, path)
        return path
    if fallback_dir is not None:
        fallback = fallback_dir / f"{persona.persona_id}.png"
        if fallback.is_file():
            return fallback
    return None
