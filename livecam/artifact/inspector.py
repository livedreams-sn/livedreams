"""S1 Artifact & /weights static security inspector (TZ §9 #35).

Runs on the rented GPU node immediately after `unseal_shards()` and BEFORE
extracting files or starting the untrusted miner container.

Layout: `weights/` at the archive root holds `*.safetensors` plus allowlisted metadata (HF configs,
`model_index.json`, `*.yaml`, tokenizer files); everything else counts against the 50 MiB non-weights
budget. Decompression bombs (a compressed tar whose members declare far more bytes than the archive holds,
sparse members) are rejected from the member headers alone, before any member data is decompressed.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
import tarfile
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
from typing import IO

from livecam.common.schemas import MAX_ARTIFACT_BYTES

MAX_NON_WEIGHTS_BYTES = 50 * 1024 * 1024  # 50 MiB outside weights/
MAX_UNCOMPRESSED_BYTES = MAX_ARTIFACT_BYTES  # sum of member sizes (same cap as the sealed artifact)
MAX_COMPRESSION_RATIO = 32.0  # uncompressed member bytes / archive bytes (bf16 weights compress ~1.1-1.5x)
BOMB_RATIO_FLOOR_BYTES = 16 * 1024 * 1024  # the ratio check starts above this many uncompressed bytes
MAX_JSON_CONFIG_BYTES = 10 * 1024 * 1024  # 10 MiB per config/tokenizer file
MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024  # 100 MiB header cap

ALLOWED_WEIGHTS_META_FILES: frozenset[str] = frozenset(
    {
        "config.json",
        "generation_config.json",
        "model.safetensors.index.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.json",
        "merges.txt",
        "preprocessor_config.json",
        "scheduler_config.json",
        # diffusers / multi-component repos
        "model_index.json",
        "diffusion_pytorch_model.safetensors.index.json",
        "feature_extractor_config.json",
        "processor_config.json",
        "chat_template.json",
        "added_tokens.json",
        # tokenizers (sentencepiece / wordpiece / BPE)
        "tokenizer.model",
        "spiece.model",
        "sentencepiece.bpe.model",
        "vocab.txt",
        # repo housekeeping
        "README.md",
        "LICENSE",
        "LICENSE.txt",
        "LICENSE.md",
        ".gitattributes",
    }
)
# Metadata recognised by suffix anywhere under weights/ (configs, sharded-weights indexes).
ALLOWED_WEIGHTS_META_SUFFIXES: tuple[str, ...] = (".yaml", ".yml", ".safetensors.index.json", "_config.json")
# Metadata that must be UTF-8 text (binary tokenizer models such as `tokenizer.model` are exempt).
TEXT_META_SUFFIXES: tuple[str, ...] = (".json", ".yaml", ".yml", ".txt", ".md", ".gitattributes")


def is_allowed_weights_meta(fname: str) -> bool:
    return fname in ALLOWED_WEIGHTS_META_FILES or fname.endswith(ALLOWED_WEIGHTS_META_SUFFIXES)


FORBIDDEN_EXTENSIONS: frozenset[str] = frozenset(
    {
        # Raw media (illegal content / prompt injection smuggling)
        ".mp4",
        ".mov",
        ".mkv",
        ".avi",
        ".webm",
        ".flv",
        ".wmv",
        ".jpg",
        ".jpeg",
        ".png",
        ".gif",
        ".webp",
        ".bmp",
        ".tiff",
        ".tif",
        ".heic",
        ".wav",
        ".mp3",
        ".flac",
        ".ogg",
        ".m4a",
        # Unsafe pickle-based weight formats (arbitrary code execution on load)
        ".pkl",
        ".pickle",
        ".pt",
        ".pth",
        ".ckpt",
    }
)

SAFETENSORS_DTYPE_BYTES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E5M2": 1,
    "F8_E4M3": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}


@dataclass(frozen=True)
class InspectionViolation:
    code: str
    member: str
    detail: str


@dataclass(frozen=True)
class InspectionReport:
    ok: bool
    files_checked: int
    safetensors_files: int
    non_weights_bytes: int
    violations: tuple[InspectionViolation, ...]

    @property
    def summary(self) -> str:
        if self.ok:
            return (
                f"ok ({self.files_checked} files, {self.safetensors_files} safetensors, "
                f"{self.non_weights_bytes} non-weights bytes)"
            )
        first = self.violations[0]
        return (
            f"rejected ({len(self.violations)} violations; first={first.code}:{first.member}: {first.detail})"
        )


def _normalize_member_path(name: str) -> tuple[str | None, str | None]:
    """Validate tar member path; return (normalized_rel_path, error_reason)."""
    if not name or "\x00" in name:
        return None, "empty or NUL byte in member path"
    if name.startswith("/") or name.startswith("\\"):
        return None, f"absolute path forbidden: {name!r}"
    # Normalize leading ./
    cleaned = name
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    if not cleaned or cleaned == ".":
        return "", None
    parts = cleaned.replace("\\", "/").split("/")
    for p in parts:
        if p == "..":
            return None, f"path traversal '..' forbidden: {name!r}"
    return "/".join(p for p in parts if p and p != "."), None


def validate_safetensors_stream(
    stream: IO[bytes],
    *,
    file_size: int,
    max_header_bytes: int = MAX_SAFETENSORS_HEADER_BYTES,
) -> tuple[bool, str]:
    """Validate that a binary stream is a well-formed safetensors file.

    Rejects arbitrary binary/media blobs renamed to `.safetensors` by checking
    the 8-byte header size, JSON header schema, valid dtypes, and exact tensor
    byte ranges within the data payload.
    """
    if file_size < 10:
        return False, f"file too small ({file_size} bytes) to be valid safetensors"
    prefix = stream.read(8)
    if len(prefix) != 8:
        return False, "truncated 8-byte safetensors header length"
    (header_len,) = struct.unpack("<Q", prefix)
    if header_len < 2 or header_len > max_header_bytes:
        return False, f"invalid safetensors header length: {header_len}"
    if 8 + header_len > file_size:
        return False, f"safetensors header length {header_len} exceeds file size {file_size}"

    raw_header = stream.read(header_len)
    if len(raw_header) != header_len:
        return False, "truncated safetensors JSON header"
    try:
        header = json.loads(raw_header.decode("utf-8"))
    except Exception as exc:
        return False, f"invalid safetensors UTF-8/JSON header: {exc}"
    if not isinstance(header, dict):
        return False, "safetensors header must be a JSON object"

    data_len = file_size - 8 - header_len
    tensor_count = 0
    for key, entry in header.items():
        if key == "__metadata__":
            if not isinstance(entry, dict):
                return False, "__metadata__ must be a JSON object"
            continue
        if not isinstance(entry, dict):
            return False, f"tensor {key!r} entry must be an object"
        dtype = entry.get("dtype")
        shape = entry.get("shape")
        offsets = entry.get("data_offsets")
        if dtype not in SAFETENSORS_DTYPE_BYTES:
            return False, f"tensor {key!r} has unsupported dtype {dtype!r}"
        if not isinstance(shape, list) or not all(isinstance(d, int) and d >= 0 for d in shape):
            return False, f"tensor {key!r} has invalid shape {shape!r}"
        if not isinstance(offsets, list) or len(offsets) != 2 or not all(isinstance(o, int) for o in offsets):
            return False, f"tensor {key!r} has invalid data_offsets {offsets!r}"
        start, end = offsets
        if start < 0 or end < start or end > data_len:
            return False, f"tensor {key!r} offsets [{start}, {end}] outside data payload ({data_len} B)"
        expected_bytes = math.prod(shape) * SAFETENSORS_DTYPE_BYTES[dtype]
        if end - start != expected_bytes:
            return (
                False,
                f"tensor {key!r} byte span {end - start} != shape*dtype {expected_bytes}",
            )
        tensor_count += 1

    if tensor_count == 0:
        return False, "safetensors file contains zero tensors"
    return True, f"valid ({tensor_count} tensors)"


def _hash_stream(stream: IO[bytes]) -> str:
    h = hashlib.sha256()
    while True:
        chunk = stream.read(1024 * 1024)
        if not chunk:
            break
        h.update(chunk)
    return h.hexdigest()


def _scan_member_headers(
    tf: tarfile.TarFile,
    *,
    archive_bytes: int,
    max_uncompressed_bytes: int,
    max_compression_ratio: float,
) -> tuple[list[tarfile.TarInfo], InspectionViolation | None]:
    """Read member headers one by one and stop at the first sign of a decompression bomb.

    Every header is checked before the reader moves past the member's data, so a member that declares
    terabytes is rejected without decompressing it."""
    members: list[tarfile.TarInfo] = []
    total = 0
    for member in tf:
        members.append(member)
        if member.issparse():
            return members, InspectionViolation(
                "sparse_member_forbidden", member.name, "sparse tar members are forbidden"
            )
        total += max(0, member.size)
        if total > max_uncompressed_bytes:
            return members, InspectionViolation(
                "uncompressed_size_exceeded",
                member.name,
                f"members declare {total} B > limit {max_uncompressed_bytes} B",
            )
        if total > BOMB_RATIO_FLOOR_BYTES and total > max_compression_ratio * max(1, archive_bytes):
            return members, InspectionViolation(
                "compression_ratio_exceeded",
                member.name,
                f"members declare {total} B from a {archive_bytes} B archive (ratio "
                f"{total / max(1, archive_bytes):.0f} > {max_compression_ratio:g}): decompression bomb",
            )
    return members, None


def inspect_unsealed_tar(
    tar_path: Path,
    *,
    forbidden_hashes: Collection[str] = (),
    max_non_weights_bytes: int = MAX_NON_WEIGHTS_BYTES,
    max_json_bytes: int = MAX_JSON_CONFIG_BYTES,
    max_safetensors_header_bytes: int = MAX_SAFETENSORS_HEADER_BYTES,
    max_uncompressed_bytes: int = MAX_UNCOMPRESSED_BYTES,
    max_compression_ratio: float = MAX_COMPRESSION_RATIO,
) -> InspectionReport:
    """Inspect an unsealed miner artifact tar BEFORE extraction or container execution."""
    forbidden_set = {h.lower().removeprefix("sha256:") for h in forbidden_hashes}
    violations: list[InspectionViolation] = []
    seen_paths: set[str] = set()
    files_checked = 0
    safetensors_files = 0
    non_weights_bytes = 0

    try:
        with tarfile.open(tar_path, mode="r:*") as tf:
            members, bomb = _scan_member_headers(
                tf,
                archive_bytes=tar_path.stat().st_size,
                max_uncompressed_bytes=max_uncompressed_bytes,
                max_compression_ratio=max_compression_ratio,
            )
            if bomb is not None:
                return InspectionReport(
                    ok=False, files_checked=0, safetensors_files=0, non_weights_bytes=0, violations=(bomb,)
                )
            for member in members:
                norm, err = _normalize_member_path(member.name)
                if err is not None or norm is None:
                    violations.append(InspectionViolation("unsafe_path", member.name, err or "invalid path"))
                    continue
                if norm == "":
                    continue
                if norm in seen_paths:
                    violations.append(
                        InspectionViolation("duplicate_member", norm, "duplicate tar entry forbidden")
                    )
                    continue
                seen_paths.add(norm)

                if member.issym() or member.islnk():
                    violations.append(
                        InspectionViolation("link_forbidden", norm, "symlinks and hardlinks are forbidden")
                    )
                    continue
                if member.isdev() or member.ischr() or member.isblk() or member.isfifo():
                    violations.append(
                        InspectionViolation("special_node_forbidden", norm, "device/FIFO nodes are forbidden")
                    )
                    continue
                if member.isdir():
                    continue
                if not member.isfile():
                    violations.append(
                        InspectionViolation("unsupported_member_type", norm, f"type={member.type!r}")
                    )
                    continue

                files_checked += 1
                parts = norm.split("/")
                fname = parts[-1]
                ext = Path(fname).suffix.lower()

                if ext in FORBIDDEN_EXTENSIONS:
                    violations.append(
                        InspectionViolation(
                            "forbidden_extension",
                            norm,
                            f"extension {ext!r} is forbidden inside miner artifacts",
                        )
                    )
                    continue

                in_weights = parts[0] == "weights"
                extracted = tf.extractfile(member)
                if extracted is None:
                    violations.append(InspectionViolation("unreadable_member", norm, "cannot open tar entry"))
                    continue

                with extracted:
                    if in_weights:
                        if ext == ".safetensors":
                            ok, detail = validate_safetensors_stream(
                                extracted,
                                file_size=member.size,
                                max_header_bytes=max_safetensors_header_bytes,
                            )
                            if not ok:
                                violations.append(InspectionViolation("invalid_safetensors", norm, detail))
                            else:
                                safetensors_files += 1
                        elif is_allowed_weights_meta(fname):
                            if member.size > max_json_bytes:
                                violations.append(
                                    InspectionViolation(
                                        "weights_meta_too_large",
                                        norm,
                                        f"{member.size} B > {max_json_bytes} B",
                                    )
                                )
                                continue
                            raw = extracted.read(max_json_bytes + 1)
                            if fname.endswith(TEXT_META_SUFFIXES) or fname == "LICENSE":
                                try:
                                    raw.decode("utf-8")
                                except UnicodeDecodeError:
                                    violations.append(
                                        InspectionViolation(
                                            "weights_meta_not_text", norm, "metadata file is not UTF-8 text"
                                        )
                                    )
                            digest = hashlib.sha256(raw).hexdigest()
                            if digest in forbidden_set:
                                violations.append(
                                    InspectionViolation(
                                        "forbidden_hash_match",
                                        norm,
                                        f"sha256:{digest} matched forbidden hash list",
                                    )
                                )
                        else:
                            violations.append(
                                InspectionViolation(
                                    "weights_file_not_allowed",
                                    norm,
                                    "only *.safetensors and allowlisted metadata allowed in weights/",
                                )
                            )
                    else:
                        non_weights_bytes += member.size
                        digest = _hash_stream(extracted)
                        if digest in forbidden_set:
                            violations.append(
                                InspectionViolation(
                                    "forbidden_hash_match",
                                    norm,
                                    f"sha256:{digest} matched forbidden hash list",
                                )
                            )
    except Exception as exc:
        return InspectionReport(
            ok=False,
            files_checked=0,
            safetensors_files=0,
            non_weights_bytes=0,
            violations=(InspectionViolation("tar_corrupt", tar_path.name, str(exc)),),
        )

    if non_weights_bytes > max_non_weights_bytes:
        violations.append(
            InspectionViolation(
                "non_weights_size_exceeded",
                "<archive>",
                f"non-weights bytes {non_weights_bytes} > limit {max_non_weights_bytes}",
            )
        )

    return InspectionReport(
        ok=len(violations) == 0,
        files_checked=files_checked,
        safetensors_files=safetensors_files,
        non_weights_bytes=non_weights_bytes,
        violations=tuple(violations),
    )


def safe_extract_tar(
    tar_path: Path,
    dest_dir: Path,
    *,
    forbidden_hashes: Collection[str] = (),
    max_non_weights_bytes: int = MAX_NON_WEIGHTS_BYTES,
) -> InspectionReport:
    """Inspect and extract an unsealed tar strictly inside `dest_dir`.

    Never writes a single byte to `dest_dir` if inspection fails.
    """
    report = inspect_unsealed_tar(
        tar_path,
        forbidden_hashes=forbidden_hashes,
        max_non_weights_bytes=max_non_weights_bytes,
    )
    if not report.ok:
        return report

    dest_root = dest_dir.resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, mode="r:*") as tf:
        for member in tf.getmembers():
            norm, err = _normalize_member_path(member.name)
            if err is not None or not norm:
                continue
            target = (dest_root / norm).resolve()
            if target != dest_root and dest_root not in target.parents:
                raise ValueError(f"Tar member escapes destination root: {member.name!r}")
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(member)
                if src is None:
                    continue
                with src, target.open("wb") as out:
                    while True:
                        buf = src.read(1024 * 1024)
                        if not buf:
                            break
                        out.write(buf)
    return report
