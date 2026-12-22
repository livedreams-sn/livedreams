"""A miner's artifact is a Hugging Face repository pinned to one commit: the adapter at its root.

Contract (docs/miners/README.md):
  model.json   gpu_count / gpu_type / min_disk_gb / timeouts / optional `image` and `assets`
  setup.sh     installs dependencies, fetches weights (validator's setup container, network on)
  serve.sh     starts the model; binds $LIVECAM_SOCKET_PATH after warm-up (serve container, no network)
  ...          any other small files (code, configs)

Weights may live in the same repository (LFS) or anywhere `setup.sh` pins them; the validator does not fetch
them itself. It fetches only the **adapter files**: every file of the pinned revision that is not a
weight/media file and not larger than `ADAPTER_MAX_FILE_BYTES`. Their manifest (path, size, sha256), hashed
canonically, is the commit's `manifest_sha256`: the validator recomputes it from the downloaded files and
refuses a mismatch. The commit's `artifact_hash` binds repository, revision and manifest
(`artifact_hash_for`).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from livecam.common.hashing import canonical_json

ADAPTER_MAX_FILE_BYTES = 10 * 1024 * 1024
ADAPTER_MAX_TOTAL_BYTES = 64 * 1024 * 1024
ADAPTER_MAX_FILES = 500
REQUIRED_FILES = ("model.json", "setup.sh", "serve.sh")
# weights, archives and media: fetched by setup.sh inside the sandbox, never by the validator
NON_ADAPTER_SUFFIXES = (
    ".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".gguf", ".onnx", ".engine", ".plan", ".h5", ".msgpack",
    ".npz", ".npy", ".pkl", ".tar", ".zst", ".gz", ".tgz", ".zip", ".7z", ".xz", ".mp4", ".mov", ".webm",
    ".wav", ".mp3", ".flac", ".png", ".jpg", ".jpeg", ".webp",
)  # fmt: skip
_SAFE_PATH = re.compile(r"^[A-Za-z0-9._@+-][A-Za-z0-9._@+/-]{0,255}$")


class AdapterError(ValueError):
    """The artifact does not meet the adapter contract (a miner's problem, deterministic)."""


def is_adapter_file(path: str, size: int | None) -> bool:
    parts = path.split("/")
    if any(p.startswith(".") for p in parts) or not _SAFE_PATH.match(path) or ".." in parts:
        return False  # .git*, .gitattributes, hidden files, odd names
    if "__pycache__" in parts or path.lower().endswith((".pyc", ".pyo")):
        return False  # local bytecode: differs per machine, so it would change the manifest hash
    if path.lower().endswith(NON_ADAPTER_SUFFIXES):
        return False
    return size is None or size <= ADAPTER_MAX_FILE_BYTES


def file_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def adapter_manifest(files: Mapping[str, bytes]) -> dict[str, Any]:
    """Canonical manifest of the adapter files (path → size, sha256)."""
    return {
        "v": 1,
        "files": [{"path": p, "size": len(files[p]), "sha256": file_sha256(files[p])} for p in sorted(files)],
    }


def manifest_sha256(manifest: Mapping[str, Any]) -> str:
    return "sha256:" + hashlib.sha256(canonical_json(dict(manifest))).hexdigest()


def artifact_hash_for(hf_repo: str, hf_revision: str, manifest_hash: str) -> str:
    """Identity of a committed artifact: repository, pinned revision and adapter manifest."""
    body = {"hf_repo": hf_repo, "hf_revision": hf_revision, "manifest_sha256": manifest_hash}
    return "sha256:" + hashlib.sha256(canonical_json(body)).hexdigest()


def read_local_adapter(root: Path) -> dict[str, bytes]:
    """The adapter files of a local directory (same selection as on Hugging Face)."""
    out: dict[str, bytes] = {}
    for f in sorted(root.rglob("*")):
        if not f.is_file() or f.is_symlink():
            continue
        rel = f.relative_to(root).as_posix()
        if is_adapter_file(rel, f.stat().st_size):
            out[rel] = f.read_bytes()
    _check_limits(out)
    return out


def files_not_fetched(root: Path) -> list[str]:
    """Files of a local directory that validators leave out (weights, media, over 10 MB): `setup.sh` has to
    download them. Hidden files and local bytecode are not listed."""
    out = []
    for f in sorted(root.rglob("*")):
        rel = f.relative_to(root)
        if not f.is_file() or any(p.startswith(".") or p == "__pycache__" for p in rel.parts):
            continue
        if f.is_symlink() or not is_adapter_file(rel.as_posix(), f.stat().st_size):
            out.append(rel.as_posix())
    return out


def _check_limits(files: Mapping[str, bytes]) -> None:
    if len(files) > ADAPTER_MAX_FILES:
        raise AdapterError(f"{len(files)} adapter files (max {ADAPTER_MAX_FILES})")
    total = sum(len(v) for v in files.values())
    if total > ADAPTER_MAX_TOTAL_BYTES:
        raise AdapterError(f"adapter files total {total} bytes (max {ADAPTER_MAX_TOTAL_BYTES})")


def lint_adapter(files: Mapping[str, bytes], *, declared_gpu_count: int | None = None) -> list[str]:
    """Contract problems that make the artifact unusable (empty = fine). Same checks for miners and
    validators."""
    problems: list[str] = []
    for req in REQUIRED_FILES:
        if req not in files:
            problems.append(f"missing {req} at the repository root")
    cfg: dict[str, Any] = {}
    if "model.json" in files:
        try:
            cfg = json.loads(files["model.json"].decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            problems.append(f"model.json is not valid JSON: {exc}")
    if cfg:
        gc = cfg.get("gpu_count", 1)
        if not isinstance(gc, int) or not 1 <= gc <= 8:
            problems.append(f"model.json gpu_count must be 1..8, got {gc!r}")
        elif declared_gpu_count is not None and gc != declared_gpu_count:
            problems.append(f"model.json gpu_count {gc} != the committed setup's {declared_gpu_count}")
        if not cfg.get("min_disk_gb"):
            problems.append("model.json min_disk_gb is required (the workspace your setup.sh fills, in GB)")
        try:
            from livecam.nodes.sandbox_node import ImageSpec, sandbox_dest_allowed

            if cfg.get("image"):
                ImageSpec.model_validate(cfg["image"])
            for a in cfg.get("assets") or []:
                if not sandbox_dest_allowed(str(a.get("dest", ""))):
                    problems.append(f"asset {a.get('name')}: dest must be under /var/lib/docker/lcdata")
        except ValueError as exc:
            problems.append(f"model.json image/assets: {exc}"[:300])
    for name in ("setup.sh", "serve.sh"):
        text = files.get(name, b"").decode("utf-8", errors="replace")
        if re.search(r"(^|[\s;&|(])docker\s", text) and not re.search(r"LIVECAM_SANDBOX", text):
            problems.append(
                f"{name} calls docker: there is no Docker inside the sandbox (declare `image` instead)"
            )
    return problems


# ------------------------------------------------------------------------------------- fetching


class RepoFiles(Protocol):
    """Read access to a pinned repository revision (Hugging Face in production; a directory in tests)."""

    def list_files(self, repo: str, revision: str) -> list[tuple[str, int | None]]: ...

    def read_file(self, repo: str, revision: str, path: str) -> bytes: ...


class HuggingFaceRepoFiles:
    def __init__(self, token: str | None = None) -> None:
        from huggingface_hub import HfApi

        self._api = HfApi(token=token)
        self._token = token

    def list_files(self, repo: str, revision: str) -> list[tuple[str, int | None]]:
        out: list[tuple[str, int | None]] = []
        for item in self._api.list_repo_tree(repo, revision=revision, recursive=True):
            if getattr(item, "type", "file") == "directory" or hasattr(item, "tree_id"):
                continue
            out.append((str(item.path), getattr(item, "size", None)))
        return out

    def read_file(self, repo: str, revision: str, path: str) -> bytes:
        from huggingface_hub import hf_hub_download

        local = hf_hub_download(repo, path, revision=revision, token=self._token)
        return Path(local).read_bytes()


class LocalRepoFiles:
    """`<root>/<repo>/<revision>/...` (tests, dry runs)."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def _dir(self, repo: str, revision: str) -> Path:
        return self.root / repo / revision

    def list_files(self, repo: str, revision: str) -> list[tuple[str, int | None]]:
        d = self._dir(repo, revision)
        return [(f.relative_to(d).as_posix(), f.stat().st_size) for f in sorted(d.rglob("*")) if f.is_file()]

    def read_file(self, repo: str, revision: str, path: str) -> bytes:
        return (self._dir(repo, revision) / path).read_bytes()


@dataclass(frozen=True)
class FetchedAdapter:
    directory: Path
    files: dict[str, bytes]
    manifest: dict[str, Any]
    manifest_sha256: str


def fetch_adapter(
    source: RepoFiles, repo: str, revision: str, dest: Path, *, expect_manifest: str | None = None
) -> FetchedAdapter:
    """Download the adapter files of a pinned revision into `dest`, verify the manifest hash."""
    listing = source.list_files(repo, revision)
    picked = [(p, s) for p, s in listing if is_adapter_file(p, s)]
    if len(picked) > ADAPTER_MAX_FILES:
        raise AdapterError(f"{len(picked)} adapter files (max {ADAPTER_MAX_FILES})")
    files: dict[str, bytes] = {}
    for path, _size in picked:
        data = source.read_file(repo, revision, path)
        if len(data) > ADAPTER_MAX_FILE_BYTES:
            continue
        files[path] = data
    _check_limits(files)
    manifest = adapter_manifest(files)
    got = manifest_sha256(manifest)
    if expect_manifest is not None and got != expect_manifest:
        raise AdapterError(
            f"adapter manifest {got} != committed {expect_manifest} (files changed or missing)"
        )
    dest.mkdir(parents=True, exist_ok=True)
    for path, data in files.items():
        out = dest / path
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
    return FetchedAdapter(directory=dest, files=files, manifest=manifest, manifest_sha256=got)


def summarize(files: Iterable[str]) -> str:
    names: Sequence[str] = sorted(files)
    return ", ".join(names[:12]) + (f" (+{len(names) - 12})" if len(names) > 12 else "")
