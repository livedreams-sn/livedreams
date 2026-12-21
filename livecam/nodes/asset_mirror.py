"""Validator-side artifact mirror: every miner artifact is cached once in the validator's bucket.

Why: installing a miner's model on a freshly rented node from its public sources (Hugging Face weights, a
Docker Hub image, GitHub code, PyPI) costs most of an evaluation and depends on those services' speed from
the node (realita-fp8-8x: 28-30 min on a good node, > 95 min of HF download alone on a slow one). The
validator instead keeps a copy of every artifact it evaluates in its own bucket (Cloudflare R2: egress is
free), once per content hash, and every node rented for that artifact pulls it from there with many parallel
streams through presigned URLs (nodes never see bucket credentials).

Layout under `<prefix>` (= `models/<artifact>/<content-hash[:16]>`):
  manifest.json     written last (its presence = the mirror is complete): files with size, sha256, mode,
                    mtime and the sha256 of every fixed-size chunk, `content_hash` over (path, size, sha256)
  chunks/<sha256>   content-addressed chunks (default 64 MiB): immutable, retried and verified one by one;
                    stored zlib-compressed when that saves >= 5 % (`encodings`; FP8 weights ~17 %)

Adapter contract (`model.json`):
  "assets": [{"name": "realita-fp8", "prefix": "models/realita-fp8/<hash>", "dest": "/var/lib/docker/lcdata"}]
The evaluator (`LiumRemoteEvaluator._fetch_assets`) reads the manifest, presigns a GET per chunk into
`<remote>/assets/<name>.json` and runs `livecam/nodes/asset_node.py fetch` on the node before the adapter's
`setup.sh`. The fetcher writes `<dest>/.assets/<name>.complete` (the content hash) only after every chunk
verified; `setup.sh` takes its fast path when that marker exists and falls back to the public sources (e.g.
Hugging Face) otherwise. No mirror in the bucket → nothing is fetched and the adapter's fallback runs.

In production the mirrored object is the miner's sealed artifact (weights + ready image), mirrored once per
artifact hash when the miner commits it; `sim/tools/mirror_model_to_r2.py` builds such a mirror from files
already on a node (or local files). The transfer is the validator's job, so a failed or too slow fetch is an
infrastructure fault (retry on another node), never the miner's.
"""

from __future__ import annotations

import hashlib
import json
import re
import shlex
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

MANIFEST_NAME = "manifest.json"
CODECS = ("zlib",)  # per-chunk transfer encodings the node fetcher decodes (stdlib only)
CHUNKS_DIR = "chunks"
DEFAULT_STREAMS = 32
NODE_SCRIPT = "code/livecam/nodes/asset_node.py"  # inside the node bundle pushed by the evaluator
ASSET_DEST_ROOTS = ("/var/lib/docker/",)  # plus the evaluator's remote root
_NAME = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_SHA = re.compile(r"^[0-9a-f]{64}$")


class AssetSpec(BaseModel):
    """One mirrored asset set an adapter declares in `model.json` `assets`."""

    model_config = ConfigDict(extra="forbid")

    name: str
    prefix: str  # bucket key prefix holding manifest.json + chunks/
    dest: str  # absolute directory on the node the manifest's relative paths land in
    streams: int = Field(default=DEFAULT_STREAMS, ge=1, le=128)
    first: list[str] = Field(default_factory=list)  # paths/prefixes fetched first (e.g. the image to load)

    @field_validator("name")
    @classmethod
    def _name(cls, v: str) -> str:
        if not _NAME.match(v):
            raise ValueError(f"asset name must match {_NAME.pattern}: {v!r}")
        return v

    @field_validator("prefix")
    @classmethod
    def _prefix(cls, v: str) -> str:
        v = v.strip("/")
        if not v or ".." in v.split("/") or "\\" in v:
            raise ValueError(f"unsafe asset prefix: {v!r}")
        return v

    @field_validator("dest")
    @classmethod
    def _dest(cls, v: str) -> str:
        if not v.startswith("/") or ".." in v.split("/") or "\\" in v:
            raise ValueError(f"asset dest must be an absolute path without '..': {v!r}")
        return v.rstrip("/") or "/"

    def dest_allowed(self, remote_root: str) -> bool:
        d = self.dest + "/"
        return any(d.startswith(r) for r in (*ASSET_DEST_ROOTS, remote_root.rstrip("/") + "/"))


class MirrorFile(BaseModel):
    model_config = ConfigDict(extra="ignore")

    path: str
    size: int = Field(ge=0)
    sha256: str
    chunks: list[str]
    mode: int = 0o644
    mtime_ns: int | None = None  # restored on the node: caches keyed on (path, size, mtime) stay valid

    @field_validator("path")
    @classmethod
    def _path(cls, v: str) -> str:
        parts = v.split("/")
        if not v or "\\" in v or v.startswith("/") or any(p in ("", ".", "..") for p in parts):
            raise ValueError(f"unsafe manifest path: {v!r}")
        if parts[0] == ".assets":
            raise ValueError(f"manifest path inside the fetcher's .assets/: {v!r}")
        return v

    @field_validator("sha256")
    @classmethod
    def _sha(cls, v: str) -> str:
        if not _SHA.match(v):
            raise ValueError(f"not a sha256: {v!r}")
        return v

    @field_validator("chunks")
    @classmethod
    def _chunks(cls, v: list[str]) -> list[str]:
        if not v or any(not _SHA.match(c) for c in v):
            raise ValueError("chunks must be a non-empty list of sha256")
        return v


class MirrorManifest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    version: int = 1
    name: str = ""
    chunk_size: int = Field(gt=0)
    content_hash: str = ""
    created_at: str = ""
    source: dict[str, Any] = Field(default_factory=dict)
    files: list[MirrorFile]
    # chunk sha256 → transfer encoding of its object ("zlib"); absent = stored raw. The sha is always of the
    # decoded bytes, so verification on the node does not depend on the encoding.
    encodings: dict[str, str] = Field(default_factory=dict)
    stored_bytes: int = 0  # bytes in the bucket (= what a node downloads)

    @property
    def total_bytes(self) -> int:
        return sum(f.size for f in self.files)

    def chunk_shas(self) -> list[str]:
        """Distinct chunk hashes in file order."""
        seen: dict[str, None] = {}
        for f in self.files:
            for c in f.chunks:
                seen.setdefault(c, None)
        return list(seen)

    def check(self) -> None:
        """Chunk counts must match sizes and the stored content hash must match the files."""
        for f in self.files:
            want = max(1, -(-f.size // self.chunk_size))
            if len(f.chunks) != want:
                raise ValueError(f"{f.path}: {len(f.chunks)} chunks for {f.size} B (chunk {self.chunk_size})")
        if self.content_hash != manifest_hash(self.files):
            raise ValueError("manifest content_hash does not match its files")
        known = set(self.chunk_shas())
        for sha, codec in self.encodings.items():
            if sha not in known or codec not in CODECS:
                raise ValueError(f"bad encoding {codec!r} for chunk {sha[:12]}")


def manifest_hash(files: Sequence[MirrorFile] | Sequence[Mapping[str, Any]]) -> str:
    """sha256 over the sorted (path, size, sha256) triples: the artifact's identity (chunking aside)."""
    rows = []
    for f in files:
        d = f.model_dump() if isinstance(f, MirrorFile) else dict(f)
        rows.append([str(d["path"]), int(d["size"]), str(d["sha256"])])
    rows.sort()
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def manifest_key(prefix: str) -> str:
    return f"{prefix.strip('/')}/{MANIFEST_NAME}"


def chunk_key(prefix: str, sha: str) -> str:
    return f"{prefix.strip('/')}/{CHUNKS_DIR}/{sha}"


def load_manifest(store: Any, prefix: str) -> MirrorManifest | None:
    """The mirror's manifest, or None when the bucket holds no (complete) mirror under prefix."""
    try:
        raw = store.get_bytes(manifest_key(prefix))
    except FileNotFoundError:
        return None
    man = MirrorManifest.model_validate(json.loads(raw))
    man.check()
    return man


def fetch_spec(
    manifest: MirrorManifest, name: str, presign_get: Callable[[str], str], prefix: str
) -> dict[str, Any]:
    """Spec file for `asset_node.py fetch`: the manifest (renamed to the adapter's asset name, so the marker
    is `<dest>/.assets/<name>.complete`) and one presigned GET URL per distinct chunk."""
    man = manifest.model_dump()
    man["name"] = name
    urls = {sha: presign_get(chunk_key(prefix, sha)) for sha in manifest.chunk_shas()}
    return {"manifest": man, "urls": urls}


def node_fetch_command(
    remote_root: str, spec_path: str, dest: str, streams: int, *, first: Sequence[str] = ()
) -> str:
    """Shell for the node: the stdlib fetcher under the host's python3 (else the harness venv's)."""
    script = f"{remote_root}/{NODE_SCRIPT}"
    q = shlex.quote
    cmd = (
        f"PY=$(command -v python3 || echo {q(remote_root + '/hvenv/bin/python')}); "
        f"mkdir -p {q(dest)} && $PY -I {q(script)} fetch --dest {q(dest)} --spec {q(spec_path)} "
        f"--streams {int(streams)}"
    )
    if first:
        cmd += " --first " + " ".join(q(f) for f in first)
    return cmd


def parse_done(out: str) -> dict[str, Any] | None:
    """The `ASSETS_DONE {...}` summary line of a push/fetch run, or None."""
    for line in reversed(out.splitlines()):
        if line.startswith("ASSETS_DONE "):
            try:
                data = json.loads(line[len("ASSETS_DONE ") :])
            except ValueError:
                return None
            return data if isinstance(data, dict) else None
    return None


def parse_assets(raw: Any) -> tuple[AssetSpec, ...]:
    """`model.json` `assets` → specs (a missing or empty list = no mirror)."""
    if not raw:
        return ()
    if not isinstance(raw, list):
        raise ValueError("model.json assets must be a list")
    specs = tuple(AssetSpec.model_validate(a) for a in raw)
    names = [s.name for s in specs]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate asset names: {names}")
    return specs
