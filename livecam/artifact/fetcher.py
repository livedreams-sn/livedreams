"""ArtifactFetcher abstraction for Hugging Face and local dev/CI (ADR-001)."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

from livecam.artifact.crypto import MAX_GCM_INPUT_BYTES, unwrap_dek
from livecam.common.hashing import sha256_bytes
from livecam.common.schemas import MAX_ARTIFACT_BYTES, ArtifactManifest, ChainCommitV2


@dataclass(frozen=True)
class PreflightResult:
    ok: bool
    manifest: ArtifactManifest | None = None
    dek: bytes | None = None
    error_code: str = ""
    reason: str = ""


class ArtifactFetcher(Protocol):
    """Transport interface for fetching manifest and shards from a miner repository."""

    def fetch_manifest_bytes(self, repo: str, revision: str) -> bytes:
        ...

    def head_shard_size(self, repo: str, revision: str, filename: str) -> int:
        ...

    def download_shard(self, repo: str, revision: str, filename: str, dest: Path) -> Path:
        ...


def run_preflight(
    fetcher: ArtifactFetcher,
    commit: ChainCommitV2,
    *,
    committing_hotkey: str,
    validator_privkey: X25519PrivateKey,
    max_bytes: int = MAX_ARTIFACT_BYTES,
) -> PreflightResult:
    """Validate remote artifact at zero GPU cost BEFORE renting a Lium node.

    Checks: manifest fetchability & SHA-256, schema validity, hotkey/hash/sig consistency,
    remote shard sizes <= max_bytes, and DEK unwrap using validator private key.
    """
    try:
        raw_manifest = fetcher.fetch_manifest_bytes(commit.hf_repo, commit.hf_revision)
    except Exception as exc:
        return PreflightResult(ok=False, error_code="manifest_unreachable", reason=str(exc))

    actual_manifest_hash = f"sha256:{sha256_bytes(raw_manifest)}"
    if actual_manifest_hash != commit.manifest_sha256:
        return PreflightResult(
            ok=False,
            error_code="manifest_hash_mismatch",
            reason=f"got {actual_manifest_hash}, expected {commit.manifest_sha256}",
        )

    try:
        manifest = ArtifactManifest.model_validate(json.loads(raw_manifest.decode("utf-8")))
    except Exception as exc:
        return PreflightResult(ok=False, error_code="manifest_invalid", reason=str(exc))

    if manifest.hotkey != committing_hotkey:
        return PreflightResult(
            ok=False,
            error_code="hotkey_mismatch",
            reason=f"manifest hotkey {manifest.hotkey} != {committing_hotkey}",
        )
    if manifest.artifact_hash != commit.artifact_hash:
        return PreflightResult(
            ok=False,
            error_code="artifact_hash_mismatch",
            reason=f"manifest {manifest.artifact_hash} != commit {commit.artifact_hash}",
        )
    if manifest.payload_sig != commit.payload_sig:
        return PreflightResult(
            ok=False,
            error_code="payload_sig_mismatch",
            reason="manifest payload_sig differs from on-chain commit",
        )
    if manifest.total_bytes > max_bytes:
        return PreflightResult(
            ok=False,
            error_code="artifact_too_large",
            reason=f"total_bytes {manifest.total_bytes} > limit {max_bytes}",
        )

    oversized = [s.name for s in manifest.shards if s.size_bytes > MAX_GCM_INPUT_BYTES]
    if oversized:  # cannot be decrypted (AES-GCM input limit): reject before any GPU or download time
        return PreflightResult(
            ok=False,
            error_code="shard_too_large",
            reason=f"{len(oversized)} shard(s) above {MAX_GCM_INPUT_BYTES} B, e.g. {oversized[0]}",
        )

    # Verify remote shard sizes match manifest before paying for GPU download time
    remote_total = 0
    for shard in manifest.shards:
        try:
            remote_size = fetcher.head_shard_size(commit.hf_repo, commit.hf_revision, shard.name)
        except Exception as exc:
            return PreflightResult(
                ok=False,
                error_code="shard_unreachable",
                reason=f"{shard.name}: {exc}",
            )
        if remote_size != shard.size_bytes:
            return PreflightResult(
                ok=False,
                error_code="shard_size_mismatch",
                reason=f"{shard.name}: remote={remote_size} != manifest={shard.size_bytes}",
            )
        remote_total += remote_size
        if remote_total > max_bytes:
            return PreflightResult(
                ok=False,
                error_code="artifact_too_large",
                reason=f"remote shards exceed {max_bytes}",
            )

    try:
        dek = unwrap_dek(
            manifest.wrapped_dek,
            validator_privkey,
            artifact_hash=commit.artifact_hash,
            hotkey=committing_hotkey,
        )
    except Exception as exc:
        return PreflightResult(ok=False, error_code="dek_unwrap_failed", reason=str(exc))

    return PreflightResult(ok=True, manifest=manifest, dek=dek, reason="preflight ok")


class LocalFileFetcher:
    """Offline ArtifactFetcher backed by `<root>/<repo>/<revision>/` for tests and dev."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()

    def _file(self, repo: str, revision: str, filename: str) -> Path:
        path = (self.root / repo / revision / filename).resolve()
        if self.root not in path.parents:
            raise ValueError("Path escapes LocalFileFetcher root")
        if not path.is_file():
            raise FileNotFoundError(str(path))
        return path

    def fetch_manifest_bytes(self, repo: str, revision: str) -> bytes:
        return self._file(repo, revision, "manifest.json").read_bytes()

    def head_shard_size(self, repo: str, revision: str, filename: str) -> int:
        return self._file(repo, revision, filename).stat().st_size

    def download_shard(self, repo: str, revision: str, filename: str, dest: Path) -> Path:
        src = self._file(repo, revision, filename)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        return dest


class HuggingFaceFetcher:
    """Production ArtifactFetcher pinning exact Hugging Face git revisions."""

    def __init__(self, token: str | None = None) -> None:
        self._token = token or None

    def fetch_manifest_bytes(self, repo: str, revision: str) -> bytes:
        from huggingface_hub import hf_hub_download

        local_path = hf_hub_download(
            repo_id=repo,
            filename="manifest.json",
            revision=revision,
            token=self._token,
        )
        return Path(local_path).read_bytes()

    def head_shard_size(self, repo: str, revision: str, filename: str) -> int:
        from huggingface_hub import get_hf_file_metadata, hf_hub_url

        url = hf_hub_url(repo_id=repo, filename=filename, revision=revision)
        meta = get_hf_file_metadata(url=url, token=self._token)
        if meta.size is None:
            raise ValueError(f"Could not determine remote size for {repo}@{revision}:{filename}")
        return int(meta.size)

    def download_shard(self, repo: str, revision: str, filename: str, dest: Path) -> Path:
        from huggingface_hub import hf_hub_download

        local_path = hf_hub_download(
            repo_id=repo,
            filename=filename,
            revision=revision,
            token=self._token,
        )
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local_path, dest)
        return dest
