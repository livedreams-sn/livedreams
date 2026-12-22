"""ObjectStore abstraction with LocalFSStore (dev/CI) and R2Store (Cloudflare R2)."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Literal, Protocol

from livecam.common.config import Settings


class ObjectStore(Protocol):
    """Minimal S3-like key-value object storage contract."""

    def put_bytes(self, key: str, data: bytes, *, content_type: str = "application/octet-stream") -> str:
        """Persist bytes under key and return its URI."""
        ...

    def get_bytes(self, key: str) -> bytes:
        """Read bytes stored under key; raises FileNotFoundError if absent."""
        ...

    def exists(self, key: str) -> bool:
        """Return True if key exists."""
        ...

    def head_size(self, key: str) -> int:
        """Return byte length of key; raises FileNotFoundError if absent."""
        ...

    def delete(self, key: str) -> None:
        """Delete key if it exists."""
        ...

    def list_prefix(self, prefix: str = "") -> list[str]:
        """List all keys starting with prefix in sorted order."""
        ...


class PresigningStore(ObjectStore, Protocol):
    """ObjectStore that can hand out short-lived URLs (GPU nodes never see storage credentials)."""

    def presign_get(self, key: str, *, expires_s: int = 6 * 3600) -> str: ...

    def presign_put(self, key: str, *, expires_s: int = 6 * 3600) -> str: ...


DEFAULT_PRESIGN_EXPIRES_S = 6 * 3600
MAX_PRESIGN_EXPIRES_S = 7 * 24 * 3600  # SigV4 limit


def _normalize_key(key: str) -> str:
    clean = key.lstrip("/")
    if not clean or ".." in Path(clean).parts or "\\" in clean:
        raise ValueError(f"Unsafe storage key: {key!r}")
    return clean


class LocalFSStore:
    """Filesystem-backed ObjectStore with atomic writes for local dev and CI."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        clean = _normalize_key(key)
        target = (self.root / clean).resolve()
        if self.root not in target.parents and target != self.root:
            raise ValueError(f"Key escapes store root: {key!r}")
        return target

    def put_bytes(
        self, key: str, data: bytes, *, content_type: str = "application/octet-stream"
    ) -> str:
        _ = content_type
        target = self._path(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=".tmp_")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            os.replace(tmp_name, target)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
        return f"file://{target}"

    def get_bytes(self, key: str) -> bytes:
        target = self._path(key)
        if not target.is_file():
            raise FileNotFoundError(key)
        return target.read_bytes()

    def exists(self, key: str) -> bool:
        return self._path(key).is_file()

    def head_size(self, key: str) -> int:
        target = self._path(key)
        if not target.is_file():
            raise FileNotFoundError(key)
        return target.stat().st_size

    def delete(self, key: str) -> None:
        target = self._path(key)
        if target.is_file():
            target.unlink()

    def list_prefix(self, prefix: str = "") -> list[str]:
        clean_prefix = prefix.lstrip("/")
        results: list[str] = []
        for path in self.root.rglob("*"):
            if path.is_file() and not path.name.startswith(".tmp_"):
                rel = path.relative_to(self.root).as_posix()
                if rel.startswith(clean_prefix):
                    results.append(rel)
        return sorted(results)

    def presign_get(self, key: str, *, expires_s: int = DEFAULT_PRESIGN_EXPIRES_S) -> str:
        """Local stand-in for a presigned GET (tests/dev): a file:// URL of the object."""
        _check_expiry(expires_s)
        return self._path(key).as_uri()

    def presign_put(self, key: str, *, expires_s: int = DEFAULT_PRESIGN_EXPIRES_S) -> str:
        _check_expiry(expires_s)
        target = self._path(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        return target.as_uri()


def _check_expiry(expires_s: int) -> None:
    if not (1 <= expires_s <= MAX_PRESIGN_EXPIRES_S):
        raise ValueError(f"presign expiry must be 1..{MAX_PRESIGN_EXPIRES_S} s, got {expires_s}")


class R2Store:
    """Cloudflare R2 (S3-compatible) ObjectStore; `endpoint_url` targets any other S3-compatible store."""

    def __init__(
        self,
        *,
        account_id: str,
        access_key_id: str,
        secret_access_key: str,
        bucket: str,
        endpoint_url: str | None = None,
        region: str = "auto",
    ) -> None:
        if not (account_id or endpoint_url) or not access_key_id or not secret_access_key:
            raise ValueError(
                "R2Store requires account_id (or endpoint_url), access_key_id, and secret_access_key"
            )
        import boto3
        from botocore.config import Config

        self.bucket = bucket
        self._client = boto3.client(
            "s3",
            endpoint_url=endpoint_url or f"https://{account_id}.r2.cloudflarestorage.com",
            aws_access_key_id=access_key_id,
            aws_secret_access_key=secret_access_key,
            region_name=region,
            config=Config(signature_version="s3v4", retries={"max_attempts": 5, "mode": "standard"}),
        )

    def put_bytes(
        self, key: str, data: bytes, *, content_type: str = "application/octet-stream"
    ) -> str:
        clean = _normalize_key(key)
        self._client.put_object(
            Bucket=self.bucket, Key=clean, Body=data, ContentType=content_type
        )
        return f"r2://{self.bucket}/{clean}"

    def get_bytes(self, key: str) -> bytes:
        clean = _normalize_key(key)
        try:
            resp = self._client.get_object(Bucket=self.bucket, Key=clean)
            body: bytes = resp["Body"].read()
            return body
        except self._client.exceptions.NoSuchKey as exc:
            raise FileNotFoundError(clean) from exc

    def exists(self, key: str) -> bool:
        try:
            self.head_size(key)
            return True
        except FileNotFoundError:
            return False

    def head_size(self, key: str) -> int:
        from botocore.exceptions import ClientError

        clean = _normalize_key(key)
        try:
            resp = self._client.head_object(Bucket=self.bucket, Key=clean)
            return int(resp["ContentLength"])
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "")
            if code in {"404", "NoSuchKey", "NotFound"}:
                raise FileNotFoundError(clean) from exc
            raise

    def delete(self, key: str) -> None:
        clean = _normalize_key(key)
        self._client.delete_object(Bucket=self.bucket, Key=clean)

    def presign_get(self, key: str, *, expires_s: int = DEFAULT_PRESIGN_EXPIRES_S) -> str:
        """Short-lived GET URL for a GPU node (tapes, portraits): the node never sees R2 credentials."""
        _check_expiry(expires_s)
        url: str = self._client.generate_presigned_url(
            "get_object", Params={"Bucket": self.bucket, "Key": _normalize_key(key)}, ExpiresIn=expires_s
        )
        return url

    def presign_put(self, key: str, *, expires_s: int = DEFAULT_PRESIGN_EXPIRES_S) -> str:
        """Short-lived PUT URL for a GPU node to upload one result object (recording, session result)."""
        _check_expiry(expires_s)
        url: str = self._client.generate_presigned_url(
            "put_object", Params={"Bucket": self.bucket, "Key": _normalize_key(key)}, ExpiresIn=expires_s
        )
        return url

    def upload_file(self, key: str, path: Path, *, content_type: str = "application/octet-stream") -> str:
        """Stream a local file (multipart for large recordings) without loading it into memory."""
        clean = _normalize_key(key)
        self._client.upload_file(str(path), self.bucket, clean, ExtraArgs={"ContentType": content_type})
        return f"r2://{self.bucket}/{clean}"

    def download_file(self, key: str, path: Path) -> None:
        clean = _normalize_key(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._client.download_file(self.bucket, clean, str(path))

    def list_prefix(self, prefix: str = "") -> list[str]:
        clean = prefix.lstrip("/")
        paginator = self._client.get_paginator("list_objects_v2")
        keys: list[str] = []
        for page in paginator.paginate(Bucket=self.bucket, Prefix=clean):
            for obj in page.get("Contents", []):
                keys.append(str(obj["Key"]))
        return sorted(keys)


BucketKind = Literal["artifacts", "public", "archive"]


def make_object_store(
    settings: Settings,
    *,
    bucket_kind: BucketKind = "artifacts",
    backend_override: Literal["local", "r2"] | None = None,
) -> ObjectStore:
    """Instantiate LocalFSStore or R2Store based on Settings and bucket role."""
    backend = backend_override or settings.storage_backend
    if backend == "local":
        return LocalFSStore(settings.store_dir / bucket_kind)
    bucket_map: dict[BucketKind, str] = {
        "artifacts": settings.r2_bucket_artifacts,
        "public": settings.r2_bucket_public,
        "archive": settings.r2_bucket_archive,
    }
    if not bucket_map[bucket_kind].strip():
        raise ValueError(f"no {bucket_kind} bucket configured: set R2_BUCKET_{bucket_kind.upper()}")
    return R2Store(
        account_id=settings.r2_account_id,
        access_key_id=settings.r2_access_key_id.get_secret_value(),
        secret_access_key=settings.r2_secret_access_key.get_secret_value(),
        bucket=bucket_map[bucket_kind],
        endpoint_url=settings.s3_endpoint_url or None,
        region=settings.s3_region or "auto",
    )
