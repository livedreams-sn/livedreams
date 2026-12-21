"""Deterministic hashing, canonical JSON, and Merkle root helpers."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

CHUNK_SIZE = 1024 * 1024  # 1 MiB


def sha256_bytes(data: bytes) -> str:
    """Return lowercase hex SHA-256 digest of bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_prefixed(data: bytes) -> str:
    """Return 'sha256:<hex>' digest of bytes."""
    return f"sha256:{sha256_bytes(data)}"


def sha256_file(path: Path) -> str:
    """Stream-hash a file without loading it into memory."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK_SIZE):
            h.update(chunk)
    return h.hexdigest()


def canonical_json(obj: Any) -> bytes:
    """Serialize an object to deterministic compact UTF-8 JSON bytes."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def merkle_root(hex_hashes: Sequence[str] | Iterable[str]) -> str:
    """Compute a deterministic SHA-256 Merkle root over hex leaf hashes.

    Empty input hashes to SHA-256 of empty bytes. Odd levels duplicate the last node.
    """
    leaves = [bytes.fromhex(h.removeprefix("sha256:")) for h in hex_hashes]
    if not leaves:
        return sha256_bytes(b"")
    level = [hashlib.sha256(b"\x00" + leaf).digest() for leaf in leaves]
    while len(level) > 1:
        if len(level) % 2 == 1:
            level.append(level[-1])
        next_level: list[bytes] = []
        for i in range(0, len(level), 2):
            next_level.append(hashlib.sha256(b"\x01" + level[i] + level[i + 1]).digest())
        level = next_level
    return level[0].hex()
