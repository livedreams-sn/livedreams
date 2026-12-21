"""Envelope encryption and sharding for miner artifacts (ADR-001).

Design:
- Each artifact is encrypted with a fresh random 32-byte DEK using AES-256-GCM per shard.
- The 32-byte DEK is wrapped to the validator's X25519 public key (ephemeral ECDH + HKDF-SHA256 +
  AES-256-GCM), bound to `artifact_hash` via AAD.
- The orchestrator on the trusted VPS unwraps ONLY the single artifact's 32-byte DEK and sends
  that DEK to the rented Lium node. The validator private key never leaves the VPS.
- Inside shard 0 (bound via AAD), the miner's `hotkey` and `payload_sig` are authenticated so
  another miner cannot copy a sealed HF repo and front-run the commit.
"""

from __future__ import annotations

import base64
import hashlib
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import (
    X25519PrivateKey,
    X25519PublicKey,
)
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from livecam.common.hashing import canonical_json, sha256_bytes, sha256_file
from livecam.common.schemas import ArtifactManifest, ArtifactShard, WrappedDEK

DEK_BYTES = 32
NONCE_BYTES = 12
# AES-GCM in `cryptography` takes at most 2**31 - 1 bytes per call (encrypt: plaintext, decrypt: ciphertext
# + 16-byte tag), so one shard holds at most MAX_SHARD_BYTES of plaintext. The old 8 GiB default failed on any
# file >= 2 GiB (`OverflowError`, docs/ops/edge-cases.md §3); 1.5 GiB was verified on a 14.7 GB artifact.
GCM_TAG_BYTES = 16
MAX_GCM_INPUT_BYTES = (1 << 31) - 1
MAX_SHARD_BYTES = MAX_GCM_INPUT_BYTES - GCM_TAG_BYTES
DEFAULT_SHARD_BYTES = 1536 * 1024 * 1024  # 1.5 GiB: ~100 shards for the 150 GiB artifact cap (max 256)
_HKDF_INFO = b"livecam-v2-dek-wrap"


@dataclass(frozen=True)
class ValidatorKeypair:
    private_key: X25519PrivateKey
    public_key: X25519PublicKey

    @property
    def public_bytes(self) -> bytes:
        return self.public_key.public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )

    @property
    def private_bytes(self) -> bytes:
        return self.private_key.private_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PrivateFormat.Raw,
            encryption_algorithm=serialization.NoEncryption(),
        )

    @property
    def fingerprint(self) -> str:
        return sha256_bytes(self.public_bytes)[:16]


def generate_validator_keypair() -> ValidatorKeypair:
    priv = X25519PrivateKey.generate()
    return ValidatorKeypair(private_key=priv, public_key=priv.public_key())


def public_key_from_bytes(raw: bytes) -> X25519PublicKey:
    return X25519PublicKey.from_public_bytes(raw)


def private_key_from_bytes(raw: bytes) -> X25519PrivateKey:
    return X25519PrivateKey.from_private_bytes(raw)


def pubkey_fingerprint(pub: X25519PublicKey) -> str:
    raw = pub.public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    return sha256_bytes(raw)[:16]


def _derive_kek(shared_secret: bytes, eph_pub: bytes, val_pub: bytes) -> bytes:
    hkdf = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=eph_pub + val_pub,
        info=_HKDF_INFO,
    )
    return hkdf.derive(shared_secret)


def wrap_dek(
    dek: bytes,
    validator_pubkey: X25519PublicKey,
    *,
    artifact_hash: str,
    hotkey: str,
) -> WrappedDEK:
    """Wrap a 32-byte DEK to the validator's X25519 public key."""
    if len(dek) != DEK_BYTES:
        raise ValueError(f"DEK must be {DEK_BYTES} bytes")
    eph_priv = X25519PrivateKey.generate()
    eph_pub_bytes = eph_priv.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    val_pub_bytes = validator_pubkey.public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    shared = eph_priv.exchange(validator_pubkey)
    kek = _derive_kek(shared, eph_pub_bytes, val_pub_bytes)
    nonce = os.urandom(NONCE_BYTES)
    aad = f"{artifact_hash}|{hotkey}".encode()
    ct = AESGCM(kek).encrypt(nonce, dek, aad)
    return WrappedDEK(
        validator_pubkey_fp=sha256_bytes(val_pub_bytes)[:16],
        ephemeral_pubkey_b64=base64.b64encode(eph_pub_bytes).decode("ascii"),
        nonce_b64=base64.b64encode(nonce).decode("ascii"),
        ciphertext_b64=base64.b64encode(ct).decode("ascii"),
    )


def unwrap_dek(
    wrapped: WrappedDEK,
    validator_privkey: X25519PrivateKey,
    *,
    artifact_hash: str,
    hotkey: str,
) -> bytes:
    """Unwrap a 32-byte DEK on the trusted VPS using the validator's X25519 private key."""
    val_pub_bytes = validator_privkey.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    fp = sha256_bytes(val_pub_bytes)[:16]
    if wrapped.validator_pubkey_fp != fp:
        raise ValueError(
            f"Validator key fingerprint mismatch: manifest={wrapped.validator_pubkey_fp} != local={fp}"
        )
    eph_pub_bytes = base64.b64decode(wrapped.ephemeral_pubkey_b64)
    nonce = base64.b64decode(wrapped.nonce_b64)
    ct = base64.b64decode(wrapped.ciphertext_b64)
    eph_pub = X25519PublicKey.from_public_bytes(eph_pub_bytes)
    shared = validator_privkey.exchange(eph_pub)
    kek = _derive_kek(shared, eph_pub_bytes, val_pub_bytes)
    aad = f"{artifact_hash}|{hotkey}".encode()
    dek = AESGCM(kek).decrypt(nonce, ct, aad)
    if len(dek) != DEK_BYTES:
        raise ValueError("Unwrapped DEK has invalid length")
    return dek


def _shard_aad(artifact_hash: str, hotkey: str, payload_sig: str, shard_idx: int) -> bytes:
    return f"{artifact_hash}|{hotkey}|{payload_sig}|{shard_idx}".encode()


def seal_file(
    source_file: Path,
    output_dir: Path,
    *,
    validator_pubkey: X25519PublicKey,
    hotkey: str,
    signer: Callable[[str], str],
    shard_size_bytes: int = DEFAULT_SHARD_BYTES,
    base_image_digest: str | None = None,
    delta_bytes: int | None = None,
) -> tuple[ArtifactManifest, str]:
    """Encrypt a plaintext archive into sharded ciphertext + manifest.json.

    Returns `(manifest, manifest_sha256)` where `manifest_sha256` is `'sha256:<hex>'`.
    """
    if not 0 < shard_size_bytes <= MAX_SHARD_BYTES:
        raise ValueError(
            f"shard_size_bytes must be in 1..{MAX_SHARD_BYTES} (AES-GCM limit), got {shard_size_bytes}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_hash = f"sha256:{sha256_file(source_file)}"
    plaintext_bytes = source_file.stat().st_size
    payload_sig = signer(artifact_hash)
    dek = os.urandom(DEK_BYTES)
    aes = AESGCM(dek)

    shards: list[ArtifactShard] = []
    total_cipher = 0
    with source_file.open("rb") as src:
        idx = 0
        while True:
            chunk = src.read(shard_size_bytes)
            if not chunk:
                break
            nonce = os.urandom(NONCE_BYTES)
            aad = _shard_aad(artifact_hash, hotkey, payload_sig, idx)
            ct = aes.encrypt(nonce, chunk, aad)
            shard_name = f"artifact.part{idx:04d}.sealed"
            shard_path = output_dir / shard_name
            shard_path.write_bytes(ct)
            shards.append(
                ArtifactShard(
                    name=shard_name,
                    size_bytes=len(ct),
                    sha256=sha256_bytes(ct),
                    nonce_b64=base64.b64encode(nonce).decode("ascii"),
                )
            )
            total_cipher += len(ct)
            idx += 1

    wrapped = wrap_dek(dek, validator_pubkey, artifact_hash=artifact_hash, hotkey=hotkey)
    manifest = ArtifactManifest(
        hotkey=hotkey,
        artifact_hash=artifact_hash,
        plaintext_bytes=plaintext_bytes,
        total_bytes=total_cipher,
        shards=shards,
        wrapped_dek=wrapped,
        payload_sig=payload_sig,
        base_image_digest=base_image_digest,
        delta_bytes=delta_bytes,
    )
    manifest_bytes = canonical_json(manifest.model_dump(mode="json"))
    (output_dir / "manifest.json").write_bytes(manifest_bytes)
    manifest_sha = f"sha256:{sha256_bytes(manifest_bytes)}"
    return manifest, manifest_sha


def unseal_shards(
    sealed_dir: Path,
    manifest: ArtifactManifest,
    output_file: Path,
    *,
    dek: bytes,
    expected_hotkey: str,
    verify_sig: Callable[[str, str, str], bool],
) -> str:
    """Decrypt sharded artifact using ONLY the single-artifact DEK (runs on Lium node).

    Verifies hotkey ownership, payload_sig, every shard SHA-256 + GCM tag, and final plaintext
    artifact_hash. Raises ValueError on any integrity or ownership violation.
    """
    if manifest.hotkey != expected_hotkey:
        raise ValueError(
            f"Manifest hotkey {manifest.hotkey} != committing hotkey {expected_hotkey}"
        )
    if not verify_sig(expected_hotkey, manifest.artifact_hash, manifest.payload_sig):
        raise ValueError("Invalid payload_sig for committing hotkey")
    if len(dek) != DEK_BYTES:
        raise ValueError("Invalid DEK length")

    aes = AESGCM(dek)
    hasher = hashlib.sha256()
    output_file.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with output_file.open("wb") as out:
        for idx, shard in enumerate(manifest.shards):
            shard_path = sealed_dir / shard.name
            if shard.size_bytes > MAX_GCM_INPUT_BYTES:  # checked before reading the shard into RAM
                raise ValueError(f"Shard {shard.name} exceeds the AES-GCM shard limit: {shard.size_bytes} B")
            if not shard_path.is_file():
                raise FileNotFoundError(f"Missing shard: {shard.name}")
            ct = shard_path.read_bytes()
            if len(ct) != shard.size_bytes:
                raise ValueError(f"Shard {shard.name} size mismatch")
            if sha256_bytes(ct) != shard.sha256:
                raise ValueError(f"Shard {shard.name} sha256 mismatch")
            nonce = base64.b64decode(shard.nonce_b64)
            aad = _shard_aad(manifest.artifact_hash, expected_hotkey, manifest.payload_sig, idx)
            pt = aes.decrypt(nonce, ct, aad)
            out.write(pt)
            hasher.update(pt)
            written += len(pt)

    actual_hash = f"sha256:{hasher.hexdigest()}"
    if written != manifest.plaintext_bytes or actual_hash != manifest.artifact_hash:
        output_file.unlink(missing_ok=True)
        raise ValueError(
            f"Plaintext integrity mismatch: got {actual_hash} ({written} B), "
            f"expected {manifest.artifact_hash} ({manifest.plaintext_bytes} B)"
        )
    return actual_hash
