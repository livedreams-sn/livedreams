"""WP5 GPU hardware verification via nvidia-smi against declared GpuSetup (TZ §7.4, §9 #6)."""

from __future__ import annotations

import re
from dataclasses import dataclass

from livecam.common.schemas import GpuSetup
from livecam.obs.logger import ObsLogger

MIN_VRAM_GB = 16.0
_NVLINK_TOKEN_RE = re.compile(r"\bNV\d+\b")
_QUALIFIER_TOKENS = frozenset(
    {"max-q", "maxq", "ti", "super", "mobile", "laptop", "server", "workstation", "sxm", "pcie", "nvl"}
)


@dataclass(frozen=True)
class GpuDeviceInfo:
    name: str
    memory_mib: float
    driver_version: str
    power_limit_w: float | None = None
    memory_used_mib: float | None = None  # 5th column when queried: memory in use before the miner's code

    @property
    def memory_gb(self) -> float:
        return round(self.memory_mib / 1024.0, 2)


@dataclass(frozen=True)
class GpuInventory:
    devices: tuple[GpuDeviceInfo, ...]
    interconnect: str = "pcie"  # "nvlink" | "pcie"

    @property
    def count(self) -> int:
        return len(self.devices)


@dataclass(frozen=True)
class GpuVerificationResult:
    ok: bool
    reason: str
    inventory: GpuInventory


def normalize_gpu_name(name: str) -> str:
    """Normalize vendor prefixes ('NVIDIA', 'GeForce') while preserving exact SKU tokens."""
    cleaned = re.sub(r"\s+", " ", name.strip()).lower()
    for prefix in ("nvidia geforce ", "nvidia ", "geforce "):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :].strip()
    return cleaned


def _models_match(declared: str, actual: str) -> bool:
    """Strict GPU SKU match that allows vendor prefix differences but rejects SKU swaps."""
    d_norm = normalize_gpu_name(declared)
    a_norm = normalize_gpu_name(actual)
    if not d_norm or not a_norm:
        return False
    if d_norm == a_norm:
        return True
    d_tokens = set(d_norm.split())
    a_tokens = set(a_norm.split())
    # Reject any conflicting qualifier (e.g. Max-Q vs Server Edition, Ti vs non-Ti, SXM vs PCIe)
    d_quals = d_tokens & _QUALIFIER_TOKENS
    a_quals = a_tokens & _QUALIFIER_TOKENS
    if d_quals != a_quals:
        return False
    # Allow declared base name to be an exact token subset when driver appends e.g. memory/edition
    # (e.g., declared "H100 80GB HBM3" vs actual "H100 80GB HBM3" or "H200" vs "H200 141GB HBM3e")
    return d_tokens.issubset(a_tokens) and len(d_tokens) >= 1


def parse_nvidia_smi_csv(stdout: str) -> tuple[GpuDeviceInfo, ...]:
    """Parse nvidia-smi CSV output (name, memory.total, driver_version, power.limit[, memory.used])."""
    devices: list[GpuDeviceInfo] = []
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            raise ValueError(f"Unexpected nvidia-smi CSV line: {line!r}")
        name = parts[0]
        mem_mib = float(parts[1].split()[0])
        driver = parts[2]
        power_w: float | None = None
        if len(parts) >= 4:
            raw_p = parts[3].strip()
            if raw_p and "n/a" not in raw_p.lower():
                try:
                    power_w = float(raw_p.split()[0])
                except ValueError:
                    power_w = None
        used_mib: float | None = None
        if len(parts) >= 5:
            try:
                used_mib = float(parts[4].split()[0])
            except (ValueError, IndexError):
                used_mib = None
        devices.append(
            GpuDeviceInfo(
                name=name,
                memory_mib=mem_mib,
                driver_version=driver,
                power_limit_w=power_w,
                memory_used_mib=used_mib,
            )
        )
    return tuple(devices)


def parse_nvidia_smi_topo(stdout: str) -> str:
    """Detect whether `nvidia-smi topo -m` reports active NVLink between GPUs."""
    for line in stdout.splitlines():
        stripped = line.strip()
        if stripped.startswith("GPU") and _NVLINK_TOKEN_RE.search(stripped):
            return "nvlink"
    return "pcie"


def verify_gpu_against_setup(
    inventory: GpuInventory,
    setup: GpuSetup,
    *,
    min_vram_gb: float = MIN_VRAM_GB,
    logger: ObsLogger | None = None,
    node_id: str | None = None,
) -> GpuVerificationResult:
    """Verify actual node GPU hardware matches the miner's declared GpuSetup."""
    if inventory.count < setup.gpu_count:
        res = GpuVerificationResult(
            ok=False,
            reason=f"GPU count mismatch: found {inventory.count}, declared {setup.gpu_count}",
            inventory=inventory,
        )
        _log_mismatch(logger, setup, inventory, res.reason, node_id=node_id)
        return res

    for idx, dev in enumerate(inventory.devices[: setup.gpu_count]):
        if not _models_match(setup.gpu_model, dev.name):
            res = GpuVerificationResult(
                ok=False,
                reason=(f"GPU[{idx}] model mismatch: actual={dev.name!r}, declared={setup.gpu_model!r}"),
                inventory=inventory,
            )
            _log_mismatch(logger, setup, inventory, res.reason, node_id=node_id)
            return res
        if dev.memory_gb < min_vram_gb - 0.5:
            res = GpuVerificationResult(
                ok=False,
                reason=f"GPU[{idx}] VRAM {dev.memory_gb} GB < minimum {min_vram_gb} GB",
                inventory=inventory,
            )
            _log_mismatch(logger, setup, inventory, res.reason, node_id=node_id)
            return res

    if setup.interconnect == "nvlink" and setup.gpu_count > 1 and inventory.interconnect != "nvlink":
        res = GpuVerificationResult(
            ok=False,
            reason=f"Interconnect mismatch: declared nvlink, detected {inventory.interconnect}",
            inventory=inventory,
        )
        _log_mismatch(logger, setup, inventory, res.reason, node_id=node_id)
        return res

    driver = inventory.devices[0].driver_version if inventory.devices else "unknown"
    res = GpuVerificationResult(
        ok=True,
        reason=(
            f"verified {setup.gpu_count}x {inventory.devices[0].name} "
            f"({inventory.devices[0].memory_gb} GB, driver {driver}, {inventory.interconnect})"
        ),
        inventory=inventory,
    )
    if logger is not None:
        logger.log(
            "nodes",
            "nodes.gpu.verified",
            node_id=node_id,
            reason=res.reason,
            inputs={
                "gpu_model": inventory.devices[0].name,
                "gpu_count": setup.gpu_count,
                "interconnect": inventory.interconnect,
                "driver_version": driver,
            },
        )
    return res


def _log_mismatch(
    logger: ObsLogger | None,
    setup: GpuSetup,
    inventory: GpuInventory,
    reason: str,
    *,
    node_id: str | None,
) -> None:
    if logger is None:
        return
    logger.log(
        "nodes",
        "nodes.gpu.mismatch",
        level="error",
        node_id=node_id,
        reason=reason,
        inputs={
            "expected_model": setup.gpu_model,
            "expected_count": setup.gpu_count,
            "actual_models": [d.name for d in inventory.devices],
            "actual_count": inventory.count,
        },
    )
