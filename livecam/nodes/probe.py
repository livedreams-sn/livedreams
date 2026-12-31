"""Node performance qualification probe (node script + validator decision) and the S8 host helpers.

The validator picks the Lium node, so a node that underperforms its GPU class must never count against the
miner: in the w9301 rerun the same Realita FP8 8x model ran at 10-11 engine fps on one JP node and 22-24 on
others; in w9401 a JP node that passed every GPU check downloaded the Realita weights from Hugging Face at
~10-20 MB/s and hit the 60-min setup timeout (good nodes install it in 21-26 min). Before any miner code
touches a rented node, `LiumRemoteEvaluator` pushes this file and runs it:

* static facts per GPU from nvidia-smi: name, driver, PCIe gen/width (current, max), power limit vs the
  default limit, max SM clock, temperature, persistence mode, active clock-event ("throttle") reasons, and
  `nvidia-smi topo -m`;
* about 20-40 s of micro-benchmarks, one process per GPU and every GPU at once (like a multi-GPU engine):
  sustained bf16 GEMM TFLOPS (CUDA events after warm-up), host<->device (pinned) and on-device copy bandwidth
  (one GPU at a time, so a narrow PCIe link shows), and on multi-GPU nodes NCCL all-reduce bus bandwidth over
  all GPUs (256 MB) plus all-to-all (the Ulysses sequence-parallel pattern); nvidia-smi is sampled during the
  load (SM clock, power draw, temperature, throttle reasons, PCIe link under traffic); a short CPU hash
  benchmark records the host CPU;
* network and disk qualification (stdlib only, before torch is imported): download throughput over several
  parallel HTTP range streams (like `hf download` / hf_xet and other multi-connection downloaders) for a few
  seconds per source — a validator-owned random object in the private S3/R2 bucket (presigned GET, the node
  never sees credentials) and a large public Hugging Face LFS/Xet file pinned by commit — with the
  time-to-first-byte; and the sequential write speed (incl. fsync) of the data disk adapters use
  (`/var/lib/docker` on Lium: weights and image layers land there, image extraction is disk-bound).

**Node side.** Only the standard library is imported at module level (torch inside the benchmark functions),
so the file runs verbatim with the image's torch, or with a pinned CUDA wheel in a throwaway venv cached under
the remote root (`probe_shell_script`). It prints the JSON report between `PROBE_BEGIN`/`PROBE_END` markers.

**Validator side.** `parse_probe_output` → `probe_metrics` → `qualify_node`: every metric of the reference
entry for the GPU model (median of calibration runs, docs/ops/node-probe-calibration.md) must be
>= `min_ratio` (0.80) x the reference; per-GPU metrics use the worst GPU of the node, all-reduce/all-to-all
are compared only against an entry for the same GPU count. Network and disk metrics are absolute floors
(`DEFAULT_NET_FLOORS`, MB/s), independent of the GPU model: an artifact's weights cost the same to fetch on
1x and 8x. A node that fails either check is an infra fault (retried on another node), never a miner fault.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import http.client
import json
import os
import platform
import random
import re
import shlex
import shutil
import ssl
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import zlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from livecam.common.schemas import GateOutcome

PROBE_VERSION = "node-probe-v3"
PROBE_BEGIN = "PROBE_BEGIN"
PROBE_END = "PROBE_END"
DEFAULT_MIN_RATIO = 0.80
DEFAULT_TORCH_SPEC = "torch==2.9.1"
DEFAULT_TORCH_INDEX = "https://download.pytorch.org/whl/cu128"

# ---------------------------------------------------------------------------------------------------------
# Reference table: per GPU model and GPU count, the median over calibration nodes of each node's median run
# (docs/ops/node-probe-calibration.md, 2026-12-20: 13 x 1x and 14 x 8x RTX 5090 Lium nodes, 2-3 runs each).
# Only the metrics listed in an entry are checked (>= min_ratio x reference).
# 1x: the GPU-bound metrics only; host<->device bandwidth splits by platform (PCIe gen4 ~28 GB/s, gen5 ~50-56)
#     and a single-GPU real-time miner moves ~70 MB/s of frames over it, so it is recorded, not qualified.
# 8x: consumer GPUs have no P2P, so NCCL goes through host memory: host bandwidth with all GPUs busy decides
#     multi-GPU speed. The 8x medians leave out one JP configuration (6 identical hosts, among them the
#     w9301-rerun node d5bd856d where Realita FP8 8x ran at 10-11 fps instead of 22-24): with it, the median
#     of a bimodal market falls inside the slow cluster (all-reduce 9.98 -> threshold 7.98 < 8.1). The median
#     of the upper half of all hosts gives the same values within 3 % (21.34 / 14.12 / 39.19).
# ---------------------------------------------------------------------------------------------------------
DEFAULT_REFERENCE: dict[str, dict[str, dict[str, float]]] = {
    "RTX 5090": {
        "1": {
            "matmul_tflops": 213.7,
            "d2d_gbps": 762.4,
        },
        "8": {
            "matmul_tflops": 217.8,
            "d2d_gbps": 754.8,
            "h2d_gbps": 55.1,
            "h2d_concurrent_gbps": 37.9,
            "allreduce_busbw_gbps": 21.25,
            "alltoall_busbw_gbps": 14.0,
        },
    },
    # 3 Lium nodes, 6 cards, 2026-12-31 (157-166 TFLOPS, 458-461 GB/s); collectives not calibrated
    "RTX 4090": {
        "1": {
            "matmul_tflops": 159.5,
            "d2d_gbps": 460.0,
        },
    },
}

# ---------------------------------------------------------------------------------------------------------
# Network and disk floors: absolute MB/s (1e6 B/s), any GPU model, keyed by GPU count (a node uses the entry
# with the smallest count >= its own). Calibration: docs/ops/node-probe-calibration.md §8 (2026-12-20, 17 Lium
# RTX 5090 nodes, 10 x 1x and 7 x 8x, incl. the w9401 node 63cc18dd at 6-8 MB/s, real `hf download` checks).
# The node's uplink is the bottleneck (R2 ~= HF on every node), so both sources share one floor and both must
# pass. Floor = install volume / setup budget: Realita FP8 8x (~115 GB) took 25.8 min at ~85 MB/s, so ~38 min
# at 60; vidu-mini 1x took 26-31 min at ~39 MB/s, so ~48 min at 25. Disk: sanity floor below every node seen.
# ---------------------------------------------------------------------------------------------------------
DEFAULT_NET_FLOORS: dict[str, dict[str, float]] = {
    "1": {"net_r2_mbps": 25.0, "net_hf_mbps": 25.0, "disk_write_mbps": 200.0},
    "8": {"net_r2_mbps": 60.0, "net_hf_mbps": 60.0, "disk_write_mbps": 200.0},
}
# Absolute CPU floors per GPU count (node-probe-v3, docs/ops/node-probe-calibration.md §9; 17 Lium RTX 5090
# nodes 2026-12-21): about half of the slowest normal node, so only outliers fail (a throttled 1x host
# compiled 10x slower: zlib 6.7 MB/s vs >= 31.9, Python 1.45 M/s vs >= 6.2 M/s). vCPUs: what the container
# may use.
DEFAULT_CPU_FLOORS: dict[str, dict[str, float]] = {
    "1": {"cpu_zlib_1t_mbps": 15.0, "cpu_py_1t_kops": 3000.0, "cpu_zlib_mt_mbps": 250.0, "cpu_vcpus": 8.0},
    "2": {"cpu_zlib_1t_mbps": 15.0, "cpu_py_1t_kops": 3000.0, "cpu_zlib_mt_mbps": 250.0, "cpu_vcpus": 12.0},
    "4": {"cpu_zlib_1t_mbps": 15.0, "cpu_py_1t_kops": 3000.0, "cpu_zlib_mt_mbps": 250.0, "cpu_vcpus": 24.0},
    "8": {"cpu_zlib_1t_mbps": 15.0, "cpu_py_1t_kops": 3000.0, "cpu_zlib_mt_mbps": 250.0, "cpu_vcpus": 32.0},
}
CPU_FLOOR_METRICS = ("cpu_zlib_1t_mbps", "cpu_py_1t_kops", "cpu_zlib_mt_mbps", "cpu_vcpus")
# Probe settings (pinned in the validator manifest): the HF file is the Realita FP8 DiT shard (34 GB, Xet),
# pinned by commit so it cannot change or move; the R2 object is uploaded once by the validator (random
# bytes).
HF_NET_TEST_URL = (
    "https://huggingface.co/lightx2v/SenseNova-Realita-V1.0-FP8/resolve/"
    "6c0af490d88369c89b195d3439b808a0121e83da/realita_dit_fp8.safetensors"
)
DEFAULT_NET_PROBE: dict[str, Any] = {
    "hf_url": HF_NET_TEST_URL,
    "r2_key": "probe/net-test-2g.bin",
    "r2_object_mb": 2048,
    "seconds": 10.0,  # per source
    "warmup_s": 2.0,  # excluded from the steady-state rate (TCP slow start, TLS, redirect)
    "streams": 16,
    "chunk_mb": 16,
    "disk_path": "/var/lib/docker",
    "disk_mb": 2048,
    "disk_max_s": 20.0,
}


def net_floors_for(floors: Mapping[str, Mapping[str, float]], gpu_count: int) -> dict[str, float]:
    """Floors for a node with `gpu_count` GPUs: the entry with the smallest GPU count >= the node's (a 2x-4x
    setup can hold a model of the 8x class), else the largest entry; {} if there is none."""
    counts = sorted(int(k) for k in floors if str(k).isdigit())
    if not counts:
        return {}
    c = next((c for c in counts if c >= gpu_count), counts[-1])
    return {k: float(v) for k, v in floors[str(c)].items()}


# floor key -> where the probe report keeps the measurement
NET_FLOOR_SOURCES: dict[str, tuple[str, str]] = {
    "net_r2_mbps": ("net", "r2"),
    "net_hf_mbps": ("net", "hf"),
    "disk_write_mbps": ("disk", ""),
}

# Metrics that are "higher is better" and can be qualified against a reference (all of them are).
METRIC_DESCRIPTIONS: dict[str, str] = {
    "matmul_tflops": "sustained bf16 GEMM TFLOPS (worst GPU, all GPUs loaded)",
    "h2d_gbps": "host->device pinned copy GB/s (worst GPU, one GPU at a time)",
    "d2h_gbps": "device->host pinned copy GB/s (worst GPU, one GPU at a time)",
    "d2d_gbps": "on-device copy GB/s (worst GPU)",
    "h2d_concurrent_gbps": "host->device GB/s per GPU with every GPU copying at once (worst GPU)",
    "allreduce_busbw_gbps": "NCCL all-reduce bus bandwidth GB/s, 256 MB, all GPUs",
    "alltoall_busbw_gbps": "NCCL all-to-all bus bandwidth GB/s, all GPUs",
    "power_limit_ratio": "power.limit / power.default_limit (worst GPU)",
    "pcie_gen": "PCIe link generation under traffic (worst GPU)",
    "pcie_width": "PCIe link width under traffic (worst GPU)",
    "sm_clock_ratio": "median SM clock under GEMM load / max SM clock (worst GPU)",
    "cpu_1t_mbps": "single-thread sha256 MB/s",
    "cpu_mt_mbps": "multi-process sha256 MB/s (up to 16 processes)",
    "cpu_zlib_1t_mbps": "single-thread zlib-6 compression MB/s (no SHA-NI shortcut)",
    "cpu_py_1t_kops": "single-thread pure-Python loop, thousand iterations/s",
    "cpu_zlib_mt_mbps": "multi-process zlib-6 compression MB/s (up to 16 processes)",
    "cpu_vcpus": "CPUs the container can use (affinity, capped by the cgroup quota)",
    "net_r2_mbps": "download MB/s from the validator's S3/R2 test object (parallel range streams, steady)",
    "net_hf_mbps": "download MB/s from a pinned Hugging Face LFS/Xet file (parallel range streams, steady)",
    "disk_write_mbps": "sequential write MB/s incl. fsync on the adapters' data disk (/var/lib/docker)",
}

THROTTLE_BITS: dict[int, str] = {
    0x1: "gpu_idle",
    0x2: "applications_clocks_setting",
    0x4: "sw_power_cap",
    0x8: "hw_slowdown",
    0x10: "sync_boost",
    0x20: "sw_thermal_slowdown",
    0x40: "hw_thermal_slowdown",
    0x80: "hw_power_brake_slowdown",
    0x100: "display_clock_setting",
}
HW_SLOWDOWN_MASK = 0x8 | 0x40 | 0x80

# nvidia-smi query fields: logical name -> accepted spellings (newest first); resolved per driver.
_STATIC_FIELDS: dict[str, tuple[str, ...]] = {
    "index": ("index",),
    "name": ("name",),
    "pci_bus_id": ("pci.bus_id",),
    "driver": ("driver_version",),
    "memory_total_mib": ("memory.total",),
    "memory_used_mib": ("memory.used",),
    "util_pct": ("utilization.gpu",),
    "pcie_gen_current": ("pcie.link.gen.gpucurrent", "pcie.link.gen.current"),
    "pcie_gen_max": ("pcie.link.gen.max",),
    "pcie_gen_gpumax": ("pcie.link.gen.gpumax",),
    "pcie_gen_hostmax": ("pcie.link.gen.hostmax",),
    "pcie_width_current": ("pcie.link.width.current",),
    "pcie_width_max": ("pcie.link.width.max",),
    "power_limit_w": ("power.limit",),
    "enforced_power_limit_w": ("enforced.power.limit",),
    "power_default_limit_w": ("power.default_limit",),
    "power_max_limit_w": ("power.max_limit",),
    "clocks_max_sm_mhz": ("clocks.max.sm",),
    "clocks_sm_mhz": ("clocks.sm",),
    "temperature_c": ("temperature.gpu",),
    "persistence_mode": ("persistence_mode",),
    "throttle_mask": ("clocks_event_reasons.active", "clocks_throttle_reasons.active"),
}
_SAMPLE_FIELDS: dict[str, tuple[str, ...]] = {
    "index": ("index",),
    "clocks_sm_mhz": ("clocks.sm",),
    "power_draw_w": ("power.draw.instant", "power.draw"),
    "temperature_c": ("temperature.gpu",),
    "throttle_mask": ("clocks_event_reasons.active", "clocks_throttle_reasons.active"),
    "pcie_gen_current": ("pcie.link.gen.gpucurrent", "pcie.link.gen.current"),
    "pcie_width_current": ("pcie.link.width.current",),
    "util_pct": ("utilization.gpu",),
}


# =========================================================================================================
# Node side (stdlib only at import time)
# =========================================================================================================


def _run(cmd: Sequence[str], timeout: float = 30.0) -> tuple[int, str]:
    try:
        p = subprocess.run(list(cmd), capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 127, str(exc)
    return p.returncode, p.stdout if p.returncode == 0 else (p.stdout + p.stderr)


def _num(raw: str) -> float | str | None:
    s = raw.strip()
    if not s or s.lower() in ("[n/a]", "n/a", "[not supported]", "not supported", "[unknown error]"):
        return None
    try:
        if s.lower().startswith("0x"):
            return float(int(s, 16))
        return float(s)
    except ValueError:
        return s


def resolve_smi_fields(help_text: str, wanted: Mapping[str, Sequence[str]]) -> dict[str, str]:
    """Pick, per logical field, the first spelling this nvidia-smi knows (`--help-query-gpu` lists them)."""
    known = set(re.findall(r'"([a-z0-9_.]+)"', help_text))
    out: dict[str, str] = {}
    for logical, names in wanted.items():
        for n in names:
            if not known or n in known:
                out[logical] = n
                break
    return out


def parse_smi_rows(stdout: str, logical: Sequence[str]) -> list[dict[str, Any]]:
    """Parse `--format=csv,noheader,nounits` output into one dict per GPU (numbers as floats)."""
    rows: list[dict[str, Any]] = []
    for line in stdout.splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != len(logical):
            continue
        row: dict[str, Any] = {}
        for k, raw in zip(logical, parts, strict=True):
            row[k] = raw.strip() if k in ("name", "pci_bus_id", "driver", "persistence_mode") else _num(raw)
        if isinstance(row.get("index"), float):
            row["index"] = int(row["index"])
        rows.append(row)
    return rows


def _smi_query(fields: Mapping[str, str]) -> list[dict[str, Any]]:
    logical = list(fields)
    q = ",".join(fields[k] for k in logical)
    rc, out = _run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"])
    if rc == 0:
        return parse_smi_rows(out, logical)
    # one unsupported field fails the whole query: fall back to one field at a time
    per: dict[str, list[Any]] = {}
    for k in logical:
        rc, out = _run(["nvidia-smi", f"--query-gpu={fields[k]}", "--format=csv,noheader,nounits"])
        per[k] = [r.get(k) for r in parse_smi_rows(out, [k])] if rc == 0 else []
    n = max((len(v) for v in per.values()), default=0)
    return [{k: (v[i] if i < len(v) else None) for k, v in per.items()} for i in range(n)]


def throttle_names(mask: float | int | None) -> list[str]:
    if mask is None:
        return []
    m = int(mask)
    names = [name for bit, name in THROTTLE_BITS.items() if m & bit]
    rest = m & ~sum(THROTTLE_BITS)
    return names + ([hex(rest)] if rest else [])


def parse_topo_matrix(text: str) -> dict[str, Any]:
    """`nvidia-smi topo -m` → GPU x GPU link matrix and counts per link class (X/NV#/PIX/PXB/PHB/NODE/SYS)."""
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)  # nvidia-smi underlines the header row
    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    header_idx = next(
        (i for i, ln in enumerate(lines) if re.search(r"\bGPU0\b", ln) and not ln.startswith("GPU0")), None
    )
    if header_idx is None:
        return {"matrix": [], "links": {}}
    cols = [c for c in lines[header_idx].split() if re.fullmatch(r"GPU\d+", c)]
    n = len(cols)
    matrix: list[list[str]] = []
    for ln in lines[header_idx + 1 :]:
        toks = ln.split()
        if not toks or not re.fullmatch(r"GPU\d+", toks[0]):
            continue
        matrix.append(toks[1 : 1 + n])
    links: dict[str, int] = {}
    for i, row in enumerate(matrix):
        for j, cell in enumerate(row):
            if j > i:
                key = "NV" if cell.startswith("NV") else cell
                links[key] = links.get(key, 0) + 1
    return {"matrix": matrix, "links": links}


def _read(path: str) -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _sha_worker(seconds: float) -> float:
    buf = os.urandom(1 << 20)
    n = 0
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        hashlib.sha256(buf).digest()
        n += 1
    return n / (time.perf_counter() - t0)


def _zlib_buffer(size: int = 4 << 20) -> bytes:
    """Deterministic text-like bytes (~3:1 with zlib): integer work with no SHA/AES instruction shortcut."""
    rnd = random.Random(7)
    words = [bytes(rnd.randrange(97, 123) for _ in range(rnd.randint(2, 9))) for _ in range(2048)]
    out = bytearray()
    while len(out) < size:
        out += b" ".join(rnd.choices(words, k=4096))
    return bytes(out[:size])


def _zlib_worker(seconds: float) -> float:
    """MB/s of zlib level-6 compression on one core (unpacking, archives, generic host code)."""
    buf = _zlib_buffer()
    n = 0
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        zlib.compress(buf, 6)
        n += 1
    return n * len(buf) / 1e6 / (time.perf_counter() - t0)


def _py_worker(seconds: float) -> float:
    """Pure-Python interpreter speed, thousand loop iterations/s (imports, graph tracing, harness glue)."""
    d: dict[int, int] = {}
    n = 0
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        for i in range(10_000):
            d[i & 1023] = (i * 7) ^ (i >> 3)
        n += 10_000
    return n / 1e3 / (time.perf_counter() - t0)


def effective_vcpus(affinity: int, cpu_max: str | None) -> float:
    """CPUs this container can use: the affinity mask, capped by a cgroup v2 quota (`cpu.max`)."""
    parts = (cpu_max or "").split()
    if len(parts) == 2 and parts[0] != "max":
        try:
            quota, period = float(parts[0]), float(parts[1])
            if quota > 0 and period > 0:
                return round(min(float(affinity), quota / period), 2)
        except ValueError:
            pass
    return float(affinity)


def host_facts(cpu_seconds: float = 0.8) -> dict[str, Any]:
    cpuinfo = _read("/proc/cpuinfo")
    m = re.search(r"model name\s*:\s*(.+)", cpuinfo)
    meminfo = _read("/proc/meminfo")
    mm = re.search(r"MemTotal:\s*(\d+)", meminfo)
    getaff = getattr(os, "sched_getaffinity", None)  # Linux only
    try:
        affinity = len(getaff(0)) if callable(getaff) else (os.cpu_count() or 0)
    except OSError:
        affinity = os.cpu_count() or 0
    numa = len([p for p in Path("/sys/devices/system/node").glob("node[0-9]*")]) if Path(
        "/sys/devices/system/node"
    ).is_dir() else 0
    quota = _read("/sys/fs/cgroup/cpu.max").strip() or None
    facts: dict[str, Any] = {
        "cpu_model": m.group(1).strip() if m else platform.processor(),
        "cpu_count": os.cpu_count() or 0,
        "cpu_affinity": affinity,
        "cpu_quota": quota,
        "cpu_vcpus": effective_vcpus(affinity, quota),
        "mem_total_gb": round(int(mm.group(1)) / 1024 / 1024, 1) if mm else None,
        "numa_nodes": numa,
        "kernel": platform.release(),
        "loadavg": list(os.getloadavg()) if hasattr(os, "getloadavg") else None,
    }
    if cpu_seconds <= 0:
        return facts
    try:  # CPU: one thread, then up to 16 processes at once (harness ffmpeg + engine host code are CPU work)
        # sha256 (kept for comparison with the 2026-12-20 calibration) depends on SHA-NI; zlib and the Python
        # loop do not, and they are what qualifies the CPU (cpu floors, A3)
        facts["cpu_1t_mbps"] = round(_sha_worker(cpu_seconds), 1)
        facts["cpu_zlib_1t_mbps"] = round(_zlib_worker(cpu_seconds), 1)
        facts["cpu_py_1t_kops"] = round(_py_worker(cpu_seconds), 1)
        import multiprocessing as mp

        n = max(1, min(16, affinity))
        with mp.get_context("fork").Pool(n) as pool:
            facts["cpu_mt_mbps"] = round(sum(pool.map(_sha_worker, [cpu_seconds] * n)), 1)
            facts["cpu_zlib_mt_mbps"] = round(sum(pool.map(_zlib_worker, [cpu_seconds] * n)), 1)
        facts["cpu_mt_procs"] = n
    except Exception as exc:  # pragma: no cover - best effort on odd hosts
        facts["cpu_error"] = f"{type(exc).__name__}: {exc}"[:200]
    return facts


class SmiSampler(threading.Thread):
    """Samples clocks/power/temperature/throttle/PCIe link of every GPU while the benchmarks run."""

    def __init__(self, fields: Mapping[str, str], interval_s: float = 0.5) -> None:
        super().__init__(daemon=True)
        self.fields = dict(fields)
        self.interval_s = interval_s
        self.samples: list[tuple[float, list[dict[str, Any]]]] = []
        self._stop_evt = threading.Event()

    def run(self) -> None:
        logical = list(self.fields)
        q = ",".join(self.fields[k] for k in logical)
        while not self._stop_evt.is_set():
            t = time.time()
            rc, out = _run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"], timeout=10)
            if rc == 0:
                self.samples.append((t, parse_smi_rows(out, logical)))
            self._stop_evt.wait(self.interval_s)

    def stop(self) -> None:
        self._stop_evt.set()
        self.join(timeout=15)


def _window(
    samples: Sequence[tuple[float, list[dict[str, Any]]]], gpu: int, t0: float, t1: float
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for t, rows in samples:
        if t0 <= t <= t1:
            out.extend(r for r in rows if r.get("index") is not None and int(r["index"]) == gpu)
    return out


def _vals(rows: Sequence[Mapping[str, Any]], key: str) -> list[float]:
    return [float(r[key]) for r in rows if isinstance(r.get(key), (int, float))]


def summarize_load(
    samples: Sequence[tuple[float, list[dict[str, Any]]]],
    gpu: int,
    matmul: tuple[float, float] | None,
    copy: tuple[float, float] | None,
) -> dict[str, Any]:
    """Per-GPU view of the samples: GEMM phase (clock/power/temp/throttle), copy phase (PCIe link)."""
    out: dict[str, Any] = {}
    if matmul is not None:
        mm = _window(samples, gpu, *matmul)
        clocks, power = _vals(mm, "clocks_sm_mhz"), _vals(mm, "power_draw_w")
        temp, util = _vals(mm, "temperature_c"), _vals(mm, "util_pct")
        mask = 0
        for v in _vals(mm, "throttle_mask"):
            mask |= int(v)
        out.update(
            samples_matmul=len(mm),
            sm_clock_mhz_median=statistics.median(clocks) if clocks else None,
            power_draw_w_median=statistics.median(power) if power else None,
            temperature_c_max=max(temp) if temp else None,
            util_pct_median=statistics.median(util) if util else None,
            throttle_mask=hex(mask),
            throttle_reasons=throttle_names(mask),
        )
    # PCIe link: the best the link reached during the run (an idle link may down-train; a link trained at
    # x4 or gen1 never shows more), preferring the samples taken while this GPU copied
    cp = _window(samples, gpu, *copy) if copy is not None else []
    every = _window(samples, gpu, 0.0, float("inf"))
    gens = _vals(cp, "pcie_gen_current") or _vals(every, "pcie_gen_current")
    widths = _vals(cp, "pcie_width_current") or _vals(every, "pcie_width_current")
    out.update(
        samples_copy=len(cp),
        pcie_gen_loaded=max(gens) if gens else None,
        pcie_width_loaded=max(widths) if widths else None,
    )
    return out


# ---- network and disk (stdlib only; run before torch is imported) ----------------------------------------

_USER_AGENT = f"livecam-node-probe/{PROBE_VERSION}"
_REDIRECTS = (301, 302, 303, 307, 308)


class _HttpStatusError(RuntimeError):
    pass


def _connect(url: str, timeout: float) -> tuple[http.client.HTTPConnection, str]:
    """A fresh connection to the URL's host and the request target (path + query)."""
    u = urllib.parse.urlsplit(url)
    if not u.hostname or u.scheme not in ("http", "https"):
        raise ValueError(f"unsupported URL scheme {u.scheme!r}")
    target = (u.path or "/") + (f"?{u.query}" if u.query else "")
    if u.scheme == "https":
        ctx = ssl.create_default_context()
        return http.client.HTTPSConnection(u.hostname, u.port or 443, timeout=timeout, context=ctx), target
    return http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout), target


def _content_range_total(value: str | None) -> int | None:
    m = re.match(r"bytes\s+\d+-\d+/(\d+)", value or "")
    return int(m.group(1)) if m else None


RESOLVE_RETRY_WAITS_S: tuple[float | None, ...] = (2.0, 5.0, 10.0, None)  # None: the last attempt


def resolve_range_url(url: str, *, timeout: float = 20.0, max_hops: int = 6) -> dict[str, Any]:
    """Follow redirects with a 1-byte range request (HF `resolve/` → its CDN, like `hf download`) →
    {url, host, size, ttfb_ms, hops}: the time to the first body byte includes DNS, TCP, TLS and the redirect
    hops. ValueError/_HttpStatusError if the final server does not answer the range with 206."""
    t0 = time.perf_counter()
    hops = 0
    while True:
        conn, target = _connect(url, timeout)
        try:
            conn.request("GET", target, headers={"Range": "bytes=0-0", "User-Agent": _USER_AGENT})
            resp = conn.getresponse()
            if resp.status in _REDIRECTS and hops < max_hops:
                loc = resp.getheader("Location") or ""
                resp.read()
                if not loc:
                    raise _HttpStatusError(f"HTTP {resp.status} without Location")
                url = urllib.parse.urljoin(url, loc)
                hops += 1
                continue
            body = resp.read(1)
            ttfb = time.perf_counter() - t0
            if resp.status != 206:
                raise _HttpStatusError(f"HTTP {resp.status} for a range request (want 206)")
            size = _content_range_total(resp.getheader("Content-Range"))
            if not size or len(body) != 1:
                raise _HttpStatusError(f"no usable Content-Range: {resp.getheader('Content-Range')!r}")
            resp.read()
        finally:
            conn.close()
        return {
            "url": url,
            "host": urllib.parse.urlsplit(url).hostname or "",
            "size": size,
            "ttfb_ms": round(ttfb * 1e3, 1),
            "hops": hops,
        }


class _RangeFeed:
    """Hands out consecutive chunk ranges of the object (wrapping around) and counts received bytes in
    0.5 s buckets from `t0`."""

    BUCKET_S = 0.5

    def __init__(self, size: int, chunk: int, start: int, t0: float) -> None:
        self.size, self.chunk = size, max(1, min(chunk, size))
        self.next = start % size
        self.t0 = t0
        self.buckets: dict[int, int] = {}
        self.errors = 0
        self.last_error = ""
        self._lock = threading.Lock()

    def take(self) -> tuple[int, int]:
        with self._lock:
            off = self.next
            length = min(self.chunk, self.size - off)
            self.next = (off + length) % self.size
            return off, length

    def add(self, n: int, now: float) -> None:
        b = int((now - self.t0) / self.BUCKET_S)
        with self._lock:
            self.buckets[b] = self.buckets.get(b, 0) + n

    def error(self, exc: BaseException) -> None:
        with self._lock:
            self.errors += 1
            self.last_error = f"{type(exc).__name__}: {exc}"[:200]


def _range_stream(
    url: str, feed: _RangeFeed, deadline: float, timeout: float, got: list[int], i: int
) -> None:
    """One download stream: keep-alive range GETs of consecutive chunks until the deadline."""
    buf = bytearray(1 << 20)
    mv = memoryview(buf)
    conn: http.client.HTTPConnection | None = None
    target = ""
    while time.perf_counter() < deadline:
        off, length = feed.take()
        try:
            if conn is None:
                conn, target = _connect(url, timeout)
            conn.request(
                "GET", target, headers={"Range": f"bytes={off}-{off + length - 1}", "User-Agent": _USER_AGENT}
            )
            resp = conn.getresponse()
            if resp.status != 206:
                resp.read(1 << 16)
                raise _HttpStatusError(f"HTTP {resp.status}")
            left = length
            while left > 0:
                n = resp.readinto(mv[: min(len(buf), left)])
                if not n:
                    raise _HttpStatusError("connection closed mid-range")
                now = time.perf_counter()
                left -= n
                got[i] += n
                feed.add(n, now)
                if now >= deadline:
                    conn.close()
                    return
        except Exception as exc:  # slow, reset or refused: count it, reconnect, keep going until the deadline
            feed.error(exc)
            if conn is not None:
                conn.close()
            conn = None
            time.sleep(0.2)
    if conn is not None:
        conn.close()


def _public_host(host: str) -> str:
    """Host for reports and logs, with an account-specific first label (R2 `<account id>.r2...`) masked."""
    return re.sub(r"^[0-9a-f]{32}\.", "*.", host)


def net_download_test(
    url: str,
    *,
    seconds: float = 10.0,
    streams: int = 16,
    chunk_mb: int = 16,
    warmup_s: float = 2.0,
    timeout: float = 20.0,
) -> dict[str, Any]:
    """Download throughput from one source: resolve the URL (TTFB), then `streams` parallel keep-alive range
    streams over consecutive `chunk_mb` chunks (random start, wrapping) for `seconds`.

    `mbps` is the whole window (incl. ramp-up), `mbps_steady` the window after `warmup_s` — the rate a long
    download (tens of GB) sustains; MB = 1e6 bytes. The full URL (a presigned one carries a signature) is
    never put into the report, only its host."""
    out: dict[str, Any] = {"streams": streams, "chunk_mb": chunk_mb, "seconds": seconds, "warmup_s": warmup_s}
    for wait_s in RESOLVE_RETRY_WAITS_S:  # one 502 of the source says nothing about the node
        try:
            info = resolve_range_url(url, timeout=timeout)
            break
        except Exception as exc:
            if wait_s is None:
                out.update(error=f"{type(exc).__name__}: {exc}"[:300], mbps=0.0, mbps_steady=0.0, bytes=0)
                return out
            out["resolve_retries"] = out.get("resolve_retries", 0) + 1
            time.sleep(wait_s)
    out.update(
        host=_public_host(info["host"]), size=info["size"], ttfb_ms=info["ttfb_ms"], redirects=info["hops"]
    )
    size = int(info["size"])
    chunk = max(1, int(chunk_mb)) << 20
    t0 = time.perf_counter()
    feed = _RangeFeed(size, chunk, random.randrange(0, max(1, size // chunk)) * chunk, t0)
    deadline = t0 + max(0.5, seconds)
    got = [0] * max(1, streams)
    threads = [
        threading.Thread(
            target=_range_stream, args=(info["url"], feed, deadline, timeout, got, i), daemon=True
        )
        for i in range(len(got))
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=max(1.0, deadline - time.perf_counter()) + timeout + 5.0)
    window = max(1e-3, min(time.perf_counter(), deadline) - t0)
    total = sum(feed.buckets.values())
    first = int(min(warmup_s, window / 2) / _RangeFeed.BUCKET_S)  # a short window keeps its second half
    steady_bytes = sum(v for b, v in feed.buckets.items() if b >= first)
    steady_window = max(1e-3, window - first * _RangeFeed.BUCKET_S)
    per_s: list[float] = []  # MB received in each full second of the window
    for s in range(int(window)):
        b0 = int(s / _RangeFeed.BUCKET_S)
        per_s.append(round(sum(feed.buckets.get(b0 + k, 0) for k in range(2)) / 1e6, 1))
    out.update(
        bytes=total,
        window_s=round(window, 2),
        mbps=round(total / window / 1e6, 1),
        mbps_steady=round(steady_bytes / steady_window / 1e6, 1),
        per_stream_mbps=sorted(round(g / window / 1e6, 1) for g in got),
        timeline_mbps=per_s,
        errors=feed.errors,
    )
    if feed.errors:
        out["last_error"] = feed.last_error
    if total == 0:
        out["error"] = feed.last_error or "no bytes received"
    return out


def _fs_type(path: str) -> str:
    """Filesystem type of the mount holding `path` (longest /proc/mounts prefix), "" if unknown."""
    real = os.path.realpath(path)
    best, kind = "", ""
    for line in _read("/proc/mounts").splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        mnt = parts[1].replace("\\040", " ")
        if (real == mnt or real.startswith(mnt.rstrip("/") + "/")) and len(mnt) > len(best):
            best, kind = mnt, parts[2]
    return kind


def disk_write_test(path: str, *, mb: int = 2048, max_s: float = 20.0, fallback: str = "") -> dict[str, Any]:
    """Sequential write of up to `mb` MiB (a 16 MiB random block, repeated) into a temp file under `path`
    (`fallback` if `path` is missing), stopped after `max_s`, then fsync: MB/s over write + fsync, so the page
    cache does not hide a slow disk. The file is removed."""
    use = path if path and os.path.isdir(path) else fallback
    out: dict[str, Any] = {"path": use, "requested_path": path}
    if not use or not os.path.isdir(use):
        out.update(error=f"no such directory: {path!r}", write_mbps=0.0)
        return out
    with contextlib.suppress(OSError):
        du = shutil.disk_usage(use)
        out["free_gb"] = round(du.free / 1e9, 1)
    out["fs"] = _fs_type(use)
    block = os.urandom(16 << 20)
    tmpdir = ""
    try:
        tmpdir = tempfile.mkdtemp(prefix=".livecam-probe-", dir=use)
        fd = os.open(os.path.join(tmpdir, "write.bin"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            t0 = time.perf_counter()
            written = 0
            limit = int(mb) << 20
            while written < limit and time.perf_counter() - t0 < max_s:
                written += os.write(fd, block)
            t_write = time.perf_counter() - t0
            os.fsync(fd)
            t_all = time.perf_counter() - t0
        finally:
            os.close(fd)
        out.update(
            bytes=written,
            seconds=round(t_all, 2),
            write_mbps=round(written / max(1e-6, t_all) / 1e6, 1),
            buffered_mbps=round(written / max(1e-6, t_write) / 1e6, 1),
        )
    except OSError as exc:
        out.update(error=f"{type(exc).__name__}: {exc}"[:300], write_mbps=0.0)
    finally:
        if tmpdir:
            shutil.rmtree(tmpdir, ignore_errors=True)
    return out


def _parse_net_url(spec: str) -> tuple[str, str]:
    name, sep, url = spec.partition("=")
    if not sep or not re.fullmatch(r"[a-z0-9_]+", name) or not url:
        raise argparse.ArgumentTypeError(f"--net-url wants NAME=URL, got {spec[:40]!r}")
    return name, url


# ---- benchmarks (run inside one process per GPU; torch imported lazily) ---------------------------------


def _bench_matmul(torch: Any, dev: Any, n: int, seconds: float) -> dict[str, Any]:
    a = torch.randn(n, n, device=dev, dtype=torch.bfloat16)
    b = torch.randn(n, n, device=dev, dtype=torch.bfloat16)
    c = torch.empty_like(a)
    for _ in range(3):
        torch.matmul(a, b, out=c)
    torch.cuda.synchronize(dev)
    flop = 2.0 * n**3
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(5):
        torch.matmul(a, b, out=c)
    e.record()
    e.synchronize()
    per_iter_s = max(1e-5, s.elapsed_time(e) / 1e3 / 5)
    k = max(1, int(0.25 / per_iter_s))  # ~0.25 s per timed window
    windows: list[float] = []
    t_start = time.monotonic()
    while time.monotonic() - t_start < seconds:
        s.record()
        for _ in range(k):
            torch.matmul(a, b, out=c)
        e.record()
        e.synchronize()
        windows.append(flop * k / (s.elapsed_time(e) / 1e3) / 1e12)
    steady = windows[len(windows) // 3 :] or windows  # skip the boost transient
    return {
        "matmul_n": n,
        "matmul_tflops": round(statistics.median(steady), 2),
        "matmul_tflops_first": round(windows[0], 2),
        "matmul_tflops_min": round(min(steady), 2),
        "matmul_windows": len(windows),
    }


def _bench_copy(torch: Any, dev: Any, mb: int) -> dict[str, float]:
    nbytes = mb * (1 << 20)
    host = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
    d1 = torch.empty(nbytes, dtype=torch.uint8, device=dev)
    d2 = torch.empty(nbytes, dtype=torch.uint8, device=dev)
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    def timed(fn: Callable[[], Any], reps: int) -> float:
        fn()
        torch.cuda.synchronize(dev)
        s.record()
        for _ in range(reps):
            fn()
        e.record()
        e.synchronize()
        return round(float(nbytes * reps / (s.elapsed_time(e) / 1e3) / 1e9), 2)

    out = {
        "h2d_gbps": timed(lambda: d1.copy_(host, non_blocking=True), 6),
        "d2h_gbps": timed(lambda: host.copy_(d1, non_blocking=True), 6),
        "d2d_gbps": timed(lambda: d2.copy_(d1), 12),  # bytes copied per second (read+write = 2x this)
    }
    return out


def _bench_h2d(torch: Any, dev: Any, mb: int) -> float:
    nbytes = mb * (1 << 20)
    host = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
    d = torch.empty(nbytes, dtype=torch.uint8, device=dev)
    d.copy_(host, non_blocking=True)
    torch.cuda.synchronize(dev)
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(6):
        d.copy_(host, non_blocking=True)
    e.record()
    e.synchronize()
    return round(float(nbytes * 6 / (s.elapsed_time(e) / 1e3) / 1e9), 2)


def _bench_collective(
    torch: Any, dist: Any, dev: Any, world: int, mb: int, op: str, iters: int
) -> dict[str, float]:
    nbytes = mb * (1 << 20)
    numel = nbytes // 4
    x = torch.ones(numel, dtype=torch.float32, device=dev)
    y = torch.empty_like(x) if op == "all_to_all" else None

    def once() -> None:
        if op == "all_reduce":
            dist.all_reduce(x)
        else:
            dist.all_to_all_single(y, x)

    for _ in range(3):
        once()
    torch.cuda.synchronize(dev)
    dist.barrier()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        once()
    e.record()
    e.synchronize()
    t = s.elapsed_time(e) / 1e3 / iters
    algbw = nbytes / t / 1e9
    factor = 2.0 * (world - 1) / world if op == "all_reduce" else (world - 1) / world
    return {
        "size_mb": mb,
        "time_ms": round(t * 1e3, 3),
        "algbw_gbps": round(algbw, 2),
        "busbw_gbps": round(algbw * factor, 2),
    }


def _worker(rank: int, world: int, port: int, outdir: str, cfg: dict[str, Any]) -> None:
    import torch

    res: dict[str, Any] = {"rank": rank, "phases": {}}
    dist: Any = None
    try:
        torch.cuda.set_device(rank)
        dev = torch.device("cuda", rank)
        if world > 1:
            import torch.distributed as dist

            kw: dict[str, Any] = {"init_method": f"tcp://127.0.0.1:{port}", "rank": rank, "world_size": world}
            try:
                dist.init_process_group("nccl", device_id=dev, **kw)
            except TypeError:  # torch < 2.3
                dist.init_process_group("nccl", **kw)
            t = time.time()
            dist.barrier()
            res["nccl_init_s"] = round(time.time() - t, 2)

        def barrier() -> None:
            if dist is not None:
                dist.barrier()

        barrier()
        t = time.time()
        res.update(_bench_matmul(torch, dev, int(cfg["matrix"]), float(cfg["matmul_s"])))
        res["phases"]["matmul"] = [t, time.time()]
        torch.cuda.empty_cache()
        for r in range(world):  # one GPU at a time: a narrow PCIe link is not hidden by a busy root port
            barrier()
            if r == rank:
                t = time.time()
                res.update(_bench_copy(torch, dev, int(cfg["copy_mb"])))
                res["phases"]["copy"] = [t, time.time()]
        barrier()
        res["h2d_concurrent_gbps"] = _bench_h2d(torch, dev, int(cfg["copy_mb"]))
        if dist is not None:
            barrier()
            t = time.time()
            iters = int(cfg["coll_iters"])
            res["allreduce"] = _bench_collective(
                torch, dist, dev, world, int(cfg["allreduce_mb"]), "all_reduce", iters
            )
            res["alltoall"] = _bench_collective(
                torch, dist, dev, world, int(cfg["alltoall_mb"]), "all_to_all", iters
            )
            res["phases"]["collectives"] = [t, time.time()]
            barrier()
    except Exception as exc:
        res["error"] = f"{type(exc).__name__}: {exc}"[:500]
    finally:
        Path(outdir, f"rank{rank}.json").write_text(json.dumps(res), encoding="utf-8")
        if dist is not None:
            with contextlib.suppress(Exception):
                dist.destroy_process_group()


def _free_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _nccl_version(torch: Any) -> str | None:
    try:
        v = torch.cuda.nccl.version()
    except Exception:
        return None
    return ".".join(map(str, v)) if isinstance(v, tuple) else str(v)


def run_benchmarks(n_gpus: int, cfg: dict[str, Any], timeout_s: float) -> tuple[list[dict[str, Any]], str]:
    """One process per GPU (spawn), joined with a deadline; returns the per-rank results and an error."""
    import torch.multiprocessing as mp

    outdir = tempfile.mkdtemp(prefix="node-probe-")
    ctx = mp.start_processes(
        _worker, args=(n_gpus, _free_port(), outdir, cfg), nprocs=n_gpus, join=False, start_method="spawn"
    )
    deadline = time.monotonic() + timeout_s
    err = ""
    try:
        while not ctx.join(timeout=1.0):
            if time.monotonic() > deadline:
                err = f"benchmark workers did not finish within {timeout_s:.0f} s"
                break
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"[:500]
    finally:
        for p in ctx.processes:
            if p.is_alive():
                p.kill()
    ranks = []
    for r in range(n_gpus):
        f = Path(outdir, f"rank{r}.json")
        ranks.append(
            json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {"rank": r, "error": "no result"}
        )
    shutil.rmtree(outdir, ignore_errors=True)
    return ranks, err


def node_main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="LiveCam node performance probe (runs on the GPU node)")
    ap.add_argument("--out", default="")
    ap.add_argument("--matrix", type=int, default=8192)
    ap.add_argument("--matmul-s", type=float, default=6.0)
    ap.add_argument("--copy-mb", type=int, default=256)
    ap.add_argument("--allreduce-mb", type=int, default=256)
    ap.add_argument("--alltoall-mb", type=int, default=64)
    ap.add_argument("--coll-iters", type=int, default=10)
    ap.add_argument("--timeout-s", type=float, default=240.0)
    ap.add_argument("--cpu-s", type=float, default=0.8, help="CPU hash benchmark seconds (0 = skip)")
    ap.add_argument("--torch-source", default="image")
    ap.add_argument("--torch-install-s", type=float, default=0.0)
    ap.add_argument("--net-url", type=_parse_net_url, action="append", default=[], help="NAME=URL")
    ap.add_argument("--net-seconds", type=float, default=float(DEFAULT_NET_PROBE["seconds"]))
    ap.add_argument("--net-warmup-s", type=float, default=float(DEFAULT_NET_PROBE["warmup_s"]))
    ap.add_argument("--net-streams", type=int, default=int(DEFAULT_NET_PROBE["streams"]))
    ap.add_argument("--net-chunk-mb", type=int, default=int(DEFAULT_NET_PROBE["chunk_mb"]))
    ap.add_argument("--disk-path", default="", help="data disk to write-test ('' = skip)")
    ap.add_argument("--disk-fallback", default="", help="used when --disk-path does not exist")
    ap.add_argument("--disk-mb", type=int, default=int(DEFAULT_NET_PROBE["disk_mb"]))
    ap.add_argument("--disk-max-s", type=float, default=float(DEFAULT_NET_PROBE["disk_max_s"]))
    a = ap.parse_args(argv)
    t0 = time.monotonic()
    report: dict[str, Any] = {"version": PROBE_VERSION, "ok": False, "error": "", "started_at": time.time()}
    if a.net_url or a.disk_path:  # network + disk first: stdlib only, independent of torch and the GPUs
        tn = time.monotonic()
        net: dict[str, Any] = {}
        for name, url in a.net_url:
            net[name] = net_download_test(
                url,
                seconds=a.net_seconds,
                streams=a.net_streams,
                chunk_mb=a.net_chunk_mb,
                warmup_s=a.net_warmup_s,
            )
        if net:
            report["net"] = net
        if a.disk_path:
            report["disk"] = disk_write_test(
                a.disk_path, mb=a.disk_mb, max_s=a.disk_max_s, fallback=a.disk_fallback
            )
        report["net_disk_s"] = round(time.monotonic() - tn, 2)
    try:
        rc, help_text = _run(["nvidia-smi", "--help-query-gpu"])
        static_fields = resolve_smi_fields(help_text if rc == 0 else "", _STATIC_FIELDS)
        sample_fields = resolve_smi_fields(help_text if rc == 0 else "", _SAMPLE_FIELDS)
        gpus = _smi_query(static_fields)
        for g in gpus:
            g["throttle_reasons_idle"] = throttle_names(g.get("throttle_mask"))
            if g.get("throttle_mask") is not None:
                g["throttle_mask"] = hex(int(g["throttle_mask"]))
        report["gpus"] = gpus
        rc, topo = _run(["nvidia-smi", "topo", "-m"])
        report["topo"] = (
            {"raw": topo[-6000:], **parse_topo_matrix(topo)} if rc == 0 else {"error": topo[-500:]}
        )
        report["host"] = host_facts(a.cpu_s)
        ti = time.monotonic()
        import torch

        report["torch"] = {
            "version": torch.__version__,
            "cuda": torch.version.cuda,
            "python": sys.executable,
            "source": a.torch_source,
            "install_s": a.torch_install_s,
            "import_s": round(time.monotonic() - ti, 2),
            "device_count": torch.cuda.device_count(),
            "nccl": _nccl_version(torch),
        }
        n = torch.cuda.device_count()
        if n < 1:
            raise RuntimeError("torch sees no CUDA device")
        cfg = {
            "matrix": a.matrix,
            "matmul_s": a.matmul_s,
            "copy_mb": a.copy_mb,
            "allreduce_mb": a.allreduce_mb,
            "alltoall_mb": a.alltoall_mb,
            "coll_iters": a.coll_iters,
        }
        report["config"] = cfg
        sampler = SmiSampler(sample_fields)
        sampler.start()
        tb = time.monotonic()
        try:
            ranks, err = run_benchmarks(n, cfg, a.timeout_s)
        finally:
            sampler.stop()
        report["bench_s"] = round(time.monotonic() - tb, 2)
        report["samples"] = len(sampler.samples)
        report["ranks"] = ranks
        errors = [f"rank {r.get('rank')}: {r['error']}" for r in ranks if r.get("error")]
        if err:
            errors.insert(0, err)
        for r in ranks:
            idx = int(r.get("rank", -1))
            ph = r.get("phases") or {}
            load = summarize_load(
                sampler.samples,
                idx,
                tuple(ph["matmul"]) if "matmul" in ph else None,  # type: ignore[arg-type]
                tuple(ph["copy"]) if "copy" in ph else None,  # type: ignore[arg-type]
            )
            for g in gpus:
                if g.get("index") is not None and int(g["index"]) == idx:
                    g["load"] = load
        r0 = ranks[0] if ranks else {}
        report["allreduce"] = r0.get("allreduce")
        report["alltoall"] = r0.get("alltoall")
        report["error"] = "; ".join(errors)[:1000]
        report["ok"] = not errors
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"[:1000]
    report["duration_s"] = round(time.monotonic() - t0, 2)
    text = json.dumps(report, default=str)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text, encoding="utf-8")
    print(PROBE_BEGIN)
    print(text)
    print(PROBE_END)
    return 0 if report["ok"] else 2


# =========================================================================================================
# Validator side
# =========================================================================================================

_TORCH_CHECK = (
    "import torch; assert torch.cuda.is_available() and torch.cuda.device_count() > 0; "
    "a = torch.ones(256, 256, device='cuda', dtype=torch.bfloat16); (a @ a).sum().item()"
)


def probe_shell_script(
    remote_root: str,
    *,
    torch_spec: str = DEFAULT_TORCH_SPEC,
    torch_index_url: str = DEFAULT_TORCH_INDEX,
    timeout_s: int = 240,
    extra_args: Sequence[str] = (),
    force_venv: bool = False,
) -> str:
    """Bash for `NodeShell.run`: write this file to `<root>/probe/node_probe.py`, find a python whose torch
    runs a bf16 GEMM on this GPU (image first, then the cached throwaway venv, else install `torch_spec`
    there), run the probe. Prints `TORCH_SOURCE=` / `TORCH_INSTALL_S=` and the report between the markers.
    `force_venv` skips the image's torch (to time the fallback install)."""
    root = f"{remote_root.rstrip('/')}/probe"
    src = Path(__file__).read_text(encoding="utf-8")
    marker = "LIVECAM_NODE_PROBE_EOF"
    if f"\n{marker}\n" in f"\n{src}\n":  # pragma: no cover - a line equal to the terminator ends the heredoc
        raise RuntimeError("probe source contains the heredoc terminator line")
    q = shlex.quote
    check = q(_TORCH_CHECK)
    args = " ".join(q(x) for x in extra_args)
    return f"""set -u
ROOT={q(root)}
mkdir -p "$ROOT"
cat > "$ROOT/node_probe.py" <<'{marker}'
{src}
{marker}
PY=""
SRC=image
INSTALL_S=0
torch_ok() {{ timeout 120 "$1" -c {check} >/dev/null 2>&1; }}
for c in {"" if force_venv else "python3 python /opt/conda/bin/python /usr/local/bin/python3"}; do
  if command -v "$c" >/dev/null 2>&1 && torch_ok "$(command -v "$c")"; then PY="$(command -v "$c")"; break; fi
done
if [ -z "$PY" ] && [ -x "$ROOT/venv/bin/python" ] && torch_ok "$ROOT/venv/bin/python"; then
  PY="$ROOT/venv/bin/python"; SRC=venv-cached
fi
if [ -z "$PY" ]; then
  T0=$(date +%s)
  export PATH="$HOME/.local/bin:$PATH"
  command -v uv >/dev/null 2>&1 || (curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1)
  export PATH="$HOME/.local/bin:$PATH"
  rm -rf "$ROOT/venv"
  uv venv -q --python 3.12 "$ROOT/venv" && \\
    uv pip install -q --python "$ROOT/venv/bin/python" {q(torch_spec)} --index-url {q(torch_index_url)} && \\
    torch_ok "$ROOT/venv/bin/python" && PY="$ROOT/venv/bin/python"
  INSTALL_S=$(( $(date +%s) - T0 ))
  SRC=venv-installed
fi
echo "TORCH_SOURCE=$SRC"
echo "TORCH_INSTALL_S=$INSTALL_S"
if [ -z "$PY" ]; then echo "PROBE_NO_TORCH"; exit 3; fi
cd "$ROOT" && timeout -k 15 {int(timeout_s) + 120} "$PY" "$ROOT/node_probe.py" --out "$ROOT/probe.json" \\
  --timeout-s {int(timeout_s)} --torch-source "$SRC" --torch-install-s "$INSTALL_S" {args}
echo "PROBE_RC=$?"
"""


GPU_HEALTH_MARK = "GPU_HEALTH_JSON="
_GPU_HEALTH_PY = """
import json, sys
try:
    import torch
except Exception as e:
    print("GPU_HEALTH_JSON=" + json.dumps({"torch": False, "error": str(e)[:200]})); sys.exit(0)
res = {"torch": True, "count": torch.cuda.device_count(), "bad": []}
for i in range(res["count"]):
    try:
        a = torch.randn(2048, 2048, device=f"cuda:{i}", dtype=torch.bfloat16)
        float((a @ a).float().sum().item()); torch.cuda.synchronize(i)
    except Exception as e:
        res["bad"].append({"gpu": i, "error": f"{type(e).__name__}: {e}"[:200]})
print("GPU_HEALTH_JSON=" + json.dumps(res))
"""


def gpu_health_script(remote_root: str, *, kill_leftovers: bool = False) -> str:
    """Bash for `NodeShell.run`, validator code only: is every GPU of the node still usable after the miner's
    code failed? With `kill_leftovers` (the node is released afterwards) the miner's GPU processes and
    containers are killed first; then nvidia-smi must list the GPUs without a reset/lost state, and a small
    bf16 GEMM must finish on each one (the probe's python: image torch first, then the probe's cached venv).
    Prints `SMI_RC=`, `SMI_GPUS=`, `SMI_DEAD=` lines, then `GPU_HEALTH_JSON=` or `NO_TORCH`, and `PY_RC=`."""
    root = f"{remote_root.rstrip('/')}/probe"
    q = shlex.quote
    marker = "LIVECAM_GPU_HEALTH_EOF"
    kill = (
        "timeout 30 nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null"
        " | xargs -r kill -9\n"
        "command -v docker >/dev/null 2>&1 && timeout 60 docker ps -q"
        " | xargs -r docker kill >/dev/null 2>&1\n"
        "sleep 3\n"
        if kill_leftovers
        else ""
    )
    return f"""set -u
{kill}SMI=$(timeout 60 nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader 2>&1); echo "SMI_RC=$?"
echo "SMI_GPUS=$(printf '%s\\n' "$SMI" | grep -c -E '^[0-9]+, ')"
timeout 60 nvidia-smi -q 2>&1 | grep -i -E \\
  'requires reset|reset required *: *yes|fallen off the bus|gpu is lost|unable to determine the device' \\
  | head -5 | sed 's/^/SMI_DEAD=/'
PY=""
for c in python3 python /opt/conda/bin/python /usr/local/bin/python3 {q(root + "/venv/bin/python")}; do
  P="$(command -v "$c" 2>/dev/null)" || continue
  if timeout 60 "$P" -c 'import torch' >/dev/null 2>&1; then PY="$P"; break; fi
done
if [ -z "$PY" ]; then echo "NO_TORCH"; exit 0; fi
timeout -k 10 180 "$PY" - <<'{marker}'
{_GPU_HEALTH_PY}
{marker}
echo "PY_RC=$?"
"""


def parse_gpu_health(out: str, expected_gpus: int) -> tuple[bool, str]:
    """`(healthy, reason)` from `gpu_health_script` output. Unhealthy: nvidia-smi fails, lists fewer GPUs
    than rented, reports a GPU that needs a reset or is lost, or the GEMM fails (other than out of memory) or
    hangs on any GPU. Out of memory in the GEMM means memory is still held by the miner's leftovers: not a GPU
    fault (else a miner could get good nodes excluded). Without torch only the nvidia-smi part decides."""
    m = re.search(r"SMI_RC=(\d+)", out)
    if m is None or m.group(1) != "0":
        return False, f"nvidia-smi failed (rc={m.group(1) if m else '?'})"
    n = re.search(r"SMI_GPUS=(\d+)", out)
    if n is not None and int(n.group(1)) < expected_gpus:
        return False, f"nvidia-smi lists {n.group(1)} of {expected_gpus} GPUs"
    dead = [ln.split("=", 1)[1].strip() for ln in out.splitlines() if ln.startswith("SMI_DEAD=")]
    if dead:
        return False, f"nvidia-smi: {dead[0][:160]}"
    if "NO_TORCH" in out:
        return True, "nvidia-smi ok (no torch on the node for a GEMM check)"
    rc = re.search(r"PY_RC=(\d+)", out)
    line = next((ln for ln in out.splitlines() if ln.startswith(GPU_HEALTH_MARK)), None)
    if line is None:
        if rc is not None and rc.group(1) in ("124", "137"):
            return False, "GPU check hung"
        return False, f"GPU check gave no report (rc={rc.group(1) if rc else '?'})"
    try:
        rep = json.loads(line[len(GPU_HEALTH_MARK):])
    except ValueError:
        return False, "GPU check report unreadable"
    if not rep.get("torch", True):
        return True, "nvidia-smi ok (torch import failed: no GEMM check)"
    if int(rep.get("count", 0)) < expected_gpus:
        return False, f"CUDA sees {rep.get('count')} of {expected_gpus} GPUs"
    bad = rep.get("bad") or []
    oom = re.compile(r"out of memory|outofmemory", re.IGNORECASE)
    broken = [x for x in bad if not oom.search(str(x.get("error")))]
    if broken:
        first = broken[0]
        return False, f"GPU {first.get('gpu')} failed a GEMM: {str(first.get('error'))[:160]}"
    if bad:  # memory still held by the miner's processes: theirs, not a broken GPU
        gpu = bad[0].get("gpu")
        return True, f"GPU {gpu} memory still held by the miner's processes (out of memory, not a GPU fault)"
    return True, f"all {rep.get('count')} GPUs ran a GEMM"


def net_probe_args(
    net: Mapping[str, Any], *, r2_url: str | None = None, disk_fallback: str = ""
) -> list[str]:
    """Node-script arguments for the network/disk part from a `DEFAULT_NET_PROBE`-shaped mapping: the R2
    source only with a presigned URL, the HF source if `hf_url` is set, the disk test if `disk_path` is
    set."""
    args: list[str] = []
    if r2_url:
        args += ["--net-url", f"r2={r2_url}"]
    if net.get("hf_url"):
        args += ["--net-url", f"hf={net['hf_url']}"]
    if args:
        args += [
            "--net-seconds", f"{float(net['seconds']):g}",
            "--net-warmup-s", f"{float(net['warmup_s']):g}",
            "--net-streams", str(int(net["streams"])),
            "--net-chunk-mb", str(int(net["chunk_mb"])),
        ]  # fmt: skip
    if net.get("disk_path"):
        args += [
            "--disk-path", str(net["disk_path"]),
            "--disk-mb", str(int(net["disk_mb"])),
            "--disk-max-s", f"{float(net['disk_max_s']):g}",
        ]  # fmt: skip
        if disk_fallback:
            args += ["--disk-fallback", disk_fallback]
    return args


def ensure_net_test_object(store: Any, key: str, size_mb: int, *, tmp_dir: str | None = None) -> bool:
    """Make sure the private bucket holds the random network-test object `key` of exactly `size_mb` MiB
    (uploaded once, then reused by every probe); True if it had to be uploaded."""
    size = int(size_mb) << 20
    try:
        if int(store.head_size(key)) == size:
            return False
    except FileNotFoundError:
        pass
    upload = getattr(store, "upload_file", None)
    if not callable(upload):  # small stores (tests, local dev) take the bytes directly
        store.put_bytes(key, os.urandom(size))
        return True
    with tempfile.TemporaryDirectory(prefix="livecam-net-test-", dir=tmp_dir) as d:
        path = Path(d, "net-test.bin")
        with path.open("wb") as f:
            left = size
            while left > 0:
                n = min(left, 64 << 20)
                f.write(os.urandom(n))
                left -= n
        upload(key, path)
    return True


def parse_probe_output(text: str) -> dict[str, Any]:
    """The JSON report between the markers (the last one if the probe printed several); ValueError if none."""
    end = text.rfind(PROBE_END)
    begin = text.rfind(PROBE_BEGIN, 0, end if end >= 0 else None)
    if begin < 0 or end < 0 or end < begin:
        raise ValueError("no probe report in the output")
    body = text[begin + len(PROBE_BEGIN) : end].strip()
    data = json.loads(body)
    if not isinstance(data, dict) or data.get("version") != PROBE_VERSION:
        raise ValueError(f"unexpected probe report version: {str(data)[:80]}")
    return data


def normalize_model(name: str) -> str:
    """'NVIDIA GeForce RTX 5090' → 'rtx 5090' (same rule as `verify_gpu.normalize_gpu_name`)."""
    s = re.sub(r"\s+", " ", name.strip()).lower()
    for prefix in ("nvidia geforce ", "nvidia ", "geforce "):
        if s.startswith(prefix):
            s = s[len(prefix) :].strip()
    return s


def _fmin(values: Sequence[Any]) -> float | None:
    vals = [float(v) for v in values if isinstance(v, (int, float))]
    return min(vals) if vals else None


def _net_section(report: Mapping[str, Any], floor_key: str) -> Mapping[str, Any] | None:
    where, name = NET_FLOOR_SOURCES[floor_key]
    sec = report.get(where)
    if isinstance(sec, Mapping) and name:
        sec = sec.get(name)
    return sec if isinstance(sec, Mapping) else None


def net_metrics(report: Mapping[str, Any]) -> dict[str, float | None]:
    """Network/disk qualification metrics: None if the source was not measured, 0.0 if it was but failed."""
    out: dict[str, float | None] = {}
    for key in NET_FLOOR_SOURCES:
        sec = _net_section(report, key)
        field_name = "write_mbps" if key == "disk_write_mbps" else "mbps_steady"
        if sec is None:
            out[key] = None
        else:
            v = sec.get(field_name)
            out[key] = float(v) if isinstance(v, (int, float)) else 0.0
    return out


def probe_metrics(report: Mapping[str, Any]) -> dict[str, float | None]:
    """Qualification metrics of a probe report (per-GPU metrics: the worst GPU of the node)."""
    ranks = [r for r in report.get("ranks") or [] if isinstance(r, Mapping)]
    gpus = [g for g in report.get("gpus") or [] if isinstance(g, Mapping)]
    host = report.get("host") or {}
    loads = [g.get("load") or {} for g in gpus]
    ratios = []
    for g in gpus:
        lim, dflt = g.get("power_limit_w"), g.get("power_default_limit_w")
        if isinstance(lim, (int, float)) and isinstance(dflt, (int, float)) and dflt > 0:
            ratios.append(lim / dflt)
    clock_ratios = []
    for g, ld in zip(gpus, loads, strict=True):
        clk, mx = ld.get("sm_clock_mhz_median"), g.get("clocks_max_sm_mhz")
        if isinstance(clk, (int, float)) and isinstance(mx, (int, float)) and mx > 0:
            clock_ratios.append(clk / mx)
    ar = report.get("allreduce") or {}
    a2a = report.get("alltoall") or {}
    return {
        **net_metrics(report),
        "matmul_tflops": _fmin([r.get("matmul_tflops") for r in ranks]),
        "h2d_gbps": _fmin([r.get("h2d_gbps") for r in ranks]),
        "d2h_gbps": _fmin([r.get("d2h_gbps") for r in ranks]),
        "d2d_gbps": _fmin([r.get("d2d_gbps") for r in ranks]),
        "h2d_concurrent_gbps": _fmin([r.get("h2d_concurrent_gbps") for r in ranks]),
        "allreduce_busbw_gbps": _fmin([ar.get("busbw_gbps")]),
        "alltoall_busbw_gbps": _fmin([a2a.get("busbw_gbps")]),
        "power_limit_ratio": round(min(ratios), 3) if ratios else None,
        "pcie_gen": _fmin([ld.get("pcie_gen_loaded") for ld in loads]),
        "pcie_width": _fmin([ld.get("pcie_width_loaded") for ld in loads]),
        "sm_clock_ratio": round(min(clock_ratios), 3) if clock_ratios else None,
        "cpu_1t_mbps": _fmin([host.get("cpu_1t_mbps")]),
        "cpu_mt_mbps": _fmin([host.get("cpu_mt_mbps")]),
        "cpu_zlib_1t_mbps": _fmin([host.get("cpu_zlib_1t_mbps")]),
        "cpu_py_1t_kops": _fmin([host.get("cpu_py_1t_kops")]),
        "cpu_zlib_mt_mbps": _fmin([host.get("cpu_zlib_mt_mbps")]),
        "cpu_vcpus": _fmin([host.get("cpu_vcpus")]),
    }


def probe_facts(report: Mapping[str, Any]) -> dict[str, Any]:
    """Compact, human-readable facts for logs, node_info and report cards."""
    gpus = [g for g in report.get("gpus") or [] if isinstance(g, Mapping)]
    host = report.get("host") or {}
    torch_info = report.get("torch") or {}
    throttle: set[str] = set()
    hw = 0
    for g in gpus:
        reasons = (g.get("load") or {}).get("throttle_reasons") or []
        throttle.update(reasons)
        if any(r in ("hw_slowdown", "hw_thermal_slowdown", "hw_power_brake_slowdown") for r in reasons):
            hw += 1
    links = (report.get("topo") or {}).get("links") or {}
    net = report.get("net") if isinstance(report.get("net"), Mapping) else {}
    disk = report.get("disk") if isinstance(report.get("disk"), Mapping) else {}
    net_facts: dict[str, Any] = {}
    for name, sec in sorted((net or {}).items()):
        if isinstance(sec, Mapping):
            net_facts[f"net_{name}_host"] = sec.get("host", "")
            net_facts[f"net_{name}_ttfb_ms"] = sec.get("ttfb_ms")
            net_facts[f"net_{name}_mbps_window"] = sec.get("mbps")
            if sec.get("error"):
                net_facts[f"net_{name}_error"] = str(sec["error"])[:200]
    if disk:
        net_facts.update(
            disk_path=disk.get("path", ""), disk_fs=disk.get("fs", ""), disk_free_gb=disk.get("free_gb")
        )
        if disk.get("error"):
            net_facts["disk_error"] = str(disk["error"])[:200]
    return {
        **net_facts,
        "gpu_name": str(gpus[0].get("name", "")) if gpus else "",
        "gpu_count": len(gpus),
        "driver": str(gpus[0].get("driver", "")) if gpus else "",
        "power_limits_w": sorted({g["power_limit_w"] for g in gpus if g.get("power_limit_w") is not None}),
        "pcie_loaded": sorted(
            {
                f"gen{int((g.get('load') or {})['pcie_gen_loaded'])}x"
                f"{int((g.get('load') or {})['pcie_width_loaded'])}"
                for g in gpus
                if isinstance((g.get("load") or {}).get("pcie_gen_loaded"), (int, float))
                and isinstance((g.get("load") or {}).get("pcie_width_loaded"), (int, float))
            }
        ),
        "throttle_under_load": sorted(throttle),
        "hw_slowdown_gpus": hw,
        "topology": ",".join(f"{k}:{v}" for k, v in sorted(links.items())),
        "cpu_model": str(host.get("cpu_model", "")),
        "cpu_count": host.get("cpu_affinity") or host.get("cpu_count"),
        "torch": f"{torch_info.get('version', '')} ({torch_info.get('source', '')})",
        "torch_install_s": torch_info.get("install_s"),
        "duration_s": report.get("duration_s"),
    }


_COLLECTIVE_METRICS = ("allreduce_busbw_gbps", "alltoall_busbw_gbps")


def reference_entry(
    reference: Mapping[str, Mapping[str, Mapping[str, float]]], gpu_model: str, gpu_count: int
) -> tuple[str, int, dict[str, float]] | None:
    """(model key, entry GPU count, metrics) for a node: the entry with the largest GPU count <= the node's;
    None if the model has no reference. Collectives are only compared against an entry of the same count."""
    want = normalize_model(gpu_model)
    for model, entries in reference.items():
        if normalize_model(model) != want:
            continue
        counts = sorted(int(k) for k in entries if str(k).isdigit())
        usable = [c for c in counts if c <= gpu_count] or counts[:1]
        if not usable:
            return None
        c = usable[-1]
        metrics = dict(entries[str(c)])
        if c != gpu_count:
            metrics = {k: v for k, v in metrics.items() if k not in _COLLECTIVE_METRICS}
        return model, c, metrics
    return None


@dataclass(frozen=True)
class ProbeVerdict:
    ok: bool
    reason: str
    failures: tuple[str, ...] = ()
    metrics: dict[str, float | None] = field(default_factory=dict)
    thresholds: dict[str, float] = field(default_factory=dict)
    reference_key: str = ""
    facts: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "reason": self.reason,
            "failures": list(self.failures),
            "reference": self.reference_key,
            "metrics": dict(self.metrics),
            "thresholds": dict(self.thresholds),
            "facts": dict(self.facts),
        }


def check_net_floors(
    report: Mapping[str, Any], metrics: Mapping[str, float | None], floors: Mapping[str, float]
) -> list[str]:
    """Failures of the absolute network/disk floors (a metric that was not measured fails as missing)."""
    failures: list[str] = []
    for k, floor in sorted(floors.items()):
        v = metrics.get(k)
        sec = _net_section(report, k) if k in NET_FLOOR_SOURCES else None
        err = f" ({str(sec['error'])[:120]})" if sec is not None and sec.get("error") else ""
        if v is None:
            failures.append(f"{k}=missing (need >= {float(floor):g})")
        elif v < float(floor):
            failures.append(f"{k}={v:g} < {float(floor):g}{err}")
    return failures


def source_unavailable(report: Mapping[str, Any], failures: Sequence[str]) -> str:
    """The server error of the download source when it alone explains why the node failed ("" otherwise): on
    2026-12-28 Hugging Face answered 502 to every node in Asia while they downloaded 100-226 MB/s from R2."""
    out = ""
    for f in failures:
        sec = _net_section(report, f.split("=", 1)[0]) if f.startswith("net_") else None
        err = str((sec or {}).get("error") or (sec or {}).get("last_error") or "")
        if not re.search(r"HTTP (5\d\d|429)\b", err):
            return ""
        out = err
    return out


def qualify_node(
    report: Mapping[str, Any],
    *,
    gpu_model: str,
    gpu_count: int,
    reference: Mapping[str, Mapping[str, Mapping[str, float]]] | None = None,
    min_ratio: float = DEFAULT_MIN_RATIO,
    net_floors: Mapping[str, float] | None = None,
    cpu_floors: Mapping[str, float] | None = None,
) -> ProbeVerdict:
    """Pass iff the probe ran, every reference metric is >= `min_ratio` x its reference median, every
    network/disk metric in `net_floors` (MB/s; None = not checked) is >= its absolute floor and so is every
    CPU metric in `cpu_floors` (`DEFAULT_CPU_FLOORS`; a metric the probe did not measure fails)."""
    ref = DEFAULT_REFERENCE if reference is None else reference
    metrics = probe_metrics(report)
    facts = probe_facts(report)
    if not report.get("ok"):
        return ProbeVerdict(
            ok=False,
            reason=f"probe failed on the node: {str(report.get('error') or 'unknown error')[:300]}",
            failures=("probe_error",),
            metrics=metrics,
            facts=facts,
        )
    if facts["gpu_count"] < gpu_count:
        return ProbeVerdict(
            ok=False,
            reason=f"probe saw {facts['gpu_count']} GPUs, declared {gpu_count}",
            failures=("gpu_count",),
            metrics=metrics,
            facts=facts,
        )
    entry = reference_entry(ref, gpu_model, gpu_count)
    key = ""
    thresholds: dict[str, float] = {}
    failures: list[str] = []
    if entry is not None:
        model, count, ref_metrics = entry
        key = f"{model} x{count}"
        thresholds = {k: round(min_ratio * float(v), 4) for k, v in ref_metrics.items()}
        for k, thr in sorted(thresholds.items()):
            v = metrics.get(k)
            if v is None:
                failures.append(f"{k}=missing (need >= {thr:g})")
            elif v < thr:
                failures.append(f"{k}={v:g} < {thr:g} ({min_ratio:.0%} of {float(ref_metrics[k]):g})")
    floors = {k: float(v) for k, v in (net_floors or {}).items()}
    net_failures = check_net_floors(report, metrics, floors)
    cpu = {k: float(v) for k, v in (cpu_floors or {}).items()}
    cpu_failures = check_net_floors(report, metrics, cpu)
    reasons: list[str] = []
    if failures:
        reasons.append(f"node below performance reference ({key}): " + "; ".join(failures))
    if net_failures:
        reasons.append("node network/disk below floor: " + "; ".join(net_failures))
    if cpu_failures:
        reasons.append("node CPU below floor: " + "; ".join(cpu_failures))
    floors = {**floors, **cpu}
    net_failures = [*net_failures, *cpu_failures]
    if reasons:
        return ProbeVerdict(
            ok=False,
            reason=" | ".join(reasons),
            failures=tuple(failures + net_failures),
            metrics=metrics,
            thresholds={**thresholds, **floors},
            reference_key=key,
            facts=facts,
        )
    n_net = len(floors) - len(cpu)
    net_note = (f"; network/disk meet {n_net} floors" if n_net else "") + (
        f"; CPU meets {len(cpu)} floors" if cpu else ""
    )
    if entry is None:
        reason = f"no performance reference for {gpu_model}: node accepted unqualified{net_note}"
    else:
        reason = f"node meets the {key} reference ({len(thresholds)} metrics >= {min_ratio:.0%}){net_note}"
    return ProbeVerdict(
        ok=True,
        reason=reason,
        metrics=metrics,
        thresholds={**thresholds, **floors},
        reference_key=key,
        facts=facts,
    )


def node_info_fields(summary: Mapping[str, Any]) -> dict[str, str | float | bool]:
    """Flat scalar `SessionResult.node_info` fields from `ProbeVerdict.summary()` (the launch window keeps
    scalars only)."""
    out: dict[str, str | float | bool] = {
        "node_probe_ok": bool(summary.get("ok")),
        "node_probe_ref": str(summary.get("reference", "")),
    }
    for k, v in (summary.get("metrics") or {}).items():
        if isinstance(v, (int, float)):
            out[f"node_probe_{k}"] = float(v)
    f = summary.get("facts") or {}
    if f.get("pcie_loaded"):
        out["node_probe_pcie"] = ",".join(map(str, f["pcie_loaded"]))
    if f.get("power_limits_w"):
        out["node_probe_power_limits_w"] = ",".join(f"{float(x):g}" for x in f["power_limits_w"])
    if f.get("throttle_under_load"):
        out["node_probe_throttle"] = ",".join(map(str, f["throttle_under_load"]))
    if f.get("cpu_model"):
        out["node_probe_cpu"] = str(f["cpu_model"])[:80]
    for k, v in f.items():  # network sources: CDN host and time to first byte; data disk filesystem
        if k.startswith("net_") and (k.endswith("_ttfb_ms") and isinstance(v, (int, float))):
            out[f"node_probe_{k}"] = float(v)
        elif k.startswith("net_") and k.endswith("_host") and v:
            out[f"node_probe_{k}"] = str(v)[:80]
    if f.get("disk_fs"):
        out["node_probe_disk_fs"] = str(f["disk_fs"])
    return out


# =========================================================================================================
# S8 Lium host qualification helpers, 2-host king execution, and VRAM leak gate (TZ §9 #31, #36)
# =========================================================================================================

DEFAULT_BENCHMARK_TOLERANCE = 0.05  # +-5% of reference GPU runtime
DEFAULT_MAX_VRAM_LEAK_PCT_PER_HOUR = 2.0


@dataclass(frozen=True)
class HostProbeResult:
    ok: bool
    host_id: str
    country: str
    measured_ms: float
    reference_ms: float
    deviation_ratio: float
    reason: str


@dataclass(frozen=True)
class HostRunOutcome:
    host_id: str
    country: str
    gates_passed: bool
    score: float
    first_frame_ms: float
    sustained_min_fps: float


@dataclass(frozen=True)
class TwoHostKingSelection:
    ok: bool
    chosen: HostRunOutcome | None
    discarded: HostRunOutcome | None
    reason: str


def verify_host_benchmark(
    *,
    host_id: str,
    country: str,
    measured_ms: float,
    reference_ms: float,
    tolerance: float = DEFAULT_BENCHMARK_TOLERANCE,
) -> HostProbeResult:
    """Reject throttled or oversubscribed Lium hosts whose reference benchmark deviates > tolerance."""
    if reference_ms <= 0 or measured_ms <= 0:
        return HostProbeResult(
            ok=False,
            host_id=host_id,
            country=country,
            measured_ms=measured_ms,
            reference_ms=reference_ms,
            deviation_ratio=1.0,
            reason="invalid non-positive benchmark timing",
        )
    # Slow host -> positive deviation; allow slightly faster GPUs (up to -15%) but strictly cap slowdown
    slowdown = (measured_ms - reference_ms) / reference_ms
    ok = slowdown <= tolerance and slowdown >= -0.25
    return HostProbeResult(
        ok=ok,
        host_id=host_id,
        country=country,
        measured_ms=round(measured_ms, 3),
        reference_ms=round(reference_ms, 3),
        deviation_ratio=round(slowdown, 4),
        reason=(
            f"host {host_id} ({country}) within benchmark tolerance ({slowdown:+.2%})"
            if ok
            else f"host {host_id} ({country}) failed determinism probe ({slowdown:+.2%} > +{tolerance:.0%})"
        ),
    )


def select_best_king_host_run(
    run_a: HostRunOutcome,
    run_b: HostRunOutcome,
    *,
    require_distinct_countries: bool = True,
) -> TwoHostKingSelection:
    """Select the stronger passing king run across 2 independent Lium hosts (TZ §9 #31).

    Prevents a single throttled/hostile Lium host from artificially weakening the
    king's cached benchmark for an entire 24-hour evaluation window.
    """
    if run_a.host_id == run_b.host_id:
        return TwoHostKingSelection(
            ok=False,
            chosen=None,
            discarded=None,
            reason=f"two-host king verification requires distinct hosts (both ran on {run_a.host_id})",
        )
    if require_distinct_countries and run_a.country.upper() == run_b.country.upper():
        return TwoHostKingSelection(
            ok=False,
            chosen=None,
            discarded=None,
            reason=f"two-host king verification requires distinct countries (both in {run_a.country})",
        )

    passing = [r for r in (run_a, run_b) if r.gates_passed]
    if not passing:
        return TwoHostKingSelection(
            ok=False,
            chosen=None,
            discarded=None,
            reason="king failed hard gates on both independent Lium hosts",
        )
    if len(passing) == 1:
        chosen = passing[0]
        other = run_b if chosen is run_a else run_a
        return TwoHostKingSelection(
            ok=True,
            chosen=chosen,
            discarded=other,
            reason=(
                f"selected passing host {chosen.host_id} ({chosen.country}); "
                f"discarded failing host {other.host_id}"
            ),
        )

    # Both passed: pick higher score (protects king from minor thermal throttling on one host)
    chosen, other = (run_a, run_b) if run_a.score >= run_b.score else (run_b, run_a)
    return TwoHostKingSelection(
        ok=True,
        chosen=chosen,
        discarded=other,
        reason=(
            f"both hosts passed; selected higher king score {chosen.score:.4f} "
            f"on {chosen.host_id} ({chosen.country}) vs {other.score:.4f} on {other.host_id}"
        ),
    )


def check_vram_leak_slope(
    samples: Sequence[tuple[float, float]],
    *,
    max_pct_per_hour: float = DEFAULT_MAX_VRAM_LEAK_PCT_PER_HOUR,
) -> GateOutcome:
    """Gate `vram_leak_le_2pct_hr` (TZ §9 #36): OLS linear regression of VRAM growth over time.

    Args:
        samples: sequence of `(elapsed_seconds, vram_used_mb)` readings taken during
            a 30-min marathon or 2-h soak test.
    """
    from livecam.common.schemas import GateOutcome  # lazy: this file also runs stand-alone on GPU nodes

    if len(samples) < 3:
        return GateOutcome(
            name="vram_leak_le_2pct_hr",
            passed=False,
            value=999.0,
            threshold=max_pct_per_hour,
            reason="insufficient VRAM telemetry samples (< 3)",
        )

    ts = [float(t) for t, _ in samples]
    ys = [float(y) for _, y in samples]
    baseline_mb = ys[0]
    if baseline_mb <= 0.0:
        return GateOutcome(
            name="vram_leak_le_2pct_hr",
            passed=False,
            value=999.0,
            threshold=max_pct_per_hour,
            reason="invalid non-positive initial VRAM baseline",
        )

    mean_t = sum(ts) / len(ts)
    mean_y = sum(ys) / len(ys)
    var_t = sum((t - mean_t) ** 2 for t in ts)
    if var_t <= 1e-9:
        return GateOutcome(
            name="vram_leak_le_2pct_hr",
            passed=False,
            value=999.0,
            threshold=max_pct_per_hour,
            reason="zero time span across VRAM samples",
        )

    cov_ty = sum((t - mean_t) * (y - mean_y) for t, y in zip(ts, ys, strict=True))
    mb_per_sec = cov_ty / var_t
    pct_per_hour = round((mb_per_sec * 3600.0 / baseline_mb) * 100.0, 3)
    passed = pct_per_hour <= max_pct_per_hour
    return GateOutcome(
        name="vram_leak_le_2pct_hr",
        passed=passed,
        value=pct_per_hour,
        threshold=max_pct_per_hour,
        reason=(
            f"VRAM growth slope {pct_per_hour:+.2f}%/h <= {max_pct_per_hour:.1f}%/h"
            if passed
            else f"VRAM memory leak detected: slope {pct_per_hour:+.2f}%/h > {max_pct_per_hour:.1f}%/h"
        ),
    )


if __name__ == "__main__":
    sys.exit(node_main())
