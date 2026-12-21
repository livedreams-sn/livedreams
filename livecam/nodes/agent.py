"""S5 Hardened Lium node agent: RAM-only DEK wiping, sandbox isolation, anti-DoS (TZ §9 #5,#8,#11,#32,#33).

Isolation on Lium (docs/ops/edge-cases.md §1): the rented pod is itself a Sysbox container whose nested
dockerd has no `sysbox-runc`, so the miner runs under nested `runc` with the hardened flags of
`livecam.harness.sandbox` (`require_sysbox=False`, the default). `require_sysbox=True` is for nodes that
really have the Sysbox runtime. `--memory` is not enforced there, so the node script runs the memory
watchdog next to the container (`python -m livecam.harness.sandbox watchdog`).
"""

from __future__ import annotations

import ctypes
import os
import shlex
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from livecam.artifact.crypto import unseal_shards
from livecam.artifact.inspector import InspectionReport, safe_extract_tar
from livecam.common.schemas import ArtifactManifest
from livecam.harness.sandbox import (
    SANDBOX_GID,
    SANDBOX_UID,
    SandboxConfig,
    build_docker_run_cmd,
    gpus_flag_value,
)


def zero_bytearray(buf: bytearray) -> None:
    """Overwrite a mutable secret buffer in-place with zeros to minimize RAM lifetime of DEK."""
    if not buf:
        return
    for i in range(len(buf)):
        buf[i] = 0
    try:
        raw = (ctypes.c_char * len(buf)).from_buffer(buf)
        ctypes.memset(raw, 0, len(buf))
    except Exception:
        pass


def make_tree_readable(root: Path) -> None:
    """`chmod -R a+rX` without following links: the sandbox uid must read the extracted weights/code
    (tools such as `safetensors.save_file` write 0600)."""
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        os.chmod(dirpath, 0o755)
        for name in filenames:
            fp = os.path.join(dirpath, name)
            if not os.path.islink(fp):
                os.chmod(fp, 0o644)
        dirnames[:] = [d for d in dirnames if not os.path.islink(os.path.join(dirpath, d))]


@dataclass(frozen=True)
class AgentPrepResult:
    ok: bool
    extracted_dir: Path | None
    inspection: InspectionReport | None
    dek_zeroed: bool
    reason: str


def prepare_unsealed_artifact(
    *,
    shards_dir: Path,
    manifest: ArtifactManifest,
    dek_buffer: bytearray,
    expected_hotkey: str,
    verify_sig: Callable[[str, str, str], bool],
    work_root: Path,
    forbidden_hashes: tuple[str, ...] = (),
) -> AgentPrepResult:
    """Unseal shards, wipe DEK from RAM immediately, inspect tar (S1), and safely extract.

    Guarantees:
    1. `dek_buffer` is zeroed in RAM BEFORE inspection finishes or any container can start.
    2. If S1 inspection fails, zero extracted files remain on disk.
    """
    work_root.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="livecam_unseal_", dir=str(work_root)))
    tar_path = tmp_dir / "artifact.tar"
    extract_dir = tmp_dir / "extracted"
    dek_zeroed = False

    try:
        try:
            unseal_shards(
                shards_dir,
                manifest,
                tar_path,
                dek=bytes(dek_buffer),
                expected_hotkey=expected_hotkey,
                verify_sig=verify_sig,
            )
        finally:
            zero_bytearray(dek_buffer)
            dek_zeroed = True

        report = safe_extract_tar(
            tar_path,
            extract_dir,
            forbidden_hashes=forbidden_hashes,
        )
        # Remove raw tar regardless of outcome to minimize disk footprint
        tar_path.unlink(missing_ok=True)
        if not report.ok:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            return AgentPrepResult(
                ok=False,
                extracted_dir=None,
                inspection=report,
                dek_zeroed=dek_zeroed,
                reason=f"artifact inspection rejected: {report.summary}",
            )
        make_tree_readable(extract_dir)
        return AgentPrepResult(
            ok=True,
            extracted_dir=extract_dir,
            inspection=report,
            dek_zeroed=dek_zeroed,
            reason=f"unsealed and inspected cleanly ({report.summary})",
        )
    except Exception as exc:
        if not dek_zeroed:
            zero_bytearray(dek_buffer)
            dek_zeroed = True
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return AgentPrepResult(
            ok=False,
            extracted_dir=None,
            inspection=None,
            dek_zeroed=dek_zeroed,
            reason=f"unseal/extract failed: {exc}",
        )


def build_sysbox_miner_command(
    *,
    image: str,
    container_name: str,
    socket_dir: Path,
    shm_dir: Path,
    weights_dir: Path,
    gpu_count: int = 1,
    runtime: str | None = "sysbox-runc",
    enable_gpus: bool = True,
) -> list[str]:
    """Build hardened `docker run` command with strict network/FS/PID/CPU/RAM isolation.

    Enforces TZ §9 #8, #11, #32, #33:
    - `--network none` (no exfiltration, no remote API cheating)
    - `--read-only` + `--cap-drop ALL` + `no-new-privileges:true`, fixed unprivileged `--user`
    - `--runtime sysbox-runc` where the node has it (pass `runtime=None` on Lium pods: they are Sysbox
      containers themselves and their nested dockerd only offers runc)
    - `/weights:ro` mounted read-only; evaluation tapes are NEVER mounted into the container
    """
    cfg = SandboxConfig(
        image=image,
        socket_dir=socket_dir,
        shm_dir=shm_dir,
        weights_dir=weights_dir,
        gpu_count=gpu_count,
        enable_gpus=enable_gpus,
        runtime=runtime,
    )
    cmd = build_docker_run_cmd(cfg, container_name=container_name)
    # Belt-and-suspenders invariant assertions
    assert "--network" in cmd and cmd[cmd.index("--network") + 1] == "none"
    assert "--read-only" in cmd
    assert "--cap-drop" in cmd and cmd[cmd.index("--cap-drop") + 1] == "ALL"
    assert "--pids-limit" in cmd
    assert "--user" in cmd
    return cmd


@dataclass
class ArtifactFailureTracker:
    """Anti-DoS runtime failure tracker (TZ §9 #32).

    A crashing/OOM/fork-bombing container gets at most 1 retry on a *different*
    Lium host. Two failures across distinct hosts permanently reject the artifact
    for the window so an attacker cannot burn validator compute in an infinite retry loop.
    """

    max_distinct_host_failures: int = 2
    failures_by_artifact: dict[str, set[str]] = field(default_factory=dict)

    def record_failure(self, artifact_hash: str, host_id: str) -> tuple[bool, int]:
        """Record a runtime failure on `host_id`.

        Returns `(should_reject_artifact, distinct_host_failure_count)`.
        """
        hosts = self.failures_by_artifact.setdefault(artifact_hash, set())
        hosts.add(host_id)
        count = len(hosts)
        return count >= self.max_distinct_host_failures, count

    def should_retry(self, artifact_hash: str) -> bool:
        return len(self.failures_by_artifact.get(artifact_hash, ())) < self.max_distinct_host_failures


@dataclass(frozen=True)
class RemoteNodeRunSpec:
    """Hardened remote evaluation specification executed on a rented Lium GPU pod (TZ §9 #8/#33)."""

    image: str
    container_name: str
    gpu_count: int = 1
    cpus_per_gpu: int = 8
    memory_gb_per_gpu: int = 64
    pids_limit: int = 4096
    socket_dir: Path = Path("/run/livecam")
    shm_dir: Path = Path("/dev/shm/livecam")  # per-node ring dir (harness-owned), not the node's /dev/shm
    weights_dir: Path = Path("/var/lib/docker/livecam/weights")  # xfs work disk on Lium (not gocryptfs /root)
    require_sysbox: bool = False  # Lium pods are Sysbox containers whose nested dockerd has no sysbox-runc
    runtime: str | None = None  # explicit runtime when require_sysbox is False (None = runc)
    enable_gpus: bool = True
    gpu_devices: tuple[int, ...] | None = None
    uid: int = SANDBOX_UID
    gid: int = SANDBOX_GID
    shm_size_gb: int = 2
    jit_cache_gb: int = 4
    watchdog_python: str = "python3"  # interpreter with livecam installed (the harness venv on the node)
    watchdog_out: Path = Path("/var/lib/docker/livecam/watchdog.json")
    watchdog_interval_s: float = 1.0

    def sandbox_config(self) -> SandboxConfig:
        return SandboxConfig(
            image=self.image,
            socket_dir=self.socket_dir,
            shm_dir=self.shm_dir,
            weights_dir=self.weights_dir,
            gpu_count=self.gpu_count,
            cpus_per_gpu=self.cpus_per_gpu,
            memory_gb_per_gpu=self.memory_gb_per_gpu,
            pids_limit=self.pids_limit,
            enable_gpus=self.enable_gpus,
            runtime="sysbox-runc" if self.require_sysbox else self.runtime,
            gpu_devices=self.gpu_devices,
            uid=self.uid,
            gid=self.gid,
            shm_size_gb=self.shm_size_gb,
            jit_cache_gb=self.jit_cache_gb,
        )


def build_remote_node_sandbox_cmd(spec: RemoteNodeRunSpec, *, detach: bool = False) -> list[str]:
    """Build remote Lium pod docker command enforcing CPU/RAM/GPU/PID/network limits (#8/#33)."""
    cfg = spec.sandbox_config()
    cmd = build_docker_run_cmd(cfg, container_name=spec.container_name, detach=detach)
    # Verify all #8/#33 host-compute and isolation limits are present
    assert "--network" in cmd and cmd[cmd.index("--network") + 1] == "none"
    assert "--cpus" in cmd and cmd[cmd.index("--cpus") + 1] == str(spec.gpu_count * spec.cpus_per_gpu)
    expected_mem = f"{spec.gpu_count * spec.memory_gb_per_gpu}g"
    assert "--memory" in cmd and cmd[cmd.index("--memory") + 1] == expected_mem
    assert "--pids-limit" in cmd and cmd[cmd.index("--pids-limit") + 1] == str(spec.pids_limit)
    assert "--read-only" in cmd
    assert "--cap-drop" in cmd and cmd[cmd.index("--cap-drop") + 1] == "ALL"
    assert "--user" in cmd and cmd[cmd.index("--user") + 1] == f"{spec.uid}:{spec.gid}"
    if spec.enable_gpus:
        assert cmd[cmd.index("--gpus") + 1] == gpus_flag_value(cfg.devices())
    assert "--runtime" not in cmd or cmd[cmd.index("--runtime") + 1] != "nvidia"
    return cmd


def build_remote_node_eval_script(
    spec: RemoteNodeRunSpec,
    *,
    expected_gpu_model: str,
) -> str:
    """Generate a self-contained remote bash snippet: verify GPU (+ Sysbox if required), prepare the socket
    and ring directories for the sandbox uid, start the container detached, run the memory watchdog next to
    it and wait for the container. Exit code: the container's, or 137 when the watchdog killed it."""
    q = shlex.quote
    cfg = spec.sandbox_config()
    docker_cmd_str = " ".join(q(tok) for tok in build_remote_node_sandbox_cmd(spec, detach=True))
    sysbox_check = (
        'if ! docker info --format "{{json .Runtimes}}" | grep -q "sysbox-runc"; then '
        'echo "FATAL: sysbox-runc runtime required in production mode" >&2; exit 42; fi'
        if spec.require_sysbox
        else 'echo "INFO: nested runc sandbox (Lium pod = Sysbox); sysbox-runc not required"'
    )
    name = q(spec.container_name)
    sock, ring, out = q(str(spec.socket_dir)), q(str(spec.shm_dir)), q(str(spec.watchdog_out))
    watchdog = (
        f"{q(spec.watchdog_python)} -m livecam.harness.sandbox watchdog --container {name} "
        f"--budget-bytes {cfg.memory_budget_bytes} --interval {spec.watchdog_interval_s} --out {out}"
    )
    return "\n".join(
        [
            "set -euo pipefail",
            f"echo 'Verifying GPU hardware against {expected_gpu_model} (count={spec.gpu_count})'",
            "nvidia-smi --query-gpu=name,memory.total,uuid --format=csv,noheader",
            sysbox_check,
            f"mkdir -p {sock} {ring} \"$(dirname {out})\"",
            # the model binds its socket here: owned by the sandbox uid, closed to everyone else
            f"chown {spec.uid}:{spec.gid} {sock} && chmod 0750 {sock}",
            # rings are created by the harness (0600, chowned to the sandbox uid); the model cannot add files
            f"chown 0:0 {ring} && chmod 0711 {ring}",
            f"docker rm -f {name} >/dev/null 2>&1 || true",
            f"rm -f {out}",
            f"{docker_cmd_str} >/dev/null",
            f"{watchdog} >/dev/null 2>&1 &",
            "WD=$!",
            f"RC=$(docker wait {name} || echo 125)",
            'wait "$WD" || true',
            f"if grep -q '\"killed\": true' {out} 2>/dev/null; then RC=137; fi",
            f"docker rm -f {name} >/dev/null 2>&1 || true",
            'exit "$RC"',
        ]
    )
