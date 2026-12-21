"""WP3 hardened Docker container sandbox builder, memory watchdog & local subprocess launcher (ADR-002).

What the flags really hold on a Lium pod (measured, docs/ops/edge-cases.md §1): the pod itself is a Sysbox
container with a nested dockerd (runtimes `runc` + `nvidia`, no `sysbox-runc`), so the miner runs under
nested `runc`. `--network none`, `--read-only`, `--cap-drop ALL` + no-new-privileges + seccomp, `--pids-limit`
and `--gpus device=<n>` are enforced there. **`--memory` is NOT enforced in that nested Docker** (a child
allocated 3 GB under a 2 GiB limit and exited 0), so `MemoryWatchdog` polls the container's memory from the
host side and kills it above its budget; the flag is still passed for hosts where it works.

Other lessons baked into `build_docker_run_cmd`:
- the container runs as a fixed unprivileged uid (`--user`); the harness hands it the socket directory and
  the ring files (chown + 0750/0600), otherwise the model cannot bind its socket or map a ring (`EACCES`);
- GPUs are always pinned by device index (`--gpus device=<i,…>`) and `NVIDIA_VISIBLE_DEVICES` is set to the
  same devices (`void` without GPUs): an image `ENV NVIDIA_VISIBLE_DEVICES=all` under the `nvidia` runtime
  without `--gpus` exposes every GPU of the node, so `--runtime nvidia` is refused;
- `/tmp` stays `noexec`, and torch/Triton/CUDA JIT caches get their own exec-capable tmpfs (`/jit`):
  Triton dlopens its compiled C stubs, which fails on a `noexec` mount (real models die at start-up);
- compile/BLAS thread pools are sized by `--cpus` (`TORCHINDUCTOR_COMPILE_THREADS`, `OMP_NUM_THREADS`, …):
  inside the container `os.cpu_count()` is the node's (128), and Inductor/Triton pools sized by it exhaust a
  512 pids limit (`pthread_create failed`); the pids limit defaults to 4096;
- the model gets a private, size-limited `/dev/shm` (`--shm-size`); the frame rings are mounted from a
  per-session harness directory at `/run/livecam-shm` instead of sharing the node's `/dev/shm`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

SANDBOX_UID = 10001  # uid/gid of the miner process inside the container (miner_kit Dockerfiles use it)
SANDBOX_GID = 10001
CONTAINER_SOCKET_DIR = "/run/livecam"
CONTAINER_RING_DIR = "/run/livecam-shm"
CONTAINER_JIT_DIR = "/jit"
MAX_COMPILE_THREADS = 8


@dataclass(frozen=True)
class SandboxConfig:
    """Resource and isolation limits per GPU per TZ §6 WP3 (see the module docstring for the why)."""

    image: str
    socket_dir: Path
    shm_dir: Path  # harness ring directory (per session), mounted at /run/livecam-shm
    weights_dir: Path | None = None
    gpu_count: int = 1
    cpus_per_gpu: int = 8
    memory_gb_per_gpu: int = 64
    pids_limit: int = 4096
    enable_gpus: bool = False  # True on Linux NVIDIA nodes; False for CPU dummy container tests
    runtime: str | None = None  # e.g. "runsc" (gVisor) / "sysbox-runc"; None = the daemon default (runc)
    gpu_devices: tuple[int, ...] | None = None  # host device indices; default 0..gpu_count-1
    uid: int = SANDBOX_UID
    gid: int = SANDBOX_GID
    shm_size_gb: int = 2  # private /dev/shm of the container
    tmp_size_gb: int = 1  # noexec scratch /tmp
    jit_cache_gb: int = 4  # exec-capable tmpfs for torch inductor / Triton / CUDA kernel caches
    compile_threads: int | None = None  # default min(cpus, 8)

    @property
    def cpus(self) -> int:
        return max(1, self.gpu_count * self.cpus_per_gpu)

    @property
    def memory_gb(self) -> int:
        return max(1, self.gpu_count * self.memory_gb_per_gpu)

    @property
    def memory_budget_bytes(self) -> int:
        return self.memory_gb * 1024**3

    def devices(self) -> tuple[int, ...]:
        devs = self.gpu_devices if self.gpu_devices is not None else tuple(range(self.gpu_count))
        if len(devs) != self.gpu_count or len(set(devs)) != len(devs) or any(d < 0 for d in devs):
            raise ValueError(f"gpu_devices {devs} must be {self.gpu_count} distinct non-negative indices")
        return tuple(devs)


def gpus_flag_value(devices: tuple[int, ...]) -> str:
    """`--gpus` value pinning exact devices. Docker parses it as CSV, so a list must be quoted itself."""
    ids = ",".join(str(d) for d in devices)
    return f"device={ids}" if len(devices) == 1 else f'"device={ids}"'


def sandbox_env(cfg: SandboxConfig) -> dict[str, str]:
    """Environment of the miner process: contract variables + start-up defaults that keep JIT models
    alive."""
    threads = str(cfg.compile_threads or min(cfg.cpus, MAX_COMPILE_THREADS))
    cpus = str(cfg.cpus)
    env = {
        "LIVECAM_SOCKET_PATH": f"{CONTAINER_SOCKET_DIR}/model.sock",
        "LIVECAM_SHM_DIR": CONTAINER_RING_DIR,
        "HOME": CONTAINER_JIT_DIR,
        "XDG_CACHE_HOME": f"{CONTAINER_JIT_DIR}/cache",
        "TORCHINDUCTOR_CACHE_DIR": f"{CONTAINER_JIT_DIR}/inductor",
        "TRITON_CACHE_DIR": f"{CONTAINER_JIT_DIR}/triton",
        "CUDA_CACHE_PATH": f"{CONTAINER_JIT_DIR}/nv",
        "TORCHINDUCTOR_COMPILE_THREADS": threads,
        "OMP_NUM_THREADS": cpus,
        "MKL_NUM_THREADS": cpus,
        "OPENBLAS_NUM_THREADS": cpus,
        "NUMEXPR_MAX_THREADS": cpus,
        "TOKENIZERS_PARALLELISM": "false",
    }
    env["NVIDIA_VISIBLE_DEVICES"] = (
        ",".join(str(d) for d in cfg.devices()) if cfg.enable_gpus else "void"
    )
    return env


def build_docker_run_cmd(cfg: SandboxConfig, *, container_name: str, detach: bool = False) -> list[str]:
    """Construct a network-isolated, read-only, non-privileged `docker run` command."""
    if cfg.runtime == "nvidia":
        raise ValueError("--runtime nvidia is refused: pin GPUs with --gpus device=<n> (enable_gpus=True)")
    if cfg.pids_limit < 64:
        raise ValueError("pids_limit below 64 cannot run a real model")
    cmd = ["docker", "run"]
    cmd.append("-d" if detach else "--rm")
    cmd += [
        "--name",
        container_name,
        "--user",
        f"{cfg.uid}:{cfg.gid}",
        "--network",
        "none",
        "--read-only",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges:true",
        "--pids-limit",
        str(cfg.pids_limit),
        "--cpus",
        str(cfg.cpus),
        "--memory",
        f"{cfg.memory_gb}g",
        "--memory-swap",
        f"{cfg.memory_gb}g",  # no swap on top of the memory limit (where the limit is enforced)
        "--ipc",
        "private",
        "--shm-size",
        f"{cfg.shm_size_gb}g",
        "--tmpfs",
        f"/tmp:rw,noexec,nosuid,nodev,size={cfg.tmp_size_gb}g",
        "--tmpfs",
        f"{CONTAINER_JIT_DIR}:rw,exec,nosuid,nodev,size={cfg.jit_cache_gb}g,mode=1777",
        "-v",
        f"{cfg.socket_dir.resolve()}:{CONTAINER_SOCKET_DIR}:rw",
        "-v",
        f"{cfg.shm_dir.resolve()}:{CONTAINER_RING_DIR}:rw",
    ]
    for key, value in sandbox_env(cfg).items():
        cmd.extend(["-e", f"{key}={value}"])
    if cfg.weights_dir is not None:
        cmd.extend(["-v", f"{cfg.weights_dir.resolve()}:/weights:ro"])
    if cfg.runtime:
        cmd.extend(["--runtime", cfg.runtime])
    if cfg.enable_gpus:
        cmd.extend(["--gpus", gpus_flag_value(cfg.devices())])
    cmd.append(cfg.image)
    return cmd


def prepare_sandbox_dirs(socket_dir: Path, ring_dir: Path, *, uid: int, gid: int) -> None:
    """Host-side directories for one sandboxed session (needs root for the chown).

    socket dir: owned by the sandbox uid, 0750 (the model binds `model.sock` there; root reaches it anyway).
    ring dir: harness-owned, 0711 (the model can open the ring files it was given, but cannot list or create
    files there); the rings themselves are created 0600 and chowned by `ShmRingBuffer.create(owner=...)`.
    """
    socket_dir.mkdir(parents=True, exist_ok=True)
    ring_dir.mkdir(parents=True, exist_ok=True)
    os.chown(socket_dir, uid, gid)
    os.chmod(socket_dir, 0o750)
    os.chmod(ring_dir, 0o711)


# ---------------------------------------------------------------------------------------------------------
# Memory watchdog (--memory is not enforced in the nested Docker of a Lium pod)
# ---------------------------------------------------------------------------------------------------------

Runner = Callable[[list[str], float], tuple[int, str]]
_UNITS = {"b": 1, "kb": 10**3, "mb": 10**6, "gb": 10**9, "tb": 10**12,
          "kib": 1024, "mib": 1024**2, "gib": 1024**3, "tib": 1024**4}


def _run(cmd: list[str], timeout_s: float) -> tuple[int, str]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        return 127, str(exc)
    return p.returncode, p.stdout


def parse_docker_mem_usage(text: str) -> int | None:
    """`docker stats --format '{{.MemUsage}}'` ("1.5GiB / 2GiB") → used bytes."""
    m = re.match(r"\s*([0-9.]+)\s*([A-Za-z]+)", text)
    if m is None:
        return None
    unit = _UNITS.get(m.group(2).lower())
    return int(float(m.group(1)) * unit) if unit else None


def cgroup_dir_of(
    pid: int, *, proc: Path = Path("/proc"), sys_fs: Path = Path("/sys/fs/cgroup")
) -> Path | None:
    """cgroup v2 directory of a host pid (`0::/docker/<id>` → /sys/fs/cgroup/docker/<id>)."""
    try:
        lines = (proc / str(pid) / "cgroup").read_text().splitlines()
    except OSError:
        return None
    for line in lines:
        if line.startswith("0::"):
            d = sys_fs / line[3:].lstrip("/")
            return d if d.is_dir() else None
    return None


def cgroup_memory_bytes(cg: Path, *, proc: Path = Path("/proc")) -> int | None:
    """Memory the container's processes hold: `anon` + `shmem` of `memory.stat` (own allocations, tmpfs,
    /dev/shm) when the controller is delegated, else `memory.current`, else the summed RSS of the processes in
    `cgroup.procs` (nested Sysbox pods may not delegate the memory controller). The page cache of the files a
    model reads is not counted: the kernel reclaims it, and Realita reads ~70 GB of weights at start-up."""
    try:
        stat = dict(
            (k, int(v)) for k, v in (ln.split() for ln in (cg / "memory.stat").read_text().splitlines() if ln)
        )
        if "anon" in stat:
            return stat["anon"] + stat.get("shmem", 0)
    except (OSError, ValueError):
        pass
    try:
        return int((cg / "memory.current").read_text().strip())
    except (OSError, ValueError):
        pass
    try:
        pids = [int(x) for x in (cg / "cgroup.procs").read_text().split()]
    except (OSError, ValueError):
        return None
    total = 0
    for pid in pids:
        try:
            for line in (proc / str(pid) / "status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    total += int(line.split()[1]) * 1024
                    break
        except (OSError, ValueError, IndexError):
            continue
    return total


@dataclass
class ContainerHandle:
    """A started sandbox container; `host_pid` is its init process as seen from the host (recorded right
    after start: `docker inspect` can hang later, e.g. on a ptrace-stopped container)."""

    name: str
    host_pid: int | None = None
    runner: Runner = _run

    @classmethod
    def attach(cls, name: str, *, runner: Runner = _run, timeout_s: float = 10.0) -> ContainerHandle:
        rc, out = runner(["docker", "inspect", "-f", "{{.State.Pid}}", name], timeout_s)
        pid = int(out.strip()) if rc == 0 and out.strip().isdigit() and int(out.strip()) > 0 else None
        return cls(name=name, host_pid=pid, runner=runner)

    def memory_bytes(self) -> int | None:
        if self.host_pid is not None:
            cg = cgroup_dir_of(self.host_pid)
            if cg is not None:
                used = cgroup_memory_bytes(cg)
                if used is not None:
                    return used
        cmd = ["docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", self.name]
        rc, out = self.runner(cmd, 15.0)
        return parse_docker_mem_usage(out) if rc == 0 else None

    def kill(self, *, docker_timeout_s: float = 10.0) -> str:
        """Kill the container for sure. `docker kill` first; if it fails or hangs (a ptrace-stopped init
        keeps docker kill/rm/logs/inspect waiting), SIGCONT + SIGKILL the init from the host (killing a pid
        namespace's init kills every process in it) and `cgroup.kill` the whole group."""
        rc, _ = self.runner(["docker", "kill", "--signal", "KILL", self.name], docker_timeout_s)
        how = "docker kill"
        if rc != 0 and self.host_pid is not None:
            how = "host SIGKILL"
            for sig in (signal.SIGCONT, signal.SIGKILL):
                try:
                    os.kill(self.host_pid, sig)
                except (ProcessLookupError, PermissionError):
                    break
            cg = cgroup_dir_of(self.host_pid)
            # never our own cgroup: a pid that shares it is not a container (cgroup.kill would kill us too)
            if cg is not None and cg != cgroup_dir_of(os.getpid()):
                try:
                    (cg / "cgroup.kill").write_text("1")
                    how += " + cgroup.kill"
                except OSError:
                    pass
        self.runner(["docker", "rm", "-f", self.name], docker_timeout_s)
        return how


@dataclass
class WatchdogResult:
    killed: bool = False
    reason: str = ""
    peak_bytes: int = 0
    samples: int = 0
    unreadable: int = 0
    kill_method: str = ""

    def to_json(self) -> str:
        return json.dumps(self.__dict__, sort_keys=True)


@dataclass
class MemoryWatchdog:
    """Kill the sandbox container when its memory goes above `budget_bytes` (host-side, every `interval_s`).

    `probe` returns the container's current memory (None = unreadable); `kill` must not return before the
    container is gone. Both are injectable for tests.
    """

    budget_bytes: int
    probe: Callable[[], int | None]
    kill: Callable[[], str]
    interval_s: float = 1.0
    result: WatchdogResult = field(default_factory=WatchdogResult)

    def check_once(self) -> bool:
        """One sample; returns True if the container was killed."""
        used = self.probe()
        self.result.samples += 1
        if used is None:
            self.result.unreadable += 1
            return False
        self.result.peak_bytes = max(self.result.peak_bytes, used)
        if used > self.budget_bytes:
            self.result.killed = True
            gib = 1024**3
            self.result.reason = (
                f"memory {used / gib:.2f} GiB above the sandbox budget {self.budget_bytes / gib:.2f} GiB"
            )
            self.result.kill_method = self.kill()
            return True
        return False

    def run(self, stop: threading.Event, *, max_s: float | None = None) -> WatchdogResult:
        t_end = None if max_s is None else time.monotonic() + max_s
        while not stop.is_set() and (t_end is None or time.monotonic() < t_end):
            if self.check_once():
                break
            stop.wait(self.interval_s)
        return self.result


def watch_container(name: str, *, budget_bytes: int, interval_s: float = 1.0, max_s: float | None = None,
                    out: Path | None = None) -> WatchdogResult:
    """Watch a running container until it exits (or `max_s`), killing it above `budget_bytes`."""
    handle = ContainerHandle.attach(name)
    stop = threading.Event()

    def _probe() -> int | None:
        if handle.host_pid is not None:
            gone = not Path(f"/proc/{handle.host_pid}").exists()
        else:
            rc, out = handle.runner(["docker", "inspect", "-f", "{{.State.Running}}", name], 10.0)
            gone = rc != 0 or out.strip() != "true"
        if gone:
            stop.set()  # the container exited
            return None
        return handle.memory_bytes()

    dog = MemoryWatchdog(budget_bytes=budget_bytes, probe=_probe, kill=handle.kill, interval_s=interval_s)
    res = dog.run(stop, max_s=max_s)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(res.to_json(), encoding="utf-8")
    return res


def _watchdog_main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m livecam.harness.sandbox watchdog")
    ap.add_argument("cmd", choices=["watchdog"])
    ap.add_argument("--container", required=True)
    ap.add_argument("--budget-bytes", type=int, required=True)
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("--max-s", type=float, default=None)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    res = watch_container(a.container, budget_bytes=a.budget_bytes, interval_s=a.interval, max_s=a.max_s,
                          out=a.out)
    print(res.to_json(), flush=True)
    return 3 if res.killed else 0


def launch_python_artifact(
    module: str,
    *,
    socket_path: Path,
    shm_dir: Path,
    extra_env: dict[str, str] | None = None,
) -> subprocess.Popen[bytes]:
    """Launch a local Python artifact server in an isolated subprocess (macOS/dev ADR-002)."""
    env = os.environ.copy()
    env["LIVECAM_SOCKET_PATH"] = str(socket_path)
    env["LIVECAM_SHM_DIR"] = str(shm_dir)
    if extra_env:
        env.update(extra_env)
    return subprocess.Popen(
        [sys.executable, "-m", module],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


if __name__ == "__main__":
    raise SystemExit(_watchdog_main())
