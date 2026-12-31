# ruff: noqa: E501  (shell templates)
"""Miner code on a rented node runs only inside containers (sandbox mode of `LiumRemoteEvaluator`).

Why: the validator's harness, the window's tapes, the recordings and the result files live on the node. Run as
root next to them (the simulator's path), a miner's `setup.sh` / `serve.sh` could read the tapes ahead of the
session, rewrite a recording or an `error.txt`, or leave a process behind; the validator therefore could not
trust anything the node reported. In sandbox mode the miner never runs on the node itself:

  1. base image (validator, before any miner code): the node's own root filesystem imported as an image
     (`docker import`, ~40 s for the 9.7 GB Lium PyTorch template: the exact environment adapters are
     written for, no registry pull), or the miner's own image when the adapter declares one (`model.json`
     `image`: a mirrored `docker save` tar from the validator's bucket, else `docker pull` of a pinned ref);
  2. setup container (miner code, network on): `setup.sh` runs as root *inside* a container that sees only
     the miner's workspace (mounted at the remote root, e.g. /root/sim, so `$SIM` keeps its meaning), a copy
     of the validator's node bundle and harness venv (`$SIM/code`, `$SIM/hvenv`: adapters may use or extend
     them), the adapter's mirrored asset directories and its GPUs. Tapes, portraits, recordings, the
     validator's own venv and the presigned URLs are on the node, never mounted. The container is then
     committed (`livecam-model:run`): everything setup installed outside the workspace (apt packages, pip
     into the system Python) is in that image;
  3. serve container (miner code, no network): the committed image runs `serve.sh` as uid 10001 with every
     capability dropped, `no-new-privileges`, the default seccomp profile, `--network none` (loopback only),
     its own pid / IPC namespaces, a pids limit, a memory limit plus a host-side memory watchdog (the limit is
     not enforced in every nested Docker), exactly its GPUs (`--gpus device=…`). It sees the same workspace
     (owned by uid 10001 now, writable: scratch outputs and weight caches) and two exchange directories: the
     socket directory (/run/livecam) and the frame-ring directory (/run/livecam-shm, rings created and handed
     over by the harness);
  4. the harness (validator code, root, on the node) connects to the socket through the host path, plays the
     tapes, records, writes `error.txt` / results in directories no container can reach. Node-side fault
     labels are therefore the validator's own in this mode.

Writable container root file system: the workspace has to be writable anyway (real models write caches and
scratch files at run time, e.g. Vidu's MXFP8 weight cache), so a read-only rootfs would add nothing the
validator relies on while breaking models that write to `$HOME`; `/root` is handed to uid 10001 at the end of
setup. A model that fills the disk only fails its own run (an infrastructure fault on the node: retried, then
held for an operator after `hold_after_unattributed`).

Everything here is a pure shell-script builder (unit-tested); `LiumRemoteEvaluator` runs them over SSH.
"""

from __future__ import annotations

import re
import shlex
from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field, field_validator

from livecam.harness.sandbox import SANDBOX_GID, SANDBOX_UID, gpus_flag_value

# pinned in the validator manifest (compute.sandbox): equal conditions for miners on every validator
SANDBOX_VERSION = "sandbox-v1"
# on the Docker volume: bind-mountable (Lium's /root is a gocryptfs FUSE mount, nested Docker cannot mount it)
SB_ROOT = "/var/lib/docker/lcsb"
SB_WS = f"{SB_ROOT}/ws"  # the miner's workspace (mounted at the remote root inside the containers)
SB_WS_ALT = "/lcsb/ws"  # the workspace on the node's root overlay when that has more room (SB_WS links to it)
SB_SOCK_DIR = f"{SB_ROOT}/sock"  # -> /run/livecam (the model binds model.sock here)
SB_ADAPTER = f"{SB_ROOT}/adapter"  # the pushed adapter, staged; copied to $SIM/model once the workspace exists
# uv-managed CPython of the harness venv (read-only in the containers, at the same path). Not under
# /var/lib/docker: a mount there creates that directory in the container, and adapters that look for the node's
# Docker volume (flashhead env.sh) then write their weights into the container layer.
SB_PY = "/opt/livecam-py"
SB_BIN = f"{SB_ROOT}/bin"  # uv binary (-> /usr/local/bin/uv, read-only)
SB_RING_DIR = "/dev/shm/lcsb"  # -> /run/livecam-shm (tmpfs: frame rings are mmapped at 24+ fps)
SB_SERVE_PID = f"{SB_ROOT}/serve.pid"
CONTAINER_SOCKET_DIR = "/run/livecam"
CONTAINER_RING_DIR = "/run/livecam-shm"
SB_SOCKET = f"{SB_SOCK_DIR}/model.sock"  # host path the harness connects to
BASE_POD = "livecam-base:pod"
BASE_TAG = "livecam-base:run"
MODEL_TAG = "livecam-model:run"
SETUP_NAME = "lc-setup"
SERVE_NAME = "lc-serve"
# The pod's environment (PID 1) that an imported root file system loses; carried into the base image.
POD_ENV_KEEP = (
    "PATH",
    "LD_LIBRARY_PATH",
    "CUDA_HOME",
    "CUDA_VERSION",
    "NVIDIA_DRIVER_CAPABILITIES",
    "NVIDIA_REQUIRE_CUDA",
    "PIP_BREAK_SYSTEM_PACKAGES",
    "LANG",
    "LC_ALL",
    "SHELL",
    "PYTHONUNBUFFERED",
)
# System packages of the base image besides the Lium template. The miner guide has miners install exactly these on
# the pod where they run `arena-lite sandbox`, and that pod's file system is their base image: without the same
# packages here an adapter passes on their pod and crashes on ours (MediaPipe loads libGLESv2 at run time).
BASE_APT_PACKAGES = (
    "ffmpeg", "tesseract-ocr", "libgl1", "libegl1", "libgles2", "libglib2.0-0t64",
)  # fmt: skip
# Contents excluded from the imported root file system (the directories stay): pseudo file systems, the node's
# Docker volume (the validator's sandbox directories), /root (the validator's harness, tapes and results),
# runtime state and temporary files.
POD_IMPORT_EXCLUDES = (
    "./proc/*", "./sys/*", "./dev/*", "./run/*", "./tmp/*", "./var/tmp/*", "./var/lib/docker", "./root/*", "./lcsb",
)  # fmt: skip
_REF = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/:@+-]{0,255}$")
_REL = re.compile(r"^[A-Za-z0-9._][A-Za-z0-9._/+-]{0,511}$")


class ImageSpec(BaseModel):
    """`model.json` `image`: the miner's own base image instead of the node's root file system.

    `asset` + `path`: a `docker save` tar (plain or zstd) inside one of the adapter's mirrored assets, loaded
    by the validator as soon as that file is verified (the rest of the asset keeps streaming); `ref` is the
    tag the tar carries. Without a mirror of that asset the validator pulls `pull` (a pinned ref) instead.
    """

    model_config = ConfigDict(extra="forbid")

    ref: str
    asset: str | None = None
    path: str | None = None
    pull: str | None = None

    @field_validator("ref", "pull")
    @classmethod
    def _ref(cls, v: str | None) -> str | None:
        if v is not None and not _REF.match(v):
            raise ValueError(f"bad image reference {v!r}")
        return v

    @field_validator("path")
    @classmethod
    def _path(cls, v: str | None) -> str | None:
        if v is not None and (not _REL.match(v) or ".." in v.split("/")):
            raise ValueError(f"bad image path {v!r}")
        return v


@dataclass(frozen=True)
class SandboxPlan:
    """What the scripts need about one run: the remote root, the GPUs and the adapter's asset directories."""

    remote: str  # the evaluator's remote root (/root/sim): mount point of the workspace in the containers
    gpu_count: int
    asset_dests: tuple[str, ...] = ()
    gpu_devices: tuple[int, ...] | None = None
    memory_fraction: float = 0.85  # of the pod's RAM (`RAM_LIMIT_SH`): the container's limit and the watchdog's budget
    shm_gb: int | None = None  # private /dev/shm of the serve container (default 8 GB per GPU, 16..64)
    tmp_gb: int = 16  # exec-capable tmpfs /tmp of the serve container
    workspace_gb: float = 0.0  # free space the workspace needs (the adapter's min_disk_gb, pod-base mode)

    def devices(self) -> tuple[int, ...]:
        return self.gpu_devices if self.gpu_devices is not None else tuple(range(self.gpu_count))

    @property
    def gpus(self) -> str:
        return gpus_flag_value(self.devices())

    @property
    def shm(self) -> int:
        return self.shm_gb or max(16, min(64, 8 * self.gpu_count))

    @property
    def pids(self) -> int:
        return 16384 + 4096 * self.gpu_count  # compile-worker pools are sized by the node's CPU count


# RAM the pod may use, in bytes → $RAM. /proc/meminfo shows the whole machine: a pod with some of its GPUs has a
# cgroup limit far below it (2026-12-31: 120 GB of 270), and a model allowed to use more takes the pod down.
RAM_LIMIT_SH = """RAM=$(awk '/MemTotal/ {printf "%d", $2 * 1024}' /proc/meminfo)
for f in /sys/fs/cgroup/memory.max /sys/fs/cgroup/memory/memory.limit_in_bytes; do
  L=$(cat "$f" 2>/dev/null || true)
  case "$L" in ''|*[!0-9]*) ;; *) [ "${#L}" -lt 16 ] && [ "$L" -lt "$RAM" ] && RAM=$L ;; esac
done"""

# Sourced by the miner's scripts (BASH_ENV): when a command fails, the log names the file, the line and the exit
# code. A script with `set -e` can stop without a word otherwise (2026-12-31: `ldd --version | head -1`).
TRACE_FILE = "/.lcsb-trace.sh"
TRACE_SH = """unset BASH_ENV; __lc_dir=$PWD
__lc_err() {
  local rc=$1 line=$2 file=$3 path=$3 text=""
  case "$path" in /*) ;; *) path="$__lc_dir/$path" ;; esac
  text=$(sed -n "${line}p" "$path" 2>/dev/null) || true
  echo "[livecam] ${file##*/} line $line: exit $rc: ${text:0:200}" >&2
}
set -E; trap '__lc_err "$?" "$LINENO" "${BASH_SOURCE[0]:-$0}"' ERR
"""


def _q(s: str) -> str:
    return shlex.quote(s)


def _mounts(plan: SandboxPlan, *, serve: bool) -> list[str]:
    m = [
        "-v", f"{SB_WS}:{plan.remote}",
        "-v", f"{SB_PY}:{SB_PY}:ro",
        "-v", f"{SB_BIN}/uv:/usr/local/bin/uv:ro",
    ]  # fmt: skip
    for d in plan.asset_dests:
        m += ["-v", f"{d}:{d}"]
    if serve:
        m += ["-v", f"{SB_SOCK_DIR}:{CONTAINER_SOCKET_DIR}", "-v", f"{SB_RING_DIR}:{CONTAINER_RING_DIR}"]
    return m


def _env(plan: SandboxPlan) -> list[str]:
    r = plan.remote
    env = {
        "SIM": r,
        "HOME": "/root",
        "LIVECAM_SANDBOX": "1",
        # downloads and package caches stay in the workspace (not in the committed image)
        "HF_HOME": f"{r}/.cache/huggingface",
        "UV_CACHE_DIR": f"{r}/.cache/uv",
        "PIP_CACHE_DIR": f"{r}/.cache/pip",
    }
    out: list[str] = []
    for k, v in env.items():
        out += ["-e", f"{k}={v}"]
    return out


def stop_containers_script(names: Sequence[str] = (SERVE_NAME, SETUP_NAME)) -> str:
    """Kill the miner's containers for sure: `docker kill`, else (a ptrace-stopped init keeps docker waiting,
    edge-cases C7) SIGCONT + SIGKILL of the container's init from the host, then remove them."""
    lines = []
    for n in names:
        lines.append(
            f"p=$(timeout 10 docker inspect -f '{{{{.State.Pid}}}}' {n} 2>/dev/null || true); "
            f"timeout 20 docker kill {n} >/dev/null 2>&1 || "
            f'{{ [ -n "$p" ] && [ "$p" != 0 ] && kill -CONT "$p" 2>/dev/null; '
            f'[ -n "$p" ] && [ "$p" != 0 ] && kill -KILL "$p" 2>/dev/null; }}; '
            f"timeout 20 docker rm -f {n} >/dev/null 2>&1 || true"
        )
    return "\n".join(lines) + "\n"


def prepare_script(plan: SandboxPlan) -> str:
    """Workspace + exchange directories, the miner's copies of the node bundle and the harness venv, the uv
    binary. Validator code only (an error here is infra)."""
    r = plan.remote
    return f"""set -e
command -v docker >/dev/null || {{ echo "SB_PREPARE_FAILED no docker"; exit 0; }}
timeout 60 docker info >/dev/null 2>&1 || {{ echo "SB_PREPARE_FAILED docker daemon not answering"; exit 0; }}
{stop_containers_script().strip()}
mkdir -p {SB_ROOT} {SB_SOCK_DIR} {SB_BIN} {SB_RING_DIR}
# the workspace goes to whichever of the node's two bind-mountable file systems has more room (the Docker volume
# or the root overlay; /root is gocryptfs FUSE and cannot be bind-mounted): Lium sizes them independently
if [ ! -e {SB_WS} ]; then
  FR=$(df -B1 --output=avail / | tail -1); FD=$(df -B1 --output=avail /var/lib/docker | tail -1)
  if [ "$FR" -gt "$FD" ]; then mkdir -p {SB_WS_ALT}; ln -s {SB_WS_ALT} {SB_WS}; else mkdir -p {SB_WS}; fi
fi
WF=$(df -B1 --output=avail {SB_WS}/ | tail -1)
echo "SB_DISK ws=$(readlink -f {SB_WS}) ws_free=$WF docker_free=$(df -B1 --output=avail /var/lib/docker | tail -1)"
[ "$WF" -lt {int(plan.workspace_gb * 1e9)} ] && {{ echo "SB_TOO_SMALL workspace has $(( WF / 1000000000 )) GB free, the adapter needs {plan.workspace_gb:.0f} GB"; exit 0; }}
rm -rf {SB_WS}/code {SB_WS}/hvenv {SB_WS}/model
cp -a {SB_ADAPTER} {SB_WS}/model
cp -a {r}/code {SB_WS}/code
cp -a {r}/hvenv {SB_WS}/hvenv
install -m 0755 "$(command -v uv || echo "$HOME/.local/bin/uv")" {SB_BIN}/uv
mkdir -p {SB_WS}/out {SB_WS}/portraits {SB_WS}/.cache
chmod 755 {SB_ROOT} {SB_WS}/
echo SB_PREPARED
"""


def pod_base_script() -> str:
    """The node's root file system as the base image (once per node) with the pod's runtime environment."""
    excludes = " ".join(f"--exclude={x}" for x in POD_IMPORT_EXCLUDES)
    keep = "|".join(POD_ENV_KEEP)
    return f"""set -o pipefail
if ! docker image inspect {BASE_POD} >/dev/null 2>&1; then
  t0=$(date +%s)
  CHANGES=()
  while IFS= read -r kv; do CHANGES+=(--change "ENV $kv"); done < <(tr '\\0' '\\n' < /proc/1/environ | grep -E '^({keep})=')
  tar --one-file-system --numeric-owner -C / -cf - {excludes} . 2>/dev/null | docker import "${{CHANGES[@]}}" - {BASE_POD} >/dev/null
  rc=$?
  docker image inspect {BASE_POD} >/dev/null 2>&1 || {{ echo "SB_BASE_FAILED import rc=$rc"; exit 0; }}
  echo "SB_BASE_IMPORT_S $(( $(date +%s) - t0 ))"
fi
docker tag {BASE_POD} {BASE_TAG}
echo "SB_BASE_OK pod $(docker image inspect -f '{{{{.Size}}}}' {BASE_TAG})"
"""


def image_base_script(spec: ImageSpec, *, asset_dest: str | None, asset_name: str | None, wait_s: int) -> str:
    """The miner's image: load the mirrored `docker save` tar once it is verified (`<dest>/<path>` exists only
    then), or pull the pinned ref when the asset has no mirror on this node. Prints SB_BASE_OK / SB_BASE_FAILED
    (load of a verified tar failing = the miner's image) / SB_BASE_INFRA (transfer or registry problems)."""
    ref = _q(spec.ref)
    lines = ["set -o pipefail", f"docker rmi -f {BASE_TAG} >/dev/null 2>&1 || true"]
    lines.append(f"if docker image inspect {ref} >/dev/null 2>&1; then echo SB_IMAGE_CACHED; else")
    if spec.asset and spec.path and asset_dest and asset_name:
        f = _q(f"{asset_dest}/{spec.path}")
        meta = f"{asset_dest}/.assets/{asset_name}"
        lines += [
            f"if [ -f {_q(meta)}.fetching ] || [ -f {_q(meta)}.complete ]; then",
            "  t0=$(date +%s)",
            f"  until [ -e {f} ]; do",
            f"    [ -f {_q(meta)}.failed ] && {{ echo 'SB_BASE_INFRA image transfer failed'; exit 0; }}",
            f"    [ -f {_q(meta)}.fetching ] || [ -e {f} ] || "
            f"{{ echo 'SB_BASE_INFRA image transfer stopped before the image arrived'; exit 0; }}",
            f"    [ $(( $(date +%s) - t0 )) -gt {int(wait_s)} ] && "
            f"{{ echo 'SB_BASE_INFRA image did not arrive in time'; exit 0; }}",
            "    sleep 2",
            "  done",
            '  echo "SB_IMAGE_WAIT_S $(( $(date +%s) - t0 ))"; t1=$(date +%s)',
            f"  docker load -q -i {f} > /tmp/lcsb_load.log 2>&1 || "
            '{ echo "SB_BASE_FAILED docker load: $(tail -c 300 /tmp/lcsb_load.log)"; exit 0; }',
            '  echo "SB_IMAGE_LOAD_S $(( $(date +%s) - t1 ))"',
            "else",
        ]
        indent = "  "
    else:
        indent = ""
    if spec.pull:
        pull = _q(spec.pull)
        lines += [
            f"{indent}timeout 5400 docker pull -q {pull} > /tmp/lcsb_pull.log 2>&1 || "
            '{ echo "SB_BASE_INFRA docker pull: $(tail -c 300 /tmp/lcsb_pull.log)"; exit 0; }',
            f"{indent}docker tag {pull} {ref}",
        ]
    else:
        lines.append(f"{indent}echo 'SB_BASE_INFRA no mirror of the image and no pull reference'; exit 0")
    if indent:
        lines.append("fi")
    lines.append("fi")
    lines += [
        f"docker image inspect {ref} >/dev/null 2>&1 || "
        f"{{ echo 'SB_BASE_FAILED the image does not carry {spec.ref}'; exit 0; }}",
        f"docker tag {ref} {BASE_TAG}",
        f"echo \"SB_BASE_OK image $(docker image inspect -f '{{{{.Size}}}}' {BASE_TAG})\"",
    ]
    return "\n".join(lines) + "\n"


def setup_start_script(plan: SandboxPlan) -> str:
    """Start the miner's `setup.sh` in a detached setup container (root inside, network on, GPUs, the
    workspace and asset directories). At its end the container makes the files it created outside the
    workspace readable and hands /root to the serve uid. Only entries that lack the permission are touched:
    changing the metadata of a file copies it into the container layer (a blanket chmod over /usr/local
    copied all of the node's torch, 7.6 GB, into the committed image)."""
    r = plan.remote
    fix = (
        # a passwd/group entry for the serve uid: torch, triton and getpass look the user up (getpwuid)
        f"getent group {SANDBOX_GID} >/dev/null || echo 'miner:x:{SANDBOX_GID}:' >> /etc/group; "
        f"getent passwd {SANDBOX_UID} >/dev/null || "
        f"echo 'miner:x:{SANDBOX_UID}:{SANDBOX_GID}:sandboxed miner:/root:/bin/bash' >> /etc/passwd; "
        # the mount points' parents must be traversable for uid 10001 (the node's /var/lib/docker is 0710)
        "chmod 755 /root /var/lib/docker 2>/dev/null; "
        "find /root /opt /usr/local /home /workspace -xdev "
        "\\( -type d ! -perm -o=rx -o -type f ! -perm -o=r \\) -exec chmod a+rX {} + 2>/dev/null; "
        f"find /root -xdev ! -user {SANDBOX_UID} -exec chown -h {SANDBOX_UID}:{SANDBOX_GID} {{}} + 2>/dev/null; "
        # what setup.sh created or changed outside the workspace (e.g. a data dir in /opt) stays writable for the
        # model, as it was for root; only those entries (already in the container layer) are touched
        # any top-level directory that is not the system's, e.g. /models or a data root under /var/lib/docker
        "own=/usr/local; for d in /* /var/lib/docker/lcdata; do case $d in /bin*|/boot|/dev|/etc|/lib|/lib[36x]*|"
        "/proc|/root|/run|/sbin*|/sys|/tmp|/usr|/var) ;; *) [ -d $d ] && [ ! -L $d ] && own=\"$own $d\" ;; esac; done; "
        "find $own -xdev -newer /.lcsb-setup-start "
        f"! -user {SANDBOX_UID} -exec chown -h {SANDBOX_UID}:{SANDBOX_GID} {{}} + 2>/dev/null; true"
    )
    inner = (
        "mkdir -p /root /tmp && chmod 1777 /tmp && touch /.lcsb-setup-start; "
        # the log also goes to the workspace: it survives a container that vanishes (disk full, daemon restart)
        f"printf %s {_q(TRACE_SH)} > {TRACE_FILE}; "
        f"mkdir -p {r}/out; set -o pipefail; cd {r}/model && BASH_ENV={TRACE_FILE} bash setup.sh 2>&1 | tee {r}/out/setup_model.log; "
        f"rc=$?; {fix}; exit $rc"
    )
    argv = [
        "docker", "run", "-d", "--name", SETUP_NAME, "--hostname", "localhost",
        "--gpus", plan.gpus,
        "--security-opt", "no-new-privileges:true",
        "--ipc", "private", "--shm-size", f"{plan.shm}g",
        "--pids-limit", str(plan.pids),
        *_mounts(plan, serve=False), *_env(plan),
        "-e", "DEBIAN_FRONTEND=noninteractive",
        "-w", f"{r}/model",
        "--entrypoint", "bash",  # a miner image's own ENTRYPOINT must not wrap our command
        BASE_TAG, "-c", inner,
    ]  # fmt: skip
    cmd = " ".join(_q(a) for a in argv)
    return f"""{stop_containers_script([SETUP_NAME]).strip()}
{cmd} > /tmp/lcsb_setup_cid 2>&1 || {{ echo "SB_SETUP_START_FAILED $(tail -c 300 /tmp/lcsb_setup_cid)"; exit 0; }}
echo SB_SETUP_STARTED
"""


def setup_state_script(remote: str) -> str:
    """One poll of the setup container: SB_SETUP_RUNNING, SB_SETUP_EXIT=<rc> (log copied to out/), or
    SB_SETUP_EXIT=gone only when Docker answers and the container is not there (a slow `docker inspect` on a busy
    node is another poll, not a lost container). A lost container leaves the disk and daemon state in the log."""
    log = f"{remote}/out/setup_model.log"
    ws_log = f"{SB_WS}/out/setup_model.log"
    return f"""s=$(timeout 30 docker inspect -f '{{{{.State.Status}}}} {{{{.State.ExitCode}}}}' {SETUP_NAME} 2>/dev/null); rc=$?
case "$s" in
  running*|created*|restarting*) echo SB_SETUP_RUNNING ;;
  exited*|dead*) timeout 60 docker logs {SETUP_NAME} > {log} 2>&1; echo "SB_SETUP_EXIT=${{s#* }}" ;;
  *)
    if [ "$rc" = 124 ] || ! timeout 30 docker ps -a -q >/dev/null 2>&1; then echo SB_SETUP_RUNNING; exit 0; fi
    {{ [ -f {ws_log} ] && [ ! -L {ws_log} ] && tail -c 100000 {ws_log}
      echo "--- the setup container is gone; node state:"; df -h / /var/lib/docker {SB_WS}/ 2>&1 | tail -3
      timeout 20 docker info --format 'docker {{{{.ServerVersion}}}} containers={{{{.Containers}}}}' 2>&1
      dmesg 2>/dev/null | grep -i -E 'oom|killed process' | tail -3; }} > {log} 2>&1
    echo "SB_SETUP_EXIT=gone" ;;
esac
"""


def weights_inventory_script(plan: SandboxPlan, *, min_mb: int = 64, timeout_s: int = 600) -> str:
    """`SB_WEIGHTS` + one line per large file setup.sh left in the workspace and the asset directories: sha256,
    path; installed libraries are left out. Runs on the node between setup and serve (no miner process is
    alive). The hashes tell whether an artifact still runs the weights it was first measured with, and whether
    two miners run the same ones."""
    dirs = " ".join(_q(d + "/") for d in (SB_WS, *plan.asset_dests))  # trailing /: through the link
    return f"""echo SB_WEIGHTS
timeout {timeout_s} bash -c 'find "$@" -xdev -type f -size +{min_mb}M -not -path "*/site-packages/*" \\
  -not -path "*/hvenv/*" -not -name "*.so*" -not -name "*.whl" -print0 2>/dev/null \\
  | xargs -0 -r -n 1 -P 8 sha256sum' _ {dirs} 2>/dev/null | head -n 2000
echo "SB_WEIGHTS_RC ${{PIPESTATUS[0]}}"
"""


def parse_weights_inventory(out: str) -> list[tuple[str, str]] | None:
    """[(sha256, path)] sorted by path, or None when the inventory did not finish."""
    if "SB_WEIGHTS_RC 0" not in out:
        return None
    rows = re.findall(r"^\\?([0-9a-f]{64}) [ *](.+)$", out, flags=re.MULTILINE)
    return sorted(((h, p) for h, p in rows), key=lambda r: r[1])


def setup_commit_script(plan: SandboxPlan) -> str:
    """Commit the finished setup container as the model image and hand the workspace (and the adapter's
    asset directories) to the serve uid."""
    owned = " ".join(_q(d + "/") for d in (SB_WS, *plan.asset_dests))  # trailing /: through the link
    return f"""set -e
t0=$(date +%s)
docker commit {SETUP_NAME} {MODEL_TAG} >/dev/null
docker rm {SETUP_NAME} >/dev/null
chown -R {SANDBOX_UID}:{SANDBOX_GID} {owned}
echo "SB_COMMITTED $(( $(date +%s) - t0 )) $(docker image inspect -f '{{{{.Size}}}}' {MODEL_TAG})"
"""


def serve_start_script(plan: SandboxPlan) -> str:
    """(Re)start the model: the hardened serve container + the host-side memory watchdog + a log follower."""
    r = plan.remote
    env = _env(plan) + [
        "-e", f"LIVECAM_SOCKET_PATH={CONTAINER_SOCKET_DIR}/model.sock",
        "-e", f"LIVECAM_SHM_DIR={CONTAINER_RING_DIR}",
        "-e", "HF_HUB_OFFLINE=1",
        "-e", "TRANSFORMERS_OFFLINE=1",
    ]  # fmt: skip
    argv = [
        # hostname localhost: resolvable without DNS (torch c10d / torchrun look the hostname up; no network)
        "docker", "run", "-d", "--name", SERVE_NAME, "--hostname", "localhost",
        "--user", f"{SANDBOX_UID}:{SANDBOX_GID}",
        "--network", "none",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges:true",
        "--pids-limit", str(plan.pids),
        "--memory", "${MEM}", "--memory-swap", "${MEM}",
        "--ipc", "private", "--shm-size", f"{plan.shm}g",
        "--tmpfs", f"/tmp:rw,exec,nosuid,nodev,size={plan.tmp_gb}g,mode=1777",
        "--gpus", plan.gpus,
        *_mounts(plan, serve=True), *env,
        "-w", f"{r}/model",
        "--entrypoint", "bash",
        MODEL_TAG, "-c", f"BASH_ENV={TRACE_FILE} exec bash serve.sh",
    ]  # fmt: skip
    cmd = " ".join(a if a == "${MEM}" else _q(a) for a in argv)
    frac = f"{plan.memory_fraction:.3f}"
    return f"""{stop_containers_script([SERVE_NAME]).strip()}
pkill -f 'livecam[.]harness[.]sandbox watchdog' 2>/dev/null || true
rm -rf {SB_SOCK_DIR} {SB_RING_DIR}
mkdir -p {SB_SOCK_DIR} {SB_RING_DIR} {r}/out
rm -f {r}/out/watchdog.json
chown {SANDBOX_UID}:{SANDBOX_GID} {SB_SOCK_DIR}; chmod 750 {SB_SOCK_DIR}; chmod 711 {SB_RING_DIR}
{RAM_LIMIT_SH}
MEM=$(awk -v r="$RAM" 'BEGIN {{printf "%d", r * {frac}}}')
{cmd} > /tmp/lcsb_serve_cid 2>&1 || {{ echo "SB_SERVE_START_FAILED $(tail -c 300 /tmp/lcsb_serve_cid)"; exit 0; }}
timeout 10 docker inspect -f '{{{{.State.Pid}}}}' {SERVE_NAME} > {SB_SERVE_PID} 2>/dev/null || true
setsid -f {r}/hvenv/bin/python -m livecam.harness.sandbox watchdog --container {SERVE_NAME} \\
  --budget-bytes "$MEM" --out {r}/out/watchdog.json > {r}/out/watchdog.log 2>&1 < /dev/null
setsid -f bash -c 'timeout 86400 docker logs -f {SERVE_NAME} > {r}/out/serve.log 2>&1' < /dev/null > /dev/null 2>&1
echo "SB_SERVE_STARTED mem_limit=$MEM pid=$(cat {SB_SERVE_PID} 2>/dev/null)"
"""


def serve_state_script() -> str:
    """One poll of the serve container: SOCK_UP once the model bound its socket, SERVE_DEAD if it exited."""
    return f"""test -S {SB_SOCKET} && echo SOCK_UP
p=$(cat {SB_SERVE_PID} 2>/dev/null)
if [ -z "$p" ] || [ "$p" = 0 ] || ! kill -0 "$p" 2>/dev/null; then
  echo "SERVE_DEAD $(timeout 10 docker inspect -f '{{{{.State.ExitCode}}}} {{{{.State.OOMKilled}}}}' {SERVE_NAME} 2>/dev/null)"
fi
true
"""


def replay_socket_args() -> str:
    """node_replay arguments for a sandboxed model: the host socket path and the ring directory + owner."""
    return f"--socket {SB_SOCKET} --shm-dir {SB_RING_DIR} --ring-uid {SANDBOX_UID} --ring-gid {SANDBOX_GID}"


def parse_marker(out: str, marker: str) -> str | None:
    """The rest of the last line starting with `marker` (None if absent)."""
    for line in reversed(out.splitlines()):
        if line.startswith(marker):
            return line[len(marker) :].strip()
    return None


class SandboxRecord(BaseModel):
    """What the sandbox did on a node (recorded with the run)."""

    model_config = ConfigDict(extra="forbid")

    base: str = ""  # pod | image
    base_bytes: int | None = None
    base_import_s: float | None = None
    image_wait_s: float | None = None
    image_load_s: float | None = None
    setup_s: float | None = None
    commit_s: float | None = None
    model_image_bytes: int | None = None
    serve_starts: int = 0
    notes: list[str] = Field(default_factory=list)


SANDBOX_ASSET_ROOTS = ("/var/lib/docker/lcdata",)  # where a sandboxed adapter's mirrored assets may land


def sandbox_dest_allowed(dest: str) -> bool:
    """A sandboxed adapter's asset directory is bind-mounted into its containers, so it must stay inside the
    data root: never the Docker volume itself, its storage, or the validator's sandbox directories."""
    d = dest.rstrip("/")
    if not d.startswith("/") or "//" in d or any(p in ("..", ".") for p in d.split("/")[1:]):
        return False
    return any(d == r or d.startswith(r + "/") for r in SANDBOX_ASSET_ROOTS)


def miner_logs_script(remote: str) -> str:
    """Bounded tails of the miner's own logs (regular files in its workspace `out/`; symlinks are not
    followed) plus the serve container's final state, into the validator's `out/miner_out` for the operator."""
    dst = f"{remote}/out/miner_out"
    return f"""mkdir -p {dst}
find {SB_WS}/out -maxdepth 2 -type f \\( -name '*.log' -o -name '*.txt' -o -name '*.json' \\) 2>/dev/null | head -60 |
while IFS= read -r f; do rel=${{f#{SB_WS}/out/}}; tail -c 200000 "$f" > "{dst}/$(printf %s "$rel" | tr / _)" 2>/dev/null; done
timeout 10 docker inspect -f '{{{{.State.Status}}}} exit={{{{.State.ExitCode}}}} oom={{{{.State.OOMKilled}}}}' {SERVE_NAME} > {dst}/serve_state.txt 2>&1
cat {remote}/out/watchdog.json >> {dst}/serve_state.txt 2>/dev/null
true
"""
