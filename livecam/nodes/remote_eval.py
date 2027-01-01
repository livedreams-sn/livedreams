"""`LiumRemoteEvaluator`: evaluate a miner on its declared Lium setup (port of sim/run_model.py, sim/r2io.py).

Per candidate (all window tapes in one rental, so setup cost is paid once):
  1. reserve the budget in the spend ledger (BudgetExceeded → no capacity, never a miner failure);
  2. rent the declared setup (`rent_by_spec`: GPU type/count, price cap, `country` pin, `min_disk_gb`,
     `termination_hours` from the expected run time = server-side kill switch), pod name `livecam-eval-…`;
  3. verify the GPUs with nvidia-smi against the declared setup (a provider lying about hardware = infra),
     then qualify the node's performance with `livecam.nodes.probe` before any miner code touches it (GEMM,
     copies, NCCL all-reduce vs a per-GPU-model reference; download MB/s from the private R2 bucket and from
     Hugging Face, data-disk write MB/s vs absolute floors): a node below the reference or a floor is
     `InfraFault`, the executor is excluded and the next quote is tried; after `node_probe.max_failed_nodes`
     (6) such nodes → `NoCapacity`;
  4. push the slim node bundle (livecam + miner_kit + pyproject, no .env, no keys) and the miner adapter;
  5. the node pulls tapes and persona portraits through presigned R2 GET URLs (never sees credentials);
  6. harness venv (ours: failure = infra), then the adapter's `setup.sh` / `serve.sh` (theirs: miner);
  7. `python -m livecam.nodes.node_replay` plays every tape in real time; with n_streams > 1 also N concurrent
     streams (`run_multistream_replay`) for the cost credit;
  8. the node uploads results through presigned R2 PUT URLs; the validator pulls them from R2;
  9. always terminate the pod in `finally`, read `spend_to_date`, settle the ledger.

Adapter failures on a node (`setup.sh` or the serve start) are first blamed on the node, not the miner
(the same CUDA extension built on a 615 driver and failed on 595): such a failure is `InfraFault` and the next
attempt rents a different host, preferably with another driver version. It becomes a `MinerFault` only after
the same failure (stage + normalised error, `failure_signature`) repeated on
`ADAPTER_FAULT_DISTINCT_NODES` (2) distinct nodes (`classify_adapter_failures`): a download timeout on one
node and a truncated file on another (w9401, Realita on two slow 8x nodes) are two node problems, not one
miner bug.
The node's driver version and its probe summary (`node_probe*`) are recorded in every session's `node_info`.

Results land in `<run_root>/<hotkey>/pod_out/replay/<tape>/…` — the same layout `CachedRunEvaluator` reads, so
measurement after the pod is identical to the cached path (plus the recording analysis on the validator).

Adapter contract (sim/models/<name>/): `model.json` (gpu_count, max_price_per_gpu_hour, socket, warmup /
replay / setup timeouts, optional gpu_type, min_vram_gb, min_disk_gb), `setup.sh` (deps + weights, runs in
`$SIM/model` with `$SIM` = remote root), `serve.sh` (binds `$LIVECAM_SOCKET_PATH` after warm-up).
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import shlex
import subprocess
import tarfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol

import httpx
from pydantic import BaseModel, ConfigDict, Field, field_validator

from livecam.common.schemas import GpuSetup
from livecam.nodes.asset_mirror import (
    AssetSpec,
    fetch_spec,
    load_manifest,
    node_fetch_command,
    parse_assets,
    parse_done,
)
from livecam.nodes.ledger import BudgetExceeded, Reservation, SpendLedger
from livecam.nodes.lium import LiumApiError, LiumClient, LiumPod, RentSpec, SshTarget
from livecam.nodes.probe import (
    CPU_FLOOR_METRICS,
    DEFAULT_CPU_FLOORS,
    DEFAULT_MIN_RATIO,
    DEFAULT_NET_FLOORS,
    DEFAULT_NET_PROBE,
    DEFAULT_REFERENCE,
    DEFAULT_TORCH_INDEX,
    DEFAULT_TORCH_SPEC,
    NET_FLOOR_SOURCES,
    PROBE_VERSION,
    ensure_net_test_object,
    gpu_health_script,
    net_floors_for,
    net_probe_args,
    node_info_fields,
    parse_gpu_health,
    parse_probe_output,
    probe_shell_script,
    qualify_node,
    source_unavailable,
)
from livecam.nodes.reaper import latch_blocks_start, termination_hours_for, touch_heartbeat
from livecam.nodes.reference_check import reference_replay
from livecam.nodes.sandbox_node import (
    BASE_APT_PACKAGES,
    RAM_LIMIT_SH,
    SANDBOX_ASSET_ROOTS,
    SB_ADAPTER,
    SB_PY,
    SETUP_NAME,
    ImageSpec,
    SandboxPlan,
    image_base_script,
    miner_logs_script,
    parse_marker,
    parse_weights_inventory,
    pod_base_script,
    prepare_script,
    replay_socket_args,
    sandbox_dest_allowed,
    serve_start_script,
    serve_state_script,
    setup_commit_script,
    setup_start_script,
    setup_state_script,
    stop_containers_script,
    weights_inventory_script,
)
from livecam.nodes.verify_gpu import GpuInventory, parse_nvidia_smi_csv, verify_gpu_against_setup
from livecam.obs.logger import ObsLogger
from livecam.scheduler.cached_eval import CachedRun, CachedRunEvaluator, recording_analyzer
from livecam.scheduler.evaluation import EvalPhase, SessionMeasurement
from livecam.scheduler.faults import InfraFault, MinerFault, NoCapacity
from livecam.scoring.inputs import RecordingAnalysisLike
from livecam.scoring.launch import StreamCheck
from livecam.storage.store import ObjectStore
from livecam.tapes.demo_builder import LoadedTape

if TYPE_CHECKING:
    from livecam.scheduler.orchestrator import CandidateSubmission

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULT_FILES = ("recording.mp4", "session_result.json", "error.txt")
_SAFE_NAME = re.compile(r"[^a-zA-Z0-9-]+")
ADAPTER_FAULT_DISTINCT_NODES = 2
PROBE_STAGE = "probe"  # node below the performance reference: never counts toward a miner fault
HARNESS_SETUP_TIMEOUT_S = 600  # normally 1-2 min; 2026-12-31: a node hung on PyPI until the old limit, 30 min
RAM_GB_PER_GPU = 48  # RAM per GPU a miner may count on without `min_ram_gb` (most 1x nodes give 50-60 GB)
GPU_BUSY_MIB = 1024.0  # GPU memory in use before the miner's code (MiB, or 3 % of the card): another process


# ---------------------------------------------------------------------------
# Adapter failures on a node: node or miner?
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NodeAttempt:
    """One failed start of the miner's adapter on a rented node."""

    host: str  # Lium executor id (pod id when the quote does not name the executor)
    driver: str  # NVIDIA driver version reported by nvidia-smi ("" if unknown)
    stage: str  # "setup" | "serve" (no socket) | "replay" | "probe" (slow node)
    error: str = ""
    # The node passed every validator check a timeout or an out-of-memory error depends on (performance probe
    # incl. network and disk, a CPU that is not an outlier, GPU memory free before the miner's code ran). Only
    # then can a timeout or OOM there count against the miner (A2).
    qualified: bool = True
    # The node gave at least the RAM the adapter declares (`min_ram_gb`) or, without it, `RAM_GB_PER_GPU`.
    ram_ok: bool = True


class AdapterNodeFailure(Exception):
    """The adapter failed on this node; whether that is the node's or the miner's fault is decided by
    `classify_adapter_failures` over all attempts."""

    def __init__(self, stage: str, detail: str) -> None:
        super().__init__(f"adapter {stage} failed: {detail}")
        self.stage = stage
        self.detail = detail


TIMEOUT_MARK = "did not finish within its"
SETUP_TIMEOUT_MARK = f"{TIMEOUT_MARK} setup timeout"
WARMUP_TIMEOUT_MARK = f"{TIMEOUT_MARK} warmup timeout"
REPLAY_TIMEOUT_MARK = f"{TIMEOUT_MARK} replay timeout"
# Out of GPU memory on a validator-checked node: the model does not fit the declared setup (too few GPUs).
_OOM = re.compile(
    r"(out of memory|outofmemoryerror|cuda_error_out_of_memory|cudaerrormemoryallocation|"
    r"cublas_status_alloc_failed|failed to allocate .{0,40}(gpu|cuda|device) memory)",
    re.IGNORECASE,
)
# Killed for using more RAM than the node gives (SIGKILL of the setup or serve container).
_RAM_OOM = re.compile(r"(exit code, OOM: 137\b|exit code 137\b|exit 137:)")
# A failure line that says a network, a registry or a third-party service failed (HF/PyPI/Docker Hub outages,
# rate limits, DNS, TLS, truncated HTTP transfers): never the miner's, however often it repeats (A2). Resets,
# refusals and timeouts count as network failures only when the line names a remote (URL, host, registry):
# "connection refused" between the miner's own processes is the miner's.
_TRANSIENT = re.compile(
    r"(\b429\b|too many requests|toomanyrequests|rate.?limit|service unavailable|bad gateway|"
    r"gateway time-?out|temporary failure in name resolution|could not resolve|name or service not known|"
    r"network is unreachable|no route to host|certificate verify failed|sslerror|incomplete ?read|"
    r"chunkedencodingerror|error pulling image|hash sum mismatch)",
    re.IGNORECASE,
)
_TRANSIENT_NET = re.compile(
    r"(\b(500|502|503|504|520|521|522|523|524)\b|timed? ?out\b|connection (reset|refused|aborted|closed)|"
    r"broken pipe|remote end closed|eof occurred|unexpected eof|protocolerror|i/o timeout|request canceled)",
    re.IGNORECASE,
)
_NET_CONTEXT = re.compile(
    r"(https?://|\burl\b|\bhost\b|huggingface|\bhf\.co|hf_hub|pypi|\bpip\b|docker|registry|github|"
    r"\bcdn\b|download|fetch|\bpull|proxy|r2\.cloudflarestorage|\bs3\b)",
    re.IGNORECASE,
)


_SIG_NOISE_LINE = re.compile(r"^(\[stderr\]|warning: permanently added|rc=\d+$)", re.IGNORECASE)
_TRACE_LINE = re.compile(r"^\[livecam\] ")  # printed by the ERR trap of livecam.nodes.sandbox_node
# `curl -s` / `wget -q` say nothing: these exit codes are DNS, connect, timeout, TLS or a broken transfer
_TRACE_NET = re.compile(r"^\[livecam\] .*: exit (((5|6|7|18|28|35|52|55|56|92): .*\bcurl\b)|(4: .*\bwget\b))")
FAILURE_HEADERS = ("miner setup.sh failed: ", "model socket never appeared: ")  # our own first line
_SIG_ERROR_LINE = re.compile(
    r"(error|exception|failed|fatal|traceback|killed|denied|not found|no such)", re.IGNORECASE
)
_SIG_SUBS = (
    (re.compile(r"\[[^\]]*\]"), ""),  # progress bars, [elapsed<eta], [host]:port
    (re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b"), "<ip>"),
    (re.compile(r"\b(?:0x)?[0-9a-f]{8,}\b", re.I), "<hex>"),
    (re.compile(r"\b\d+(?:\.\d+)?\s*(?:s|ms|sec|seconds|%|mb/s|gb|mb|it/s)\b", re.I), "<n>"),
    (re.compile(r"\s+"), " "),
)


def failure_line(error: str) -> str:
    """The line that names the failure: the last error-looking line of the log tail, else the script line our
    trap reported (a command that failed silently), else the last line of the log, else our own header."""
    lines = [ln.strip() for ln in error.splitlines() if ln.strip() and not _SIG_NOISE_LINE.match(ln.strip())]
    trace = [ln for ln in lines if _TRACE_LINE.match(ln)]
    header = [ln for ln in lines if ln.startswith(FAILURE_HEADERS)]
    lines = [ln for ln in lines if not _TRACE_LINE.match(ln) and not ln.startswith(FAILURE_HEADERS)]
    errs = [ln for ln in lines if _SIG_ERROR_LINE.search(ln)]
    return (errs or trace or lines or header or [""])[-1]


ERROR_TAIL = 700  # characters of a failure kept for the classification and the report
EXIT_HINTS = {
    126: "a file is not executable",
    127: "a command does not exist in the image",
    137: "killed, most likely out of RAM: use less, or declare min_ram_gb in model.json",
    141: "a pipe was cut off: with `set -o pipefail`, `cmd | head -1` or `cmd | grep -q` fails at random; "
    "use `sed -n 1p`, or `grep` with its output sent to /dev/null",
}


def log_tail(text: str, limit: int = 400) -> str:
    """The end of a log without ssh noise."""
    keep = [ln for ln in text.splitlines() if ln.strip() and not _SIG_NOISE_LINE.match(ln.strip())]
    return "\n".join(keep)[-limit:]


def exit_note(code: str) -> str:
    """`exit code N` and, for the codes that say nothing by themselves, what they usually mean."""
    hint = EXIT_HINTS.get(int(code)) if code.isdigit() else None
    return f"exit code {code}" + (f" ({hint})" if hint else "")


def serve_exit_hint(state: str) -> str:
    """What the exit code in docker's `<exit code> <OOMKilled>` usually means ("" if it speaks for itself)."""
    code = state.split()[0] if state.split() else ""
    hint = EXIT_HINTS.get(int(code)) if code.isdigit() else None
    return f": {hint}" if hint else ""


FailureClass = Literal["timeout", "oom", "ram", "transient", "error"]


def failure_class(error: str) -> FailureClass:
    """timeout (our deadline hit), oom (out of GPU memory), ram (killed for using too much RAM), transient
    (network / third-party service, judged on the failure line) or error."""
    if TIMEOUT_MARK in error:
        return "timeout"
    if _OOM.search(error):
        return "oom"
    if _RAM_OOM.search(error):
        return "ram"
    line = failure_line(error)
    if _TRACE_NET.search(line) or _TRANSIENT.search(line):
        return "transient"
    if _TRANSIENT_NET.search(line) and _NET_CONTEXT.search(line):
        return "transient"
    return "error"


def failure_signature(stage: str, error: str) -> str:
    """What identifies a failure across nodes: the stage plus the last error line of its log, with node noise
    (ssh banners, progress bars, IPs, hex ids, durations, sizes) removed. A timeout (setup, warmup or replay)
    is one signature per stage, and so is running out of GPU memory."""
    cls = failure_class(error)
    if cls == "timeout":
        return f"{stage}:timeout"
    if cls == "oom":
        return f"{stage}:out_of_gpu_memory"
    if cls == "ram":
        return f"{stage}:out_of_ram"
    line = failure_line(error)
    for rx, rep in _SIG_SUBS:
        line = rx.sub(rep, line)
    return f"{stage}:{line.strip().lower()[:200]}"


def attempt_counts(a: NodeAttempt) -> bool:
    """Can this failed attempt count toward a miner fault? Never for a probe failure (the node was below the
    reference) or a transient network / third-party failure; a timeout or OOM only on a qualified node, and
    running out of RAM only on a node that gave the RAM the miner was promised."""
    if a.stage == PROBE_STAGE:
        return False
    cls = failure_class(a.error)
    if cls == "transient":
        return False
    if cls == "ram":
        return a.qualified and a.ram_ok
    if cls in ("timeout", "oom"):
        return a.qualified
    return True


# Session faults that look like the model process (or its GPU) died or hung, not like a protocol violation:
# the session is replayed once after a restart before it counts against the miner (`crash_replays`, C1).
CRASH_CODES = frozenset(
    {
        "model_error", "connection_closed", "connect_timeout", "ready_timeout", "session_deadline",
        "TimeoutError",
    }
)  # fmt: skip
_CRASH_LINE = re.compile(r"^CRASHED (\S+) fault=(\S+) code=(\S+)", re.MULTILINE)


# Harness gates a protocol-correct reference artifact (miner_kit.dummy_artifact, 26 fps) must pass on a
# node that can record a live session (A4).
REFERENCE_HARNESS_GATES = ("fps_min_24", "max_gap_ms_300", "no_black_frames", "first_frame_ms_250")
_REF_LINE = re.compile(r"^REF (\S+) (fault|gates|missing)\b ?(.*)$", re.MULTILINE)
_REF_GATES_PY = (
    "import json,sys; d=json.load(open(sys.argv[1])); w=set(sys.argv[2].split(',')); "
    "print(','.join(g['name'] for g in d.get('gates',[]) if not g.get('passed') and g['name'] in w) or 'ok')"
)


def reference_check_script(
    remote: str, tapes: Sequence[str], window_id: int, *, shm_dir: str = "/dev/shm/lcref"
) -> str:
    """Bash for `NodeShell.run`: start the validator's reference artifact (`miner_kit.dummy_artifact`,
    validator code from the pushed bundle, CPU only) on its own socket and frame-ring dir, replay `tapes`
    against it with the same harness, stop it (by its pid), and print one line per tape:
    `REF <tape> fault <error header>`, `REF <tape> gates <failed harness gates | ok>` or `REF <tape> missing`;
    `REF_NO_SOCKET` if it never bound."""
    q = shlex.quote
    names = " ".join(q(t) for t in tapes)
    gates = ",".join(REFERENCE_HARNESS_GATES)
    return f"""set -u
R={q(remote)}; S="$R/ref.sock"; H={q(shm_dir)}
rm -rf "$R/out/ref_check" "$S"; mkdir -p "$H" "$R/out"
cd "$R/code" && LIVECAM_SOCKET_PATH="$S" LIVECAM_SHM_DIR="$H" setsid -f bash -c \
  'echo $$ > "$0/ref.pid"; exec "$0/hvenv/bin/python" -m miner_kit.dummy_artifact.server' "$R" \
  > "$R/out/ref_server.log" 2>&1 < /dev/null
for i in $(seq 90); do [ -S "$S" ] && break; sleep 1; done
if [ ! -S "$S" ]; then echo REF_NO_SOCKET; tail -5 "$R/out/ref_server.log"; exit 0; fi
"$R/hvenv/bin/python" -m livecam.nodes.node_replay --socket "$S" --shm-dir "$H" --tapes "$R/tapes" \
  --out "$R/out/ref_check" --window-id {int(window_id)} --connect-timeout 60 --only {names} \
  > "$R/out/ref_check.log" 2>&1
kill "$(cat "$R/ref.pid" 2>/dev/null)" 2>/dev/null; rm -f "$S"
for t in {names}; do
  d="$R/out/ref_check/$t"
  if [ -f "$d/error.txt" ]; then echo "REF $t fault $(head -1 "$d/error.txt")"
  elif [ -f "$d/session_result.json" ]; then
    echo "REF $t gates $("$R/hvenv/bin/python" -c {q(_REF_GATES_PY)} "$d/session_result.json" {gates})"
  else echo "REF $t missing"; fi
done
"""


def parse_reference_check(out: str) -> dict[str, tuple[str, str]]:
    """tape → (kind, detail) for every `REF` line; kind fault | gates | missing (detail "ok" = passed)."""
    return {t: (kind, rest.strip()) for t, kind, rest in _REF_LINE.findall(out)}


def harness_failed_sessions(listing: str) -> list[tuple[str, str]]:
    """`(tape, code)` of every listed session our harness failed (`fault=infra`): replayed once."""
    return [(t, c) for t, f, c in _CRASH_LINE.findall(listing) if f == "infra"]


def crashed_sessions(listing: str) -> list[tuple[str, str]]:
    """`(tape, code)` of every session in a `CRASHED <tape> <error.txt header>` listing whose model crashed or
    hung (`fault=miner` with a `CRASH_CODES` code). Protocol violations and infra faults are not crashes."""
    return [(t, c) for t, f, c in _CRASH_LINE.findall(listing) if f == "miner" and c in CRASH_CODES]


def classify_adapter_failures(
    attempts: Sequence[NodeAttempt], *, distinct_nodes: int = ADAPTER_FAULT_DISTINCT_NODES
) -> Literal["miner", "infra"]:
    """`miner` once the same failure (`failure_signature`) happened on `distinct_nodes` different hosts (a
    failure that follows the artifact, not the node); `infra` before that (retry on another node). Repeated
    failures on one host count once; attempts that cannot count (`attempt_counts`: probe failures, network /
    third-party failures, timeouts or OOM on a node that was not fully checked) are ignored."""
    hosts_by_sig: dict[str, set[str]] = {}
    for a in attempts:
        if not attempt_counts(a):
            continue
        hosts_by_sig.setdefault(failure_signature(a.stage, a.error), set()).add(a.host)
    return "miner" if any(len(h) >= distinct_nodes for h in hosts_by_sig.values()) else "infra"


def retry_node_preferences(attempts: Sequence[NodeAttempt]) -> tuple[frozenset[str], frozenset[str]]:
    """(hosts to exclude, driver versions to avoid if possible) for the next rental. A node that failed the
    performance probe is excluded, but its driver is not held against other nodes."""
    return (
        frozenset(a.host for a in attempts if a.host),
        frozenset(a.driver for a in attempts if a.driver and a.stage != PROBE_STAGE),
    )


def probe_failed_hosts(attempts: Sequence[NodeAttempt]) -> list[str]:
    """Distinct hosts that failed the performance probe, in order."""
    out: list[str] = []
    for a in attempts:
        if a.stage == PROBE_STAGE and a.host not in out:
            out.append(a.host)
    return out


class NodeBelowReference(Exception):
    """The rented node failed the performance probe (slow, broken or unprobeable): infra, retry elsewhere."""

    exclude_for_window = True  # skipped for this GPU count for the rest of the window
    remember = True  # and for `node_probe.remember_hours` in later windows

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class NodeGpuBusy(NodeBelowReference):
    """GPU memory was already in use before the miner's code ran (another process on the node): infra, another
    node this window; not remembered (it may be free next time)."""

    remember = False


class NodeGpuFault(NodeBelowReference):
    """A GPU of the node stopped working after the miner's code failed (validator-side check: nvidia-smi and a
    GEMM on every GPU). The node's fault: excluded for this window, the miner runs again elsewhere. Not
    remembered across windows and counted toward the artifact's unattributed failures: the check ran after
    the miner's code had the node, so a miner could fake it."""

    remember = False


class NodeHarnessFault(NodeBelowReference):
    """Our harness could not be installed on this node in time (e.g. a stalled connection to PyPI), or the
    validator's own reference artifact could not run a live session there (no socket, harness fault, or the
    recording missed the frame-rate / gap / black-frame / first-frame gates): the node cannot record a live
    call, so nothing measured on it counts. Infra; another node."""

    remember = False


class NodeSourceDown(NodeBelowReference):
    """The node is fine, but Hugging Face answered it with server errors, so the weights cannot be downloaded
    there now: infra, another node. Not held against the node."""

    exclude_for_window = False
    remember = False


class NodeTooSmall(NodeBelowReference):
    """The rented node lacks the disk (`min_disk_gb`), RAM (`min_ram_gb`) or CPU (`cpu_flags`) this adapter
    declares: infra, retry elsewhere. Unlike a slow node it is not excluded for the whole GPU class: a smaller
    model still fits."""

    exclude_for_window = False
    remember = False


def quote_alternatives(raw: Mapping[str, Any]) -> list[dict[str, Any]]:
    """`alternatives_considered` of a rent-by-spec quote (other nodes that match the same spec)."""
    alts = raw.get("alternatives_considered")
    return [a for a in alts if isinstance(a, dict) and a.get("id")] if isinstance(alts, list) else []


def executor_id_of(raw: Mapping[str, Any]) -> str:
    """Executor (host) id of a rent-by-spec quote / pod payload, "" if it is not named."""
    ex = raw.get("selected_executor") or raw.get("executor")
    if isinstance(ex, Mapping) and ex.get("id"):
        return str(ex["id"])
    return str(raw.get("executor_id") or "")


def _num(value: Any) -> float | None:
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None


def _gpu_name(name: str) -> str:
    return re.sub(r"\b(nvidia|geforce)\b", " ", name.lower()).replace(" ", "")


def listed_ram_gb(ex: Mapping[str, Any], gpu_count: int) -> float | None:
    """RAM (GB) a pod with `gpu_count` GPUs of this node will get, None if Lium does not say: the node's RAM
    without Lium's reserve, in proportion to the GPUs, in whole GiB (checked on two shared nodes 2026-12-31:
    cgroup limit 112 GiB for 2 of 4 GPUs of a 251 GiB node and for 2 of 2 of a 126 GiB one)."""
    specs = ex.get("specs")
    ram = specs.get("ram") if isinstance(specs, Mapping) else None
    if not isinstance(ram, Mapping):
        return None
    total, reserve = _num(ram.get("total")), _num(ram.get("pod_reserve")) or 0.0
    if total is None:
        return None
    gpus = max(_num(ex.get("gpu_count")) or gpu_count, gpu_count, 1)
    return (total - reserve) * gpu_count / gpus // 1048576 * 1073741824 / 1e9


_AVX512 = frozenset({"avx2", "avx512f", "avx512_vnni"})
_BF16 = _AVX512 | {"avx512_bf16"}
_CPU_FAMILIES: tuple[tuple[re.Pattern[str], frozenset[str]], ...] = tuple(
    (re.compile(p, re.IGNORECASE), flags)
    for p, flags in (
        (r"EPYC (9[0-9A-Z]{3}|8\d\d4|4\d\d[45])", _BF16),  # Zen 4 / Zen 5
        (r"Threadripper (PRO )?[79]\d{3}", _BF16),
        (r"Ryzen \d (PRO )?([789]\d{3})", _BF16),
        (r"(EPYC 7|Threadripper (PRO )?[1-5]\d{3}|Ryzen \d (PRO )?[1-5]\d{3})", frozenset({"avx2"})),
        (r"Xeon.* (Platinum|Gold|Silver|Bronze) \d[45]\d\d", _BF16 | {"amx_int8", "amx_bf16"}),  # 4th/5th gen
        (r"Xeon.* (Platinum|Gold|Silver) \d3\d\d", _AVX512),
        (r"Xeon.* E5-\d+ v[34]", frozenset({"avx2"})),
        (r"(i\d-1[234]\d{3}|Core.* Ultra)", frozenset({"avx2"})),
        (r"i\d-11\d{3}", _AVX512),
    )
)


def known_cpu_flags(model: str) -> frozenset[str] | None:
    """Instruction sets of a listed CPU by its name, None for a family we do not know. A hint for the choice
    of a node only: the rented node's own `/proc/cpuinfo` decides (`_check_room`)."""
    return next((flags for pat, flags in _CPU_FAMILIES if pat.search(model)), None)


def listed_misfits(
    ex: Mapping[str, Any],
    *,
    gpu_count: int,
    min_mbytes_s: float,
    min_vcpus: float,
    min_cuda: float | None,
    want_ram_gb: float = 0.0,
) -> list[str]:
    """Reasons to expect that a listed node fails our probe, from Lium's own figures. A figure that Lium does
    not report is no reason. Never a ban: such a node is only tried after the others (the figures can be
    wrong)."""
    raw_specs = ex.get("specs")
    specs: Mapping[str, Any] = raw_specs if isinstance(raw_specs, Mapping) else {}
    cpu, gpu = (v if isinstance(v, Mapping) else {} for v in (specs.get("cpu"), specs.get("gpu")))
    out = []
    down = _num(ex.get("effective_download_speed_mbps"))  # Mbit/s
    if down is not None and down < min_mbytes_s * 8:
        out.append(f"download {down:.0f} Mbit/s < {min_mbytes_s * 8:.0f}")
    if (_num(ex.get("gpu_count")) or gpu_count) > gpu_count:  # vCPUs and disk are split with other tenants
        out.append("shared machine")
    vcpus = _num(cpu.get("count"))
    if vcpus is not None and vcpus < min_vcpus:
        out.append(f"{vcpus:.0f} vCPUs < {min_vcpus:.0f}")
    cuda = _num(gpu.get("cuda_driver"))
    if min_cuda is not None and cuda is not None and cuda < min_cuda:  # the quoted template may need newer
        out.append(f"CUDA driver {cuda:.0f} < {min_cuda:.0f}")
    ram = listed_ram_gb(ex, gpu_count)
    if ram is not None and ram < want_ram_gb:
        out.append(f"RAM {ram:.0f} GB < {want_ram_gb:.0f}")
    return out


def rank_listed_nodes(
    executors: Sequence[Mapping[str, Any]],
    spec: RentSpec,
    *,
    exclude: frozenset[str],
    avoid_drivers: frozenset[str],
    min_mbytes_s: float,
    min_vcpus: float,
    min_cuda: float | None,
    want_ram_gb: float = 0.0,
    cpu_flags: Sequence[str] = (),
) -> list[tuple[Mapping[str, Any], list[str]]]:
    """Listed nodes that match `spec`, best first, with the reasons that put a node back: nodes that should
    pass our probe, then cheaper, then not spot (the provider can take those back), then faster. Lium's
    own pick is the cheapest node, and the cheapest 8x nodes are on a slow uplink (2026-12-28)."""
    rows = []
    for ex in executors:
        price = _num(ex.get("price_per_gpu"))
        raw_specs, raw_loc = ex.get("specs"), ex.get("location")
        specs: Mapping[str, Any] = raw_specs if isinstance(raw_specs, Mapping) else {}
        loc: Mapping[str, Any] = raw_loc if isinstance(raw_loc, Mapping) else {}
        disk = specs.get("hard_disk")
        free_kb = _num(disk.get("free")) if isinstance(disk, Mapping) else None
        ram_gb = listed_ram_gb(ex, spec.gpu_count)
        cpu = specs.get("cpu")
        cpu_has = known_cpu_flags(str(cpu.get("model") or "")) if isinstance(cpu, Mapping) else None
        if (
            not ex.get("id")
            or str(ex["id"]) in exclude
            or price is None
            or price > spec.max_price_per_gpu_hour
            or _gpu_name(str(ex.get("machine_name") or "")) != _gpu_name(spec.gpu_type)
            or (_num(ex.get("available_gpu_count")) or 0) < spec.gpu_count
            or specs.get("sysbox_runtime") is False  # no Docker inside the pod
            or (spec.country and str(loc.get("country_code") or "").upper() != spec.country.upper())
            or (spec.min_disk_gb and free_kb is not None and free_kb < spec.min_disk_gb * 1e6)
            or (spec.min_ram_gb and ram_gb is not None and ram_gb < spec.min_ram_gb)
            or (cpu_has is not None and not cpu_has.issuperset(cpu_flags))
        ):
            continue
        total, least = _num(ex.get("gpu_count")), _num(ex.get("min_gpu_count_for_rental"))
        if (
            "min_gpu_count_for_rental" in ex
            and (total or 0) > spec.gpu_count
            and (least is None or least > spec.gpu_count)
        ):
            continue  # rented out whole only, or in larger parts
        why = listed_misfits(
            ex,
            gpu_count=spec.gpu_count,
            min_mbytes_s=min_mbytes_s,
            min_vcpus=min_vcpus,
            min_cuda=min_cuda,
            want_ram_gb=want_ram_gb,
        )
        if cpu_flags and cpu_has is None:
            why.append(f"unknown processor, needs {' '.join(cpu_flags)}")
        if executor_driver_of({"executor": ex}) in avoid_drivers:
            why.append("driver of a failed node")
        down = _num(ex.get("effective_download_speed_mbps")) or 0.0
        rows.append(((len(why), price, str(ex.get("tier")) == "spot", -down, str(ex["id"])), ex, why))
    return [(ex, why) for _, ex, why in sorted(rows, key=lambda r: r[0])]


def executor_driver_of(raw: Mapping[str, Any]) -> str:
    """NVIDIA driver version advertised in a quote's executor specs (best effort, "" if absent)."""
    ex = raw.get("selected_executor") or raw.get("executor") or {}
    stack: list[tuple[Any, int]] = [(ex, 0)]
    while stack:
        obj, depth = stack.pop()
        if isinstance(obj, Mapping):
            for key in ("driver_version", "driver"):
                val = obj.get(key)
                if isinstance(val, str | int | float) and str(val).strip():
                    return str(val).strip()
            if depth < 4:
                stack.extend((v, depth + 1) for v in obj.values() if isinstance(v, Mapping | list))
        elif isinstance(obj, list) and depth < 4:
            stack.extend((v, depth + 1) for v in obj if isinstance(v, Mapping | list))
    return ""


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MinerAdapter:
    name: str
    adapter_dir: Path
    gpu_type: str = "RTX 5090"
    gpu_count: int = 1
    max_price_per_gpu_hour: float = 0.9
    socket: str = "/root/sim/model.sock"
    warmup_timeout_s: int = 1800
    replay_timeout_s: int = 1800
    setup_timeout_s: int = 3600
    min_vram_gb: int | None = None
    min_disk_gb: int | None = None
    min_ram_gb: int | None = None  # RAM the node must give this adapter (None: `RAM_GB_PER_GPU` is preferred)
    cpu_flags: tuple[str, ...] = ()  # instruction sets the model's CPU part cannot do without
    country: str | None = None
    # validator-mirrored artifact (livecam.nodes.asset_mirror): fetched before setup.sh when the bucket has it
    assets: tuple[AssetSpec, ...] = ()
    assets_timeout_s: int = 2400
    # sandbox base: the miner's own image (`model.json` `image`) instead of the node's root file system
    image: ImageSpec | None = None

    @classmethod
    def from_dir(cls, path: Path, *, country: str | None = None) -> MinerAdapter:
        cfg = json.loads((path / "model.json").read_text(encoding="utf-8"))
        return cls(
            name=str(cfg.get("name", path.name)),
            adapter_dir=path,
            gpu_type=str(cfg.get("gpu_type", "RTX 5090")),
            gpu_count=int(cfg.get("gpu_count", 1)),
            max_price_per_gpu_hour=float(cfg.get("max_price_per_gpu_hour", 0.9)),
            socket=str(cfg.get("socket", "/root/sim/model.sock")),
            warmup_timeout_s=int(cfg.get("warmup_timeout_s", 1800)),
            replay_timeout_s=int(cfg.get("replay_timeout_s", 1800)),
            setup_timeout_s=int(cfg.get("setup_timeout_s", 3600)),
            min_vram_gb=cfg.get("min_vram_gb"),
            min_disk_gb=cfg.get("min_disk_gb"),
            min_ram_gb=cfg.get("min_ram_gb"),
            cpu_flags=tuple(cfg.get("cpu_flags") or ()),
            country=country or cfg.get("country"),
            assets=parse_assets(cfg.get("assets")),
            assets_timeout_s=int(cfg.get("assets_timeout_s", 2400)),
            image=ImageSpec.model_validate(cfg["image"]) if cfg.get("image") else None,
        )

    def ram_floor_gb(self) -> float:
        return float(self.min_ram_gb or RAM_GB_PER_GPU * self.gpu_count)

    def rent_counts(self, *, pinned: bool = False) -> tuple[int, ...]:
        """GPU counts to look for, best first. Lium gives a pod the node's RAM in proportion to its GPUs: an
        adapter that declares more RAM than its GPUs usually bring may get a node with twice the GPUs (the
        model still sees only the declared ones). `pinned`: a test on a chosen machine takes as many GPUs as
        that machine is rented out with."""
        n = self.gpu_count
        if pinned:
            return tuple(n * k for k in (1, 2, 4, 8) if n * k <= 8)
        extra = bool(self.min_ram_gb and self.min_ram_gb > RAM_GB_PER_GPU * n and 2 * n <= 8)
        return (n, 2 * n) if extra else (n,)

    def run_budget_s(self) -> int:
        assets = self.assets_timeout_s if self.assets else 0
        return assets + self.setup_timeout_s + self.warmup_timeout_s + self.replay_timeout_s + 1200

    def reserve_usd(self, *, pinned: bool = False) -> float:
        """The most one run may cost: reserved in the ledger before the rent, corrected after it."""
        hours = max(1.0, self.run_budget_s() / 3600.0)
        return round(max(self.rent_counts(pinned=pinned)) * self.max_price_per_gpu_hour * hours, 4)


class NodeNetProbeConfig(BaseModel):
    """Network + data-disk qualification inside the node probe (`livecam.nodes.probe.DEFAULT_NET_PROBE`):
    a node that cannot fetch a miner's weights fast enough is the validator's problem, not the miner's."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    r2: bool = True  # presigned GET of the validator's random test object in the private bucket
    r2_key: str = str(DEFAULT_NET_PROBE["r2_key"])
    r2_object_mb: int = Field(default=int(DEFAULT_NET_PROBE["r2_object_mb"]), ge=16, le=8192)
    hf_url: str = str(DEFAULT_NET_PROBE["hf_url"])  # "" = skip the Hugging Face source
    seconds: float = Field(default=float(DEFAULT_NET_PROBE["seconds"]), gt=0.0, le=120.0)  # per source
    warmup_s: float = Field(default=float(DEFAULT_NET_PROBE["warmup_s"]), ge=0.0, le=30.0)
    streams: int = Field(default=int(DEFAULT_NET_PROBE["streams"]), ge=1, le=64)
    chunk_mb: int = Field(default=int(DEFAULT_NET_PROBE["chunk_mb"]), ge=1, le=256)
    disk_path: str = str(DEFAULT_NET_PROBE["disk_path"])  # "" = skip the disk test
    disk_mb: int = Field(default=int(DEFAULT_NET_PROBE["disk_mb"]), ge=16, le=16384)
    disk_max_s: float = Field(default=float(DEFAULT_NET_PROBE["disk_max_s"]), gt=0.0, le=120.0)
    # GPU count → metric → MB/s floor (absolute, any GPU model; a node uses the entry with the smallest count
    # >= its own): docs/ops/node-probe-calibration.md §8
    floors: dict[str, dict[str, float]] = Field(default_factory=lambda: copy.deepcopy(DEFAULT_NET_FLOORS))

    @field_validator("floors")
    @classmethod
    def _known_floors(cls, v: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
        for count, entry in v.items():
            if not str(count).isdigit() or int(count) < 1:
                raise ValueError(f"network/disk floors are keyed by GPU count, got {count!r}")
            unknown = sorted(set(entry) - set(NET_FLOOR_SOURCES))
            if unknown:
                raise ValueError(f"unknown network/disk floors {unknown}; known: {sorted(NET_FLOOR_SOURCES)}")
        return v

    def settings(self) -> dict[str, Any]:
        """The `DEFAULT_NET_PROBE`-shaped mapping `net_probe_args` takes."""
        return self.model_dump(exclude={"enabled", "r2", "floors"})


class NodeProbeConfig(BaseModel):
    """Node performance qualification before any miner code runs (`livecam.nodes.probe`)."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    min_ratio: float = Field(default=DEFAULT_MIN_RATIO, gt=0.0, le=1.5)
    max_failed_nodes: int = Field(default=10, ge=1, le=20)  # then NoCapacity (infra outcome, never the miner)
    timeout_s: int = Field(default=240, ge=30)  # benchmark deadline on the node
    ssh_timeout_s: int = Field(default=1500, ge=60)  # whole step incl. a torch install
    # a node that failed stays excluded for this GPU count across windows for this long (0 = this window only)
    remember_hours: float = Field(default=72.0, ge=0.0)
    slow_nodes_path: str = "~/.livecam/slow_nodes.json"
    torch_spec: str = DEFAULT_TORCH_SPEC  # installed into <remote>/probe/venv only if the image has no torch
    torch_index_url: str = DEFAULT_TORCH_INDEX
    # GPU model → GPU count → metric → reference median (docs/ops/node-probe-calibration.md)
    reference: dict[str, dict[str, dict[str, float]]] = Field(
        default_factory=lambda: copy.deepcopy(DEFAULT_REFERENCE)
    )
    net: NodeNetProbeConfig = Field(default_factory=NodeNetProbeConfig)
    # GPU count → CPU metric → absolute floor (node-probe-v3; the entry with the smallest count >= the node's)
    cpu_floors: dict[str, dict[str, float]] = Field(default_factory=lambda: copy.deepcopy(DEFAULT_CPU_FLOORS))

    @field_validator("cpu_floors")
    @classmethod
    def _known_cpu_floors(cls, v: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
        for count, entry in v.items():
            if not str(count).isdigit() or int(count) < 1:
                raise ValueError(f"CPU floors are keyed by GPU count, got {count!r}")
            unknown = sorted(set(entry) - set(CPU_FLOOR_METRICS))
            if unknown:
                raise ValueError(f"unknown CPU floors {unknown}; known: {sorted(CPU_FLOOR_METRICS)}")
        return v


class RemoteEvalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    window_name: str = "window"
    pod_prefix: str = "livecam-eval"
    only_nodes: tuple[str, ...] = ()  # tests: rent only these machines (executor id prefixes)
    remote_root: str = "/root/sim"  # adapters reference $SIM; keep the simulator's layout
    via_r2: bool = True
    r2_prefix: str = "windows-private"
    presign_expires_s: int = 6 * 3600
    country: str | None = None
    replica_countries: list[str] = Field(default_factory=lambda: ["US", "JP", "HK", "UA", "DE", "CA"])
    min_disk_gb: int | None = 200
    termination_hours: int | None = None
    ssh_pubkey_path: str = "~/.ssh/id_ed25519.pub"
    ledger_path: str = "~/.livecam/spend.sqlite"
    daily_cap_usd: float = 150.0
    heartbeat_path: str = "~/.livecam/validator.heartbeat"
    latch_path: str = "~/.livecam/watchdog.latch"
    keep_pods: bool = False
    wait_running_s: float = 900.0
    # The daily budget is full only because other runs still hold their reservations: wait for one to end
    # (each gives back what it did not spend) instead of leaving the miner for the next window.
    budget_wait_s: float = Field(default=10_800.0, ge=0.0)
    budget_poll_s: float = Field(default=60.0, gt=0.0)
    min_stream_fps: float = 20.0
    max_stream_overlap: float = 0.05
    node_probe: NodeProbeConfig = Field(default_factory=NodeProbeConfig)
    # Sessions the model crashed or hung in that are replayed after a restart of the model, per pod run (C1;
    # w9401: one GPU of eight failed in session 12 of 12). A second crash of the same tape stands.
    crash_replays: int = Field(default=1, ge=0, le=4)
    # An artifact whose adapter failed this many times on validator nodes without a verdict (network /
    # third-party failures, different failures per node, shared causes) is held for an operator instead of
    # being rented again every window: no penalty, no rental (`artifact_failures_path`, cleared on success).
    hold_after_unattributed: int = Field(default=9, ge=1)
    # The validator's reference artifact (A4): it replays the first tape on every node right after our harness
    # is installed and before any miner code (can this clean node record a live session?), and, on the
    # validator itself, every tape a miner's session failed on (is the tape / our harness sound?).
    reference_check: bool = True
    # Sessions our harness failed on the node (fault=infra): replayed once per run (no restart), at most
    harness_replays: int = Field(default=3, ge=0, le=12)
    artifact_failures_path: str = "~/.livecam/artifact_failures.json"
    # Miner code runs only inside containers on the node (livecam.nodes.sandbox_node): setup.sh in a setup
    # container (network on, no access to the validator's files), serve.sh in a hardened one (uid 10001, no
    # network, no capabilities, its GPUs only). False = the simulator's path (miner code as root on the node),
    # kept for comparisons only: nothing the node reports can be trusted there.
    sandbox: bool = True
    sandbox_memory_fraction: float = Field(default=0.85, gt=0.1, le=0.98)
    # disk the sandbox needs on the Docker volume beyond the adapter's min_disk_gb (pod base image + commit)
    sandbox_extra_disk_gb: float = Field(default=30.0, ge=0)  # base 9.7 GB + apt layer + its commit


# ---------------------------------------------------------------------------
# Transport (ssh/scp/rsync) — injectable for tests
# ---------------------------------------------------------------------------


def node_room_script() -> str:
    """`NODE_ROOM ram=<bytes> root=<free bytes> docker=<free bytes>` of the pod."""
    return (
        RAM_LIMIT_SH + "\n"
        "free() { df -B1 --output=avail $1 2>/dev/null | tail -1 | tr -d ' '; }\n"
        'echo "NODE_ROOM ram=$RAM root=$(free /) docker=$(free /var/lib/docker)"\n'
        'echo "NODE_CPU $(sed -n "s/^flags[^:]*://p" /proc/cpuinfo 2>/dev/null | sed -n 1p)"\n'
    )


def parse_node_cpu(out: str) -> frozenset[str]:
    """CPU flags of the node (`NODE_CPU` line), empty when it did not say."""
    m = re.search(r"^NODE_CPU (.*)$", out, re.MULTILINE)
    return frozenset(m.group(1).split()) if m else frozenset()


def parse_node_room(out: str) -> dict[str, float] | None:
    m = re.search(r"^NODE_ROOM ram=(\d*) root=(\d*) docker=(\d*)\s*$", out, re.MULTILINE)
    if m is None:
        return None
    return dict(zip(("ram", "root", "docker"), (float(v or 0) for v in m.groups()), strict=True))


class NodeShell(Protocol):
    def run(self, target: SshTarget, script: str, *, timeout: int) -> tuple[int, str]: ...

    def put(self, target: SshTarget, local: Path, remote: str) -> None: ...

    def rsync_to(self, target: SshTarget, src: str, dst: str) -> None: ...

    def rsync_from(self, target: SshTarget, src: str, dst: str) -> None: ...


class SubprocessShell:
    _OPTS = ("-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=6")

    def run(self, target: SshTarget, script: str, *, timeout: int) -> tuple[int, str]:
        args = target.ssh_args()
        args[1:1] = list(self._OPTS)
        try:
            p = subprocess.run(
                args + ["bash -s"], input=script, text=True, capture_output=True, timeout=timeout
            )
        except subprocess.TimeoutExpired as exc:
            return 124, f"timeout after {timeout}s: {exc}"
        return p.returncode, p.stdout + ("\n[stderr]\n" + p.stderr if p.stderr.strip() else "")

    def put(self, target: SshTarget, local: Path, remote: str) -> None:
        subprocess.run(target.scp_args(str(local), remote), check=True, capture_output=True, timeout=1800)

    def _rsh(self, target: SshTarget) -> str:
        return f"ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -p {target.port}"

    def rsync_to(self, target: SshTarget, src: str, dst: str) -> None:
        subprocess.run(
            ["rsync", "-az", "--delete", "-e", self._rsh(target), src, f"{target.user}@{target.host}:{dst}"],
            check=True,
            capture_output=True,
            timeout=3600,
        )

    def rsync_from(self, target: SshTarget, src: str, dst: str) -> None:
        subprocess.run(
            ["rsync", "-az", "-e", self._rsh(target), f"{target.user}@{target.host}:{src}", dst],
            check=True,
            capture_output=True,
            timeout=3600,
        )


def node_fetch_script(urls: Mapping[str, str], dest: str) -> str:
    """Node script: download every presigned GET URL into dest/<relative path>."""
    lines = ["set -e"]
    for rel, url in sorted(urls.items()):
        q = shlex.quote(f"{dest}/{rel}")
        lines.append(f'mkdir -p "$(dirname {q})" && curl -sfL --retry 3 -o {q} {shlex.quote(url)}')
    return "\n".join(lines) + "\necho FETCHED\n"


def node_upload_script(urls: Mapping[str, str], src: str) -> str:
    """Node script: upload every existing file to its presigned PUT URL; prints UPLOADED=<n>."""
    lines = ["n=0"]
    for rel, url in sorted(urls.items()):
        q = shlex.quote(f"{src}/{rel}")
        lines.append(
            f"if [ -f {q} ]; then curl -sf --retry 3 -X PUT -T {q} {shlex.quote(url)} && n=$((n+1)); fi"
        )
    lines.append('echo "UPLOADED=$n"')
    return "\n".join(lines) + "\n"


def code_bundle(out: Path) -> Path:
    """Slim node bundle: livecam + miner_kit + pyproject (no .env, keys, data or docs)."""
    out.parent.mkdir(parents=True, exist_ok=True)

    def _filter(ti: tarfile.TarInfo) -> tarfile.TarInfo | None:
        name = ti.name
        if "__pycache__" in name or name.endswith((".pyc", ".env")) or "/.env" in name:
            return None
        return ti

    with tarfile.open(out, "w:gz") as tar:
        for name in ("livecam", "miner_kit", "pyproject.toml", "README.md"):
            if (REPO_ROOT / name).exists():
                tar.add(REPO_ROOT / name, arcname=f"code/{name}", filter=_filter)
    return out


def harness_setup_script(remote: str, *, sandbox: bool = False) -> str:
    # sandbox: the venv's CPython lives on the Docker volume (SB_PY), so the miner's copy of the venv
    # (`$SIM/hvenv` in its containers) finds its interpreter at the same path, mounted read-only
    managed = f"export UV_PYTHON_INSTALL_DIR={SB_PY} UV_PYTHON_PREFERENCE=only-managed\n" if sandbox else ""
    # before the node's file system becomes the base image of the miner's containers
    packages = (
        f"""NEED=""
for p in {" ".join(BASE_APT_PACKAGES)}; do dpkg -s "$p" >/dev/null 2>&1 || NEED="$NEED $p"; done
[ -z "$NEED" ] || (apt-get update -qq && apt-get install -y -qq $NEED >/dev/null)
"""
        if sandbox
        else ""
    )
    return f"""set -e
export DEBIAN_FRONTEND=noninteractive
{managed}command -v ffmpeg >/dev/null || (apt-get update -qq && apt-get install -y -qq ffmpeg >/dev/null)
command -v curl >/dev/null || (apt-get update -qq && apt-get install -y -qq curl >/dev/null)
{packages}if [ ! -x {remote}/hvenv/bin/python ]; then
  rm -rf {remote}/hvenv  # a venv whose interpreter is gone (e.g. a moved managed Python) is rebuilt
  command -v uv >/dev/null || (curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null)
  export PATH="$HOME/.local/bin:$PATH"
  uv venv -q --python 3.12 {remote}/hvenv
fi
export PATH="$HOME/.local/bin:$PATH"
export UV_HTTP_TIMEOUT=20 UV_HTTP_RETRIES=6  # a stalled download is retried, not waited for
uv pip install -q --python {remote}/hvenv/bin/python -e "{remote}/code"
echo "NODE_FFMPEG $(ffmpeg -version 2>/dev/null | head -1 | cut -d' ' -f3)"
echo HARNESS_READY
"""


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------


@dataclass
class PodRunRecord:
    hotkey: str
    pod_id: str = ""
    pod_name: str = ""
    country: str = ""
    host: str = ""
    started_at: float = 0.0
    finished_at: float = 0.0
    spend_usd: float | None = None
    error: str = ""
    fault: str = ""
    steps: dict[str, float] = field(default_factory=dict)
    executor_id: str = ""
    driver_version: str = ""
    probe: dict[str, Any] = field(default_factory=dict)  # node performance probe summary (ProbeVerdict)
    crash_recovery: list[dict[str, Any]] = field(default_factory=list)  # sessions replayed after a crash (C1)
    ram_gb: float | None = None  # RAM the pod may really use (its cgroup limit), not what /proc/meminfo says
    gpu_free_checked: bool = False  # every GPU's memory was verified free before the miner's code ran (A2)
    reference: dict[str, Any] = field(default_factory=dict)  # validator reference artifact on this node (A4)
    sandbox: dict[str, Any] = field(default_factory=dict)  # what the miner's containers did (sandbox mode)


class LiumRemoteEvaluator:
    """`SessionEvaluator` that runs every window tape on the miner's declared Lium setup."""

    deadline_fault_kind = "infra"  # its own timeouts classify miner hangs; an overall overrun is ours
    # The miner's code never runs in this process: everything it can cause is typed on the node (session
    # faults, adapter failures). An untyped exception here is ours (A2).
    untyped_fault_kind = "infra"

    def __init__(
        self,
        *,
        adapters: Mapping[str, MinerAdapter],
        config: RemoteEvalConfig,
        private_store: ObjectStore,
        run_root: Path,
        lium_factory: Callable[[], LiumClient] | None = None,
        shell: NodeShell | None = None,
        ledger: SpendLedger | None = None,
        analyzer: Callable[[Path, LoadedTape], RecordingAnalysisLike | None] | None = None,
        logger: ObsLogger | None = None,
    ) -> None:
        self.adapters = dict(adapters)
        self.cfg = config
        self.store = private_store
        self.run_root = run_root
        self.shell = shell or SubprocessShell()
        self._lium_factory = lium_factory or _default_lium
        self.ledger = ledger or SpendLedger(
            Path(config.ledger_path).expanduser(), daily_cap_usd=config.daily_cap_usd
        )
        self.analyzer = analyzer if analyzer is not None else default_analyzer(lambda: self._portraits_dir)
        self.logger = logger
        self.records: dict[str, PodRunRecord] = {}
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()
        self._tapes: dict[str, list[LoadedTape]] = {}
        self._window_id = 0
        self._window_seed = ""
        self._uploaded: dict[str, str] = {}  # rel path → R2 key
        self._portraits_dir: Path | None = None
        self._stream_checks: dict[str, StreamCheck] = {}
        self.node_failures: dict[str, list[NodeAttempt]] = {}  # hotkey → failed nodes (adapter / probe)
        # GPU count → executors that failed the probe (this window + remembered): excluded for everyone
        self.slow_nodes: dict[int, set[str]] = {}
        self.probes: dict[str, list[dict[str, Any]]] = {}  # hotkey → probe summary of every rented node
        self._artifacts: dict[str, str] = {}  # hotkey → artifact hash (shared-cause check, holds)
        self._miner_fault_sigs: dict[str, str] = {}  # hotkey → signature of its adapter miner fault
        self._ref_results: dict[str, tuple[bool, str]] = {}  # tape id → reference replay here (A4)
        self._ref_locks: dict[str, threading.Lock] = {}
        self._sb_plans: dict[str, SandboxPlan] = {}  # sandbox plan per adapter (serve restarts reuse it)
        self._reference_runner = reference_replay
        self._quoted_executor: dict[str, str] = {}
        # pod id → machine of our pods that are still up. Two of them never share a machine: they compete for
        # disk, network and PCIe, so a good node fails the probe and a model may look slower than it is
        self._live_executors: dict[str, str] = {}
        self._rent_lock = threading.Lock()  # one quote → rent at a time, so parallel runs see each other
        self._net_object_ready: bool | None = None  # R2 network-test object: None = not checked yet
        self._cached = CachedRunEvaluator(runs={}, compute_dhashes=True, analyzer=self.analyzer)
        if config.node_probe.enabled and config.node_probe.remember_hours > 0:
            for key in self._load_slow_nodes():
                ex, _, n = key.rpartition(":")
                if ex and n.isdigit():
                    self.slow_nodes.setdefault(int(n), set()).add(ex)

    # -- window binding ---------------------------------------------------------
    def bind_window(
        self, *, tapes: Mapping[str, Sequence[LoadedTape]], window_id: int, window_seed: str, work_dir: Path
    ) -> None:
        self._tapes = {k: list(v) for k, v in tapes.items()}
        self._window_id = window_id
        self._window_seed = window_seed
        first = next((t for ts in self._tapes.values() for t in ts if t.companion_wav_path), None)
        candidates = [work_dir / "portraits"]
        if first is not None and first.companion_wav_path is not None:
            candidates.insert(0, first.companion_wav_path.parent.parent.parent / "portraits")
        self._portraits_dir = next((c for c in candidates if c.is_dir()), None)

    def deadline_s(self, n_tapes: int, tape_duration_s: float) -> float:
        worst = max((a.run_budget_s() for a in self.adapters.values()), default=7200)
        return float(worst + self.cfg.wait_running_s + 1800)

    def _all_tapes(self) -> list[LoadedTape]:
        out: list[LoadedTape] = []
        for kind in ("screen", "duel", "confirm"):
            out.extend(self._tapes.get(kind, []))
        return out

    # -- SessionEvaluator ---------------------------------------------------------
    def prefetch(self, candidates: Sequence[CandidateSubmission]) -> None:
        for c in candidates:
            self._ensure_run(c, replica=False)

    def measure(
        self,
        *,
        candidate: CandidateSubmission,
        tapes: Sequence[LoadedTape],
        window_id: int,
        phase: EvalPhase,
        window_seed: str,
    ) -> list[SessionMeasurement]:
        replica = phase == "replica"
        run_dir = self._ensure_run(candidate, replica=replica, only=list(tapes) if replica else None)
        rec = self.records.get(self._key(candidate.hotkey, replica))
        info: dict[str, Any] = dict(rec.__dict__) if rec is not None else {}
        if not info and (run_dir / "run.done.json").is_file():  # a run finished by an earlier process
            info = json.loads((run_dir / "run.done.json").read_text(encoding="utf-8"))
        self._cached.runs[candidate.hotkey] = CachedRun(run_dir=run_dir, host=str(info.get("host", "")))
        out = self._cached.measure(
            candidate=candidate, tapes=tapes, window_id=window_id, phase=phase, window_seed=window_seed
        )
        node: dict[str, Any] = {
            "node_host": str(info.get("host", "")),
            "node_executor": str(info.get("executor_id", "")),
            "node_country": str(info.get("country", "")),
            "node_driver": str(info.get("driver_version", "")),
        }
        probe = info.get("probe")
        if isinstance(probe, Mapping) and probe:
            node.update(node_info_fields(probe))
            node["node_probe"] = json.dumps(probe, separators=(",", ":"), sort_keys=True, default=str)
        ff = run_dir / "node_ffmpeg.txt"
        if ff.is_file():
            node["node_ffmpeg"] = ff.read_text(encoding="utf-8").strip()[:40]
        sandboxed = bool(info.get("sandbox"))
        if sandboxed:
            sb = json.dumps(info["sandbox"], separators=(",", ":"), sort_keys=True, default=str)
            node["node_sandbox"] = sb
        by_id = {t.meta.tape_id: t for t in tapes}
        for m in out:
            if m.result is not None:
                m.result = m.result.model_copy(update={"node_info": {**m.result.node_info, **node}})
            elif sandboxed and m.failure == "miner" and m.error.startswith("fault=infra"):
                # sandbox run: error.txt was written by the harness where no miner container reaches, so its
                # label is the validator's own (our harness failed this session, replayed once already)
                m.failure = "infra"
            elif self.cfg.reference_check and m.failure == "miner" and m.tape_id in by_id:
                ok, why = self._tape_sound(by_id[m.tape_id])
                if not ok:  # the tape or our harness breaks a protocol-correct artifact: never the miner's
                    m.failure = "infra"
                    m.error = f"validator reference artifact failed this tape too ({why}) | {m.error}"[:1000]
        return out

    def verify_streams(
        self, *, candidate: CandidateSubmission, tapes: Sequence[LoadedTape]
    ) -> StreamCheck | None:
        self._ensure_run(candidate, replica=False)
        return self._stream_checks.get(candidate.hotkey)

    def node_probes(self, hotkey: str) -> list[dict[str, Any]]:
        """Probe summaries of every node rented for this miner in the window (report card)."""
        with self._guard:
            return [dict(p) for p in self.probes.get(hotkey, [])]

    def replicate(self, *, candidate: CandidateSubmission, tapes: Sequence[LoadedTape]) -> Path:
        return self._ensure_run(candidate, replica=True, only=list(tapes))

    # -- pod lifecycle ------------------------------------------------------------------
    @staticmethod
    def _key(hotkey: str, replica: bool) -> str:
        return f"{hotkey}:replica" if replica else hotkey

    def _ensure_run(
        self, cand: CandidateSubmission, *, replica: bool, only: Sequence[LoadedTape] | None = None
    ) -> Path:
        key = self._key(cand.hotkey, replica)
        with self._guard:
            lock = self._locks.setdefault(key, threading.Lock())
            self._artifacts[cand.hotkey] = cand.artifact_hash
        with lock:
            run_dir = self.run_root / (
                _SAFE_NAME.sub("_", cand.hotkey)[:48] + ("-replica" if replica else "")
            )
            done = run_dir / "run.done.json"
            if done.is_file():
                info = json.loads(done.read_text(encoding="utf-8"))
                if info.get("fault") == "miner":
                    raise MinerFault(info.get("error", "miner failure"))
                if info.get("fault"):
                    # infra failures are retried on the next call (the runner retries up to 3 times)
                    done.unlink()
                else:
                    return run_dir
            rec = PodRunRecord(hotkey=cand.hotkey, started_at=time.time())
            self.records[key] = rec
            try:
                try:
                    self._run_pod(cand, run_dir, rec, replica=replica, only=only)
                    self._clear_unattributed(cand.artifact_hash)
                except AdapterNodeFailure as exc:
                    raise self._adapter_fault(cand.hotkey, rec, run_dir, exc) from exc
                except NodeBelowReference as exc:
                    raise self._probe_fault(cand.hotkey, rec, run_dir, exc, cand.setup.gpu_count) from exc
            except MinerFault as exc:
                rec.fault, rec.error = "miner", str(exc)[:500]
                raise
            except (InfraFault, NoCapacity) as exc:
                rec.fault, rec.error = exc.kind, str(exc)[:500]
                raise
            except Exception as exc:
                rec.fault, rec.error = "infra", f"{type(exc).__name__}: {exc}"[:500]
                raise InfraFault(rec.error) from exc
            finally:
                rec.finished_at = time.time()
                run_dir.mkdir(parents=True, exist_ok=True)
                done.write_text(json.dumps(rec.__dict__, indent=2, default=str), encoding="utf-8")
            return run_dir

    def _adapter_fault(
        self, hotkey: str, rec: PodRunRecord, run_dir: Path, exc: AdapterNodeFailure
    ) -> MinerFault | InfraFault:
        """Record the failed node and decide (A2): miner only for the same failure on 2 distinct nodes where
        it can count (`attempt_counts`), and only if no other miner's artifact failed the same way this window
        (a shared cause is ours or a third party's). Everything else: infra, retry on another node."""
        attempt = NodeAttempt(
            host=rec.executor_id or rec.pod_id or rec.host,
            driver=rec.driver_version,
            stage=exc.stage,
            error=exc.detail[-ERROR_TAIL:],
            qualified=self._node_qualified(rec),
            ram_ok=self._ram_ok(hotkey, rec),
        )
        with self._guard:
            attempts = self.node_failures.setdefault(hotkey, [])
            attempts.append(attempt)
            snapshot = list(attempts)
        (run_dir / "node_failures.json").write_text(
            json.dumps([a.__dict__ for a in snapshot], indent=2), encoding="utf-8"
        )
        kind = classify_adapter_failures(snapshot)
        labels = [
            f"{a.host} (driver {a.driver or '?'}, {a.stage}{'' if attempt_counts(a) else ', not counted'})"
            for a in snapshot
            if a.stage != PROBE_STAGE
        ]
        sig = failure_signature(exc.stage, exc.detail[-ERROR_TAIL:])
        shared = self._shared_with(hotkey, sig) if kind == "miner" else []
        self._log(
            "adapter failed on node",
            hotkey=hotkey,
            fault="infra" if shared else kind,
            signature=sig,
            failure_class=failure_class(exc.detail[-ERROR_TAIL:]),
            qualified=attempt.qualified,
            shared_with=",".join(shared),
            nodes=", ".join(labels),
        )
        if kind == "miner" and not shared:
            self._miner_fault_sigs[hotkey] = sig
            n = ADAPTER_FAULT_DISTINCT_NODES
            what = f"same failure ({sig}) on {n} distinct nodes, each checked by the validator first"
            if sig.endswith(":out_of_gpu_memory"):
                what = (
                    f"out of GPU memory on {n} distinct nodes, each checked by the validator first (GPU "
                    "memory verified free before your code ran): the model does not fit the declared setup; "
                    "declare more GPUs or use less memory"
                )
            elif sig.endswith(":out_of_ram"):
                what = (
                    f"killed for using too much RAM on {n} distinct nodes that gave at least what you "
                    f"declared (or {RAM_GB_PER_GPU} GB per GPU): use less, or declare min_ram_gb"
                )
            return MinerFault(f"{exc} — {what}: {', '.join(labels)}")
        self._count_unattributed(hotkey, sig)
        if shared:
            return InfraFault(
                f"{exc} — the same failure ({sig}) hit {len(shared)} other miner artifact(s) this window: a "
                "shared cause (validator side or a third party), not this miner; retrying"
            )
        where = labels[-1] if labels else attempt.host
        return InfraFault(f"{exc} — on node {where}; retrying on a different node")

    def _node_qualified(self, rec: PodRunRecord) -> bool:
        """Did this node pass every check a timeout or OOM depends on (A2)? The performance probe (GPU,
        network, disk and, since node-probe-v3, CPU floors) and GPU memory free before the miner's code.
        With the probe switched off, no timeout or OOM counts against a miner."""
        return bool(rec.probe.get("ok")) and rec.gpu_free_checked

    def _ram_ok(self, hotkey: str, rec: PodRunRecord) -> bool:
        """The node was known to give the RAM this adapter may count on (else an OOM kill is the node's)."""
        adapter = self.adapters.get(hotkey)
        return adapter is not None and rec.ram_gb is not None and rec.ram_gb >= adapter.ram_floor_gb()

    def _shared_with(self, hotkey: str, sig: str) -> list[str]:
        """Other hotkeys (other artifacts) whose adapter failed with the same counted signature."""
        mine = self._artifacts.get(hotkey)
        with self._guard:
            return sorted(
                hk
                for hk, atts in self.node_failures.items()
                if hk != hotkey
                and self._artifacts.get(hk) != mine
                and any(attempt_counts(a) and failure_signature(a.stage, a.error) == sig for a in atts)
            )

    def shared_fault_hotkeys(self) -> list[str]:
        """Hotkeys given an adapter miner fault this window whose signature later hit another miner's
        artifact: the window reclassifies them as infra at CLOSING (A2)."""
        return sorted(hk for hk, sig in self._miner_fault_sigs.items() if self._shared_with(hk, sig))

    # -- unattributed failures per artifact (hold for an operator instead of renting every window) ----------
    def _artifact_failures_file(self) -> Path:
        return Path(self.cfg.artifact_failures_path).expanduser()

    def _load_artifact_failures(self) -> dict[str, dict[str, Any]]:
        try:
            data = json.loads(self._artifact_failures_file().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def _save_artifact_failures(self, data: dict[str, dict[str, Any]]) -> None:
        try:
            path = self._artifact_failures_file()
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=1, sort_keys=True), encoding="utf-8")
            tmp.replace(path)
        except OSError as exc:  # never fail an evaluation over the bookkeeping
            self._log("artifact failure list not written", error=str(exc)[:200])

    def _count_unattributed(self, hotkey: str, sig: str) -> None:
        art = self._artifacts.get(hotkey)
        if not art:
            return
        with self._guard:
            data = self._load_artifact_failures()
            entry = data.setdefault(art, {"count": 0, "signatures": []})
            entry["count"] = int(entry.get("count", 0)) + 1
            entry["last"] = sig[:200]
            entry["hotkey"] = hotkey
            entry["at"] = time.time()
            sigs = [x for x in entry.get("signatures", []) if x != sig][-4:]
            entry["signatures"] = [*sigs, sig[:200]]
            self._save_artifact_failures(data)

    def _clear_unattributed(self, artifact_hash: str) -> None:
        with self._guard:
            data = self._load_artifact_failures()
            if data.pop(artifact_hash, None) is not None:
                self._save_artifact_failures(data)

    def _held(self, artifact_hash: str) -> str | None:
        entry = self._load_artifact_failures().get(artifact_hash) or {}
        n = int(entry.get("count", 0))
        if n < self.cfg.hold_after_unattributed:
            return None
        return (
            f"held for operator review: the adapter failed {n} times on validator nodes without a verdict "
            f"(last: {entry.get('last', '?')}); no penalty — an operator clears it in "
            f"{self.cfg.artifact_failures_path} or the miner commits a new artifact"
        )

    def _slow_nodes_file(self) -> Path:
        return Path(self.cfg.node_probe.slow_nodes_path).expanduser()

    def _load_slow_nodes(self) -> dict[str, dict[str, Any]]:
        """Remembered slow nodes `{"<executor>:<gpu_count>": {"until": epoch, ...}}` that have not expired."""
        try:
            data = json.loads(self._slow_nodes_file().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        now = time.time()
        if not isinstance(data, dict):
            return {}
        return {k: v for k, v in data.items() if isinstance(v, dict) and float(v.get("until", 0)) > now}

    def _remember_slow_node(self, host: str, gpu_count: int, reason: str) -> None:
        hours = self.cfg.node_probe.remember_hours
        if hours <= 0 or not host:
            return
        try:
            data = self._load_slow_nodes()
            now = time.time()
            data[f"{host}:{gpu_count}"] = {"at": now, "until": now + hours * 3600.0, "reason": reason[:300]}
            path = self._slow_nodes_file()
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=1, sort_keys=True), encoding="utf-8")
            tmp.replace(path)
        except OSError as exc:  # never fail an evaluation over the cache
            self._log("slow node list not written", error=str(exc)[:200])

    def _probe_fault(
        self, hotkey: str, rec: PodRunRecord, run_dir: Path, exc: NodeBelowReference, gpu_count: int
    ) -> InfraFault | NoCapacity:
        """Exclude the slow node (this candidate, the rest of the window and, for `remember_hours`, later
        windows, for this GPU count); infra, or no capacity after `node_probe.max_failed_nodes` distinct slow
        nodes. Never a miner fault."""
        host = rec.executor_id or rec.pod_id or rec.host
        if isinstance(exc, NodeGpuFault):
            self._count_unattributed(hotkey, "node GPU failed after the miner's code ran")
        with self._guard:
            attempts = self.node_failures.setdefault(hotkey, [])
            attempts.append(
                NodeAttempt(host=host, driver=rec.driver_version, stage=PROBE_STAGE, error=exc.reason[-300:])
            )
            if host and exc.exclude_for_window:
                self.slow_nodes.setdefault(gpu_count, set()).add(host)
            if host and exc.remember:
                self._remember_slow_node(host, gpu_count, exc.reason)
            snapshot = list(attempts)
        (run_dir / "node_failures.json").write_text(
            json.dumps([a.__dict__ for a in snapshot], indent=2), encoding="utf-8"
        )
        failed = probe_failed_hosts(snapshot)
        limit = self.cfg.node_probe.max_failed_nodes
        self._log("node failed the performance probe", hotkey=hotkey, node=host, failed_nodes=len(failed))
        if len(failed) >= limit:
            return NoCapacity(
                f"{len(failed)} nodes below the performance reference ({', '.join(failed)}); "
                f"last: {exc.reason}"
            )
        return InfraFault(f"{exc.reason} — on node {host}; retrying on a different node")

    def _log(self, msg: str, **inputs: Any) -> None:
        if self.logger is not None:
            self.logger.log("nodes", "nodes.eval.step", reason=msg, inputs=inputs)

    def _pod_name(self, cand: CandidateSubmission, replica: bool) -> str:
        base = _SAFE_NAME.sub("-", f"{self.cfg.pod_prefix}-{self.cfg.window_name}-{cand.hotkey[:10]}").lower()
        return (base + ("-rep" if replica else ""))[:60]

    def _rented(self, hotkey: str, pod: LiumPod, executor_id: str) -> None:
        if not pod.pod_id:
            raise InfraFault(f"rent returned no pod id: {pod.raw}")
        self._quoted_executor[hotkey] = executor_id
        if executor_id:
            with self._guard:
                self._live_executors[pod.pod_id] = executor_id

    def _rent(
        self,
        client: LiumClient,
        adapter: MinerAdapter,
        cand: CandidateSubmission,
        name: str,
        *,
        replica: bool,
    ) -> tuple[LiumPod, str]:
        with self._rent_lock:
            return self._rent_free_machine(client, adapter, cand, name, replica=replica)

    def _rent_free_machine(
        self,
        client: LiumClient,
        adapter: MinerAdapter,
        cand: CandidateSubmission,
        name: str,
        *,
        replica: bool,
    ) -> tuple[LiumPod, str]:
        pub = Path(self.cfg.ssh_pubkey_path).expanduser().read_text(encoding="utf-8").strip()
        hours = self.cfg.termination_hours or termination_hours_for(adapter.run_budget_s())
        setup = cand.setup
        countries: list[str | None] = [adapter.country or self.cfg.country]
        main_rec = self.records.get(cand.hotkey)
        main_country = main_rec.country if (replica and main_rec is not None) else ""
        if replica:
            countries = [c for c in self.cfg.replica_countries if c and c != main_country] or [None]
        exclude_hosts, avoid_drivers = retry_node_preferences(self.node_failures.get(cand.hotkey, []))
        with self._guard:
            ours = frozenset(self._live_executors.values())
            exclude_hosts = exclude_hosts | frozenset(self.slow_nodes.get(setup.gpu_count, set())) | ours
        if exclude_hosts:  # failed, slow or already ours: another host, preferably another driver
            countries += [c for c in self.cfg.replica_countries if c not in countries] + [None]
        fallback: str | None | Literal[False] = False  # a different host with an already-failed driver
        last: Exception | None = None
        for country in countries:
            spec = RentSpec(
                gpu_type=setup.gpu_model,
                gpu_count=setup.gpu_count,
                max_price_per_gpu_hour=adapter.max_price_per_gpu_hour,
                pod_name=name,
                user_public_key=pub,
                termination_hours=hours,
                country=country,
                min_vram_gb=adapter.min_vram_gb,
                min_disk_gb=adapter.min_disk_gb or self.cfg.min_disk_gb,
                min_ram_gb=adapter.min_ram_gb,
            )
            try:
                if not (replica and country is None):  # a replica needs a country other than the main run's
                    best = self._rent_best(client, spec, exclude_hosts, avoid_drivers, cand.hotkey, adapter)
                    if best is not None:
                        return best[0], best[1] or country or ""
                quote = client.rent_by_spec(spec, dry_run=True)
                if replica and main_country and quote.country == main_country:
                    continue
                if exclude_hosts:
                    if executor_id_of(quote.raw) in exclude_hosts:
                        if not avoid_drivers:  # rent the next matching node of the same quote
                            alt = self._rent_alternative(client, spec, quote, exclude_hosts, cand.hotkey)
                            if alt is not None:
                                return alt[0], alt[1] or quote.country or (country or "")
                        continue
                    if executor_driver_of(quote.raw) in avoid_drivers:
                        if fallback is False:
                            fallback = country
                        continue
                pod = client.rent_by_spec(spec, dry_run=False)
                self._rented(cand.hotkey, pod, executor_id_of(quote.raw) or executor_id_of(pod.raw))
                return pod, quote.country or (country or "")
            except LiumApiError as exc:
                last = exc
                if exc.status_code == 409:
                    continue
                raise InfraFault(str(exc)) from exc
        if fallback is not False:  # only same-driver nodes left: still a different host
            spec = replace(spec, country=fallback)
            quote = client.rent_by_spec(spec, dry_run=True)
            if executor_id_of(quote.raw) not in exclude_hosts:
                pod = client.rent_by_spec(spec, dry_run=False)
                self._rented(cand.hotkey, pod, executor_id_of(quote.raw) or executor_id_of(pod.raw))
                return pod, quote.country or (fallback or "")
        again = self._second_chance_hosts(cand.hotkey) - ours
        if again and not replica:  # nothing else is free: a failure seen once on a checked node may be chance
            spec = replace(spec, country=adapter.country or self.cfg.country)
            best = self._rent_best(
                client, spec, exclude_hosts - again, frozenset(), cand.hotkey, adapter
            )
            if best is not None:
                self._log("no other node is free: the same machine again", hotkey=cand.hotkey)
                return best[0], best[1]
        if exclude_hosts:
            raise NoCapacity(
                f"no other {setup.gpu_count}x {setup.gpu_model} node: {len(ours)} already run one of our "
                f"pods, {len(exclude_hosts - ours)} failed before; excluded {sorted(exclude_hosts)}: {last}"
            )
        raise NoCapacity(
            f"no {setup.gpu_count}x {setup.gpu_model} <= ${adapter.max_price_per_gpu_hour}/GPU-h: {last}"
        )

    def _reserve(self, pod_name: str, hotkey: str, *, usd: float, ttl_s: float) -> Reservation:
        """Reserve the most this run may cost. When only other open runs stand in the way, wait for them."""
        give_up = time.monotonic() + self.cfg.budget_wait_s
        waiting = False
        while True:
            try:
                return self.ledger.reserve(
                    key=f"pod:{pod_name}", provider="lium", usd=usd, note=hotkey, ttl_s=ttl_s
                )
            except BudgetExceeded as exc:
                if not exc.may_free or time.monotonic() >= give_up:
                    raise NoCapacity(f"daily GPU budget exhausted: {exc}") from exc
                if not waiting:
                    self._log("daily budget held by other runs: waiting", hotkey=hotkey, error=str(exc))
                waiting = True
            touch_heartbeat(Path(self.cfg.heartbeat_path).expanduser())
            time.sleep(self.cfg.budget_poll_s)

    def _run_pod(
        self,
        cand: CandidateSubmission,
        run_dir: Path,
        rec: PodRunRecord,
        *,
        replica: bool,
        only: Sequence[LoadedTape] | None,
    ) -> None:
        adapter = self.adapters.get(cand.hotkey)
        if adapter is None:
            raise InfraFault(f"no miner adapter configured for {cand.hotkey}")
        if latch_blocks_start(Path(self.cfg.latch_path).expanduser()):
            raise InfraFault("watchdog latch is set: renting blocked until an operator clears it")
        held = self._held(cand.artifact_hash)
        if held:
            raise NoCapacity(held)
        run_dir.mkdir(parents=True, exist_ok=True)
        if self.cfg.node_probe.enabled:
            failed = probe_failed_hosts(self.node_failures.get(cand.hotkey, []))
            if len(failed) >= self.cfg.node_probe.max_failed_nodes:
                raise NoCapacity(
                    f"{len(failed)} nodes below the performance reference this window ({', '.join(failed)})"
                )
        touch_heartbeat(Path(self.cfg.heartbeat_path).expanduser())
        name = self._pod_name(cand, replica)
        hours_budget = max(1.0, adapter.run_budget_s() / 3600.0)
        reservation = self._reserve(
            name,
            cand.hotkey,
            usd=adapter.reserve_usd(pinned=bool(self.cfg.only_nodes)),
            # a run never outlives twice its budget + 1 h: past that, reconcile() frees it
            ttl_s=2.0 * hours_budget * 3600.0 + 3600.0,
        )
        pod: LiumPod | None = None
        client = self._lium_factory()
        settled = False
        try:
            t0 = time.monotonic()
            pod, country = self._rent(client, adapter, cand, name, replica=replica)
            if pod.price_per_gpu_hour:  # the real price is usually far below the adapter's limit
                gpus = max(adapter.rent_counts(pinned=bool(self.cfg.only_nodes)))
                self.ledger.reduce(reservation.reservation_id, gpus * pod.price_per_gpu_hour * hours_budget)
            rec.pod_id, rec.pod_name, rec.country = pod.pod_id, name, country
            rec.executor_id = self._quoted_executor.pop(cand.hotkey, "")
            (run_dir / "pod.json").write_text(
                json.dumps({"pod_id": pod.pod_id, "name": name, "country": country})
            )
            running = client.wait_until_running(
                pod.pod_id, timeout_s=self.cfg.wait_running_s, poll_interval_s=10
            )
            if running.ssh_target is None:
                raise InfraFault("pod has no ssh target")
            target = running.ssh_target
            rec.host = f"lium:{pod.pod_id}:{country}"
            rec.steps["rent_s"] = round(time.monotonic() - t0, 1)
            self._wait_ssh(target)
            rec.driver_version = self._verify_hardware(target, cand.setup, run_dir, rec)
            self._check_room(target, adapter, rec)
            rec.steps["verify_s"] = round(time.monotonic() - t0, 1)
            if self.cfg.node_probe.enabled:  # before any miner code touches the node
                self._probe_node(
                    target, cand.setup, run_dir, rec, replica=replica, min_free_gb=self._min_free_gb(adapter)
                )
                rec.steps["probe_s"] = round(time.monotonic() - t0, 1)
            tapes = list(only) if only is not None else self._all_tapes()
            self._push(target, adapter, run_dir, tapes, replica=replica, hotkey=cand.hotkey)
            rec.steps["push_s"] = round(time.monotonic() - t0, 1)
            # our harness, then the canary (validator code only, before any miner code runs on the node)
            self._harness_setup(target, run_dir)
            self._canary(target, cand, run_dir, rec, tapes)
            try:
                if self.cfg.sandbox:  # from here on miner code runs only inside its containers
                    self._sandbox_setup(target, adapter, cand, run_dir, rec)
                elif adapter.assets:  # mirrored artifact streams in while setup.sh runs
                    self._setup_with_assets(target, adapter, run_dir, harness_done=True)
                else:
                    self._setup(target, adapter, run_dir, harness_done=True)
                rec.steps["setup_s"] = round(time.monotonic() - t0, 1)
                self._serve(target, adapter, run_dir)
                rec.steps["serve_s"] = round(time.monotonic() - t0, 1)
                touch_heartbeat(Path(self.cfg.heartbeat_path).expanduser())
                self._replay(target, adapter, run_dir)
            except AdapterNodeFailure as exc:  # a GPU that died under the miner's code is the node's (A2)
                # the node is released next: the miner's leftovers may be killed before the check
                healthy, why = self._gpu_check(target, cand, run_dir, kill_leftovers=True)
                if not healthy:
                    msg = f"GPU failed after the adapter's {exc.stage} failed: {why}"
                    self._note_node(rec, cand.hotkey, msg)
                    raise NodeGpuFault(msg) from exc
                raise
            self._recover_crashes(target, adapter, cand, run_dir, rec)
            if cand.n_streams > 1 and not replica:
                self._multistream(target, adapter, cand, run_dir)
            rec.steps["replay_s"] = round(time.monotonic() - t0, 1)
            self._fetch(target, run_dir, tapes, replica=replica, hotkey=cand.hotkey)
            rec.steps["fetch_s"] = round(time.monotonic() - t0, 1)
        finally:
            if pod is not None and pod.pod_id and not self.cfg.keep_pods:
                spend = None
                try:
                    spend_raw = client.get_pod(pod.pod_id).raw.get("spend_to_date")
                    spend = float(spend_raw) if isinstance(spend_raw, (int, float)) else None
                except Exception:
                    spend = None
                try:
                    client.terminate_pod(pod.pod_id)
                    with self._guard:  # a pod that could not be terminated still occupies its machine
                        self._live_executors.pop(pod.pod_id, None)
                finally:
                    rec.spend_usd = spend
                    self.ledger.settle(reservation.reservation_id, actual_usd=spend, note=f"pod {pod.pod_id}")
                    settled = True
            if not settled:
                if pod is None:
                    self.ledger.release(reservation.reservation_id, note="rent failed")
                else:  # kept pod: book the reservation, the reaper settles the rest
                    self.ledger.settle(reservation.reservation_id, actual_usd=None, note="pod kept")
            client.close()

    def _wait_ssh(self, target: SshTarget) -> None:
        for _ in range(40):
            rc, out = self.shell.run(target, "echo ssh-ok", timeout=40)
            if rc == 0 and "ssh-ok" in out:
                return
            time.sleep(10)
        raise InfraFault("ssh never came up on the rented pod")

    def _verify_hardware(
        self, target: SshTarget, setup: GpuSetup, run_dir: Path, rec: PodRunRecord | None = None
    ) -> str:
        """Check the node's GPUs against the declared setup (infra on mismatch) and that their memory is free
        before any miner code runs (`NodeGpuBusy` otherwise; A2: an OOM can only be the miner's on a node
        whose memory was all theirs); return the driver version."""
        rc, out = self.shell.run(
            target,
            "nvidia-smi --query-gpu=name,memory.total,driver_version,power.limit,memory.used "
            "--format=csv,noheader",
            timeout=120,
        )
        (run_dir / "inventory.txt").write_text(out, encoding="utf-8")
        if rc != 0:
            raise InfraFault(f"nvidia-smi failed on the pod: {out[-300:]}")
        try:
            inv = GpuInventory(devices=parse_nvidia_smi_csv(out.split("[stderr]")[0]))
        except ValueError as exc:
            raise InfraFault(f"cannot parse nvidia-smi: {exc}") from exc
        res = verify_gpu_against_setup(inv, setup)
        if not res.ok:
            raise InfraFault(f"rented node does not match the declared setup: {res.reason}")
        used = [(i, d.memory_used_mib, d.memory_mib) for i, d in enumerate(inv.devices)]
        if inv.devices and all(u is not None for _, u, _ in used):
            busy = [(i, u, t) for i, u, t in used if u is not None and u > max(GPU_BUSY_MIB, 0.03 * t)]
            if busy:
                i, u, t = busy[0]
                raise NodeGpuBusy(
                    f"GPU {i} already uses {u:.0f} of {t:.0f} MiB before the miner's code ran "
                    f"({len(busy)} busy GPU(s))"
                )
            if rec is not None:
                rec.gpu_free_checked = True
        return inv.devices[0].driver_version if inv.devices else ""

    def _check_room(self, target: SshTarget, adapter: MinerAdapter, rec: PodRunRecord) -> None:
        """RAM, disk and CPU the pod really has, seconds after it started (Lium's list names the whole
        machine's): `NodeTooSmall` before minutes of probe and harness setup are spent on it. The sandbox
        checks the workspace again when it is prepared."""
        _rc, out = self.shell.run(target, node_room_script(), timeout=60)
        flags = parse_node_cpu(out)
        if flags and (lacks := [f for f in adapter.cpu_flags if f not in flags]):
            raise NodeTooSmall(f"the node's processor has no {', '.join(lacks)} (cpu_flags)")
        room = parse_node_room(out)
        if room is None:
            return
        rec.ram_gb = round(room["ram"] / 1e9, 1) if room["ram"] else None
        if adapter.min_ram_gb and rec.ram_gb is not None and rec.ram_gb < adapter.min_ram_gb:
            raise NodeTooSmall(
                f"node gives {rec.ram_gb:.0f} GB of RAM, the adapter needs {adapter.min_ram_gb} GB "
                "(min_ram_gb)"
            )
        free = max(room["root"], room["docker"]) / 1e9  # the workspace goes to the larger of the two
        if self.cfg.sandbox and adapter.image is None and free < float(adapter.min_disk_gb or 0):
            raise NodeTooSmall(
                f"node has {free:.0f} GB free, the adapter needs {adapter.min_disk_gb} GB (min_disk_gb)"
            )

    def _second_chance_hosts(self, hotkey: str) -> frozenset[str]:
        """Checked nodes on which this adapter failed exactly once (and nothing else went wrong there)."""
        attempts = self.node_failures.get(hotkey, [])
        hosts = [a.host for a in attempts if a.host]
        once = {a.host for a in attempts if a.stage != PROBE_STAGE and hosts.count(a.host) == 1}
        with self._guard:
            return frozenset(once - {h for hs in self.slow_nodes.values() for h in hs})

    def _probe_node(
        self,
        target: SshTarget,
        setup: GpuSetup,
        run_dir: Path,
        rec: PodRunRecord,
        *,
        replica: bool = False,
        min_free_gb: float | None = None,
    ) -> None:
        """Run the performance probe; `NodeBelowReference` if the node underperforms its GPU class,
        `NodeTooSmall` if its data disk has less than the adapter's `min_disk_gb` free (checked when the probe
        measured the disk; the asset stage re-checks against the mirror's size)."""
        pc = self.cfg.node_probe
        net_args, net_floors = self._net_probe_plan(setup.gpu_count)
        script = probe_shell_script(
            self._remote(),
            torch_spec=pc.torch_spec,
            torch_index_url=pc.torch_index_url,
            timeout_s=pc.timeout_s,
            extra_args=net_args,
        )
        t0 = time.monotonic()
        rc, out = self.shell.run(target, script, timeout=pc.ssh_timeout_s)
        seconds = round(time.monotonic() - t0, 1)
        (run_dir / "probe.log").write_text(out[-50000:], encoding="utf-8")
        try:
            report = parse_probe_output(out)
        except ValueError:
            tail = out.split("[stderr]")[-1][-300:].strip()
            report = {"version": PROBE_VERSION, "ok": False, "error": f"no probe report (rc={rc}): {tail}"}
        (run_dir / "probe.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
        verdict = qualify_node(
            report,
            gpu_model=setup.gpu_model,
            gpu_count=setup.gpu_count,
            reference=pc.reference,
            min_ratio=pc.min_ratio,
            net_floors=net_floors,
            cpu_floors=net_floors_for(pc.cpu_floors, setup.gpu_count),
        )
        m = re.search(r"TORCH_SOURCE=(\S+)", out)
        mi = re.search(r"TORCH_INSTALL_S=(\d+)", out)
        rec.probe = {
            **verdict.summary(),
            "executor": rec.executor_id,
            "country": rec.country,
            "pod_id": rec.pod_id,
            "replica": replica,
            "seconds": seconds,
            "torch_source": m.group(1) if m else "",
            "torch_install_s": int(mi.group(1)) if mi else None,
        }
        with self._guard:
            self.probes.setdefault(rec.hotkey, []).append(dict(rec.probe))
        self._log(
            "node probe",
            step="probe",
            pod_id=rec.pod_id,
            seconds=seconds,
            executor=rec.executor_id,
            ok=verdict.ok,
            reference=verdict.reference_key,
            reason=verdict.reason,
            metrics=verdict.metrics,
            thresholds=verdict.thresholds,
            facts=verdict.facts,
        )
        if not verdict.ok:
            down = source_unavailable(report, verdict.failures)
            raise NodeSourceDown(verdict.reason) if down else NodeBelowReference(verdict.reason)
        raw_disk = report.get("disk")
        disk: Mapping[str, Any] = raw_disk if isinstance(raw_disk, Mapping) else {}
        free = disk.get("free_gb")
        if min_free_gb and isinstance(free, (int, float)) and free < min_free_gb:
            rec.probe.update(disk_free_gb=free, min_free_gb=min_free_gb, ok=False)
            raise NodeTooSmall(
                f"node has {free:.0f} GB free on {disk.get('path') or 'its data disk'}; "
                f"the adapter needs {min_free_gb:.0f} GB (min_disk_gb)"
            )

    def _net_probe_plan(self, gpu_count: int) -> tuple[list[str], dict[str, float]]:
        """(node-script arguments, floors to check for a `gpu_count`-GPU node) for the network/disk part of
        the probe. A floor is only checked for a source that is actually measured: the R2 source needs a
        presigned http(s) URL of the test object (not with a local store), HF an `hf_url`, disk a path."""
        nc = self.cfg.node_probe.net
        if not nc.enabled:
            return [], {}
        r2_url = self._net_test_url() if nc.r2 else None
        args = net_probe_args(nc.settings(), r2_url=r2_url, disk_fallback=self._remote())
        measured = {
            "net_r2_mbps": bool(r2_url),
            "net_hf_mbps": bool(nc.hf_url),
            "disk_write_mbps": bool(nc.disk_path),
        }
        return args, {k: v for k, v in net_floors_for(nc.floors, gpu_count).items() if measured.get(k)}

    def _net_test_url(self) -> str | None:
        """Presigned GET URL of the random network-test object in the private bucket (uploaded once per
        bucket, checked once per evaluator); None (R2 source skipped, logged) if the store cannot serve it."""
        nc = self.cfg.node_probe.net
        fn = getattr(self.store, "presign_get", None)
        url = str(fn(nc.r2_key, expires_s=7200)) if callable(fn) else ""
        if not url.startswith(("https://", "http://")):  # a local store: the node could not fetch it anyway
            return None
        with self._guard:
            if self._net_object_ready is None:
                t0 = time.monotonic()
                try:
                    uploaded = ensure_net_test_object(self.store, nc.r2_key, nc.r2_object_mb)
                    self._net_object_ready = True
                    self._log(
                        "network test object ready",
                        key=nc.r2_key,
                        uploaded=uploaded,
                        seconds=round(time.monotonic() - t0, 1),
                    )
                except Exception as exc:  # never fail an evaluation over our own test object
                    self._net_object_ready = False
                    self._log("network test object unavailable: R2 source skipped", error=str(exc)[:300])
            if not self._net_object_ready:
                return None
        return url

    def _rent_best(
        self,
        client: LiumClient,
        spec: RentSpec,
        exclude: frozenset[str],
        avoid_drivers: frozenset[str],
        hotkey: str,
        adapter: MinerAdapter,
    ) -> tuple[LiumPod, str] | None:
        """The best listed node for this adapter, with more GPUs than declared only if its RAM needs that
        (`MinerAdapter.rent_counts`)."""
        for count in adapter.rent_counts(pinned=bool(self.cfg.only_nodes)):
            wider = replace(spec, gpu_count=count)
            try:  # the quote names the template to rent with
                quote = client.rent_by_spec(replace(wider, min_ram_gb=None), dry_run=True)
            except LiumApiError as exc:
                if exc.status_code == 409:
                    continue
                raise
            best = self._rent_listed(client, wider, quote, exclude, avoid_drivers, hotkey, adapter)
            if best is not None:
                return best
        if self.cfg.only_nodes:
            raise NoCapacity(f"none of the chosen nodes is free: {', '.join(self.cfg.only_nodes)}")
        return None

    def _rent_listed(
        self,
        client: LiumClient,
        spec: RentSpec,
        quote: LiumPod,
        exclude: frozenset[str],
        avoid_drivers: frozenset[str],
        hotkey: str,
        adapter: MinerAdapter,
    ) -> tuple[LiumPod, str] | None:
        """Rent the best node of Lium's full list (`rank_listed_nodes`) → (pod, its country code); None when
        the list is not available or nothing on it can be rented (then Lium's own pick is used)."""
        template = str(quote.raw.get("template_id") or "")
        if not template or spec.min_vram_gb:  # the list is not filtered by VRAM: leave that to Lium
            return None
        try:
            listed = client.list_executors()
        except (LiumApiError, httpx.HTTPError) as exc:
            self._log("node list not available: Lium picks the node", hotkey=hotkey, error=str(exc)[:200])
            return None
        if self.cfg.only_nodes:
            listed = [ex for ex in listed if str(ex.get("id", "")).startswith(self.cfg.only_nodes)]
        quoted = quote.raw.get("selected_executor") or quote.raw.get("executor")
        quoted_gpu = quoted.get("specs", {}).get("gpu", {}) if isinstance(quoted, Mapping) else {}
        probe = self.cfg.node_probe
        net_floors = net_floors_for(probe.net.floors, spec.gpu_count)
        ranked = rank_listed_nodes(
            listed,
            spec,
            exclude=exclude,
            avoid_drivers=avoid_drivers,
            min_mbytes_s=max((v for k, v in net_floors.items() if k.startswith("net_")), default=0.0),
            min_vcpus=net_floors_for(probe.cpu_floors, spec.gpu_count).get("cpu_vcpus", 0.0),
            min_cuda=_num(quoted_gpu.get("cuda_driver")) if isinstance(quoted_gpu, Mapping) else None,
            want_ram_gb=adapter.ram_floor_gb(),
            cpu_flags=adapter.cpu_flags,
        )
        for ex, why in ranked[:8]:
            ex_id, loc = str(ex["id"]), ex.get("location")
            try:
                pod = client.rent_executor(
                    ex_id,
                    pod_name=spec.pod_name,
                    user_public_key=spec.user_public_key,
                    template_id=template,
                    termination_hours=spec.termination_hours,
                    gpu_count=spec.gpu_count,
                    expected_price_per_gpu_hour=float(ex["price_per_gpu"]),
                )
            except LiumApiError as exc:
                if exc.status_code in (400, 404, 409, 422):
                    continue  # taken, repriced or not rentable this way
                raise InfraFault(str(exc)) from exc
            self._rented(hotkey, pod, ex_id)
            self._log(
                "rented the best listed node",
                hotkey=hotkey,
                executor=ex_id,
                price_per_gpu=ex["price_per_gpu"],
                gpus=spec.gpu_count,
                ram_gb=listed_ram_gb(ex, spec.gpu_count),
                download_mbit_s=ex.get("effective_download_speed_mbps"),
                expected_problems=why,
                matching=len(ranked),
            )
            return pod, str(loc.get("country_code") or "") if isinstance(loc, Mapping) else ""
        return None

    def _rent_alternative(
        self,
        client: LiumClient,
        spec: RentSpec,
        quote: LiumPod,
        exclude: frozenset[str],
        hotkey: str,
    ) -> tuple[LiumPod, str] | None:
        """Rent the first other node of a quote's `alternatives_considered` (same spec, within the price cap)
        when the quoted node is excluded → (pod, its country code); None if there is none or it is gone."""
        template = str(quote.raw.get("template_id") or "")
        if not template:
            return None
        for alt in quote_alternatives(quote.raw):
            ex_id = str(alt["id"])
            price = alt.get("price_per_gpu")
            if ex_id in exclude or not isinstance(price, (int, float)) or price > spec.max_price_per_gpu_hour:
                continue
            if int(alt.get("available_gpu_count") or spec.gpu_count) < spec.gpu_count:
                continue
            try:
                pod = client.rent_executor(
                    ex_id,
                    pod_name=spec.pod_name,
                    user_public_key=spec.user_public_key,
                    template_id=template,
                    termination_hours=spec.termination_hours,
                    gpu_count=spec.gpu_count,
                    expected_price_per_gpu_hour=float(price),
                )
            except LiumApiError as exc:
                if exc.status_code in (404, 409):
                    continue  # taken or repriced since the quote
                raise InfraFault(str(exc)) from exc
            self._rented(hotkey, pod, ex_id)
            self._log("rented an alternative node", hotkey=hotkey, executor=ex_id, excluded=sorted(exclude))
            return pod, str(alt.get("country_code") or "")
        return None

    def _remote(self) -> str:
        return self.cfg.remote_root

    def _r2_window_prefix(self) -> str:
        return f"{self.cfg.r2_prefix}/{self._window_id}"

    def _upload_inputs(self, tapes: Sequence[LoadedTape]) -> dict[str, str]:
        """Upload tapes/portraits once per window to the private bucket; return rel path → key."""
        with self._guard:
            want: dict[str, Path] = {}
            for t in tapes:
                if t.companion_wav_path is None:
                    continue
                tdir = t.companion_wav_path.parent
                for f in sorted(p for p in tdir.rglob("*") if p.is_file()):
                    want[f"tapes/{tdir.name}/{f.relative_to(tdir).as_posix()}"] = f
                if self._portraits_dir is not None:
                    pf = self._portraits_dir / f"{t.persona.persona_id}.png"
                    if pf.is_file():
                        want[f"portraits/{pf.name}"] = pf
            for rel, f in sorted(want.items()):
                if rel in self._uploaded:
                    continue
                key = f"{self._r2_window_prefix()}/inputs/{rel}"
                upload = getattr(self.store, "upload_file", None)
                if callable(upload):
                    upload(key, f)
                else:
                    self.store.put_bytes(key, f.read_bytes())
                self._uploaded[rel] = key
            return {rel: self._uploaded[rel] for rel in want}

    def _presign(self, key: str, method: str) -> str:
        fn = getattr(self.store, "presign_get" if method == "GET" else "presign_put", None)
        if not callable(fn):
            raise InfraFault("private store cannot presign URLs (R2 required for the remote evaluator)")
        return str(fn(key, expires_s=self.cfg.presign_expires_s))

    def _push(
        self,
        target: SshTarget,
        adapter: MinerAdapter,
        run_dir: Path,
        tapes: Sequence[LoadedTape],
        *,
        replica: bool,
        hotkey: str,
    ) -> None:
        remote = self._remote()
        tb = code_bundle(run_dir / "code.tar.gz")
        rc, out = self.shell.run(
            target, f"mkdir -p {remote}/out {remote}/tapes {remote}/portraits", timeout=60
        )
        if rc != 0:
            raise InfraFault(f"mkdir on node failed: {out[-200:]}")
        self.shell.put(target, tb, f"{remote}/code.tar.gz")
        rc, out = self.shell.run(target, f"cd {remote} && rm -rf code && tar -xzf code.tar.gz", timeout=300)
        if rc != 0:
            raise InfraFault(f"unpacking the node bundle failed: {out[-200:]}")
        if self.cfg.via_r2:
            keys = self._upload_inputs(tapes)
            urls = {rel: self._presign(key, "GET") for rel, key in keys.items()}
            rc, out = self.shell.run(target, node_fetch_script(urls, remote), timeout=1800)
            if rc != 0 or "FETCHED" not in out:
                raise InfraFault(f"node failed to pull tapes from R2: {out[-300:]}")
        else:
            for t in tapes:
                if t.companion_wav_path is not None:
                    tdir = t.companion_wav_path.parent
                    self.shell.rsync_to(target, f"{tdir}/", f"{remote}/tapes/{tdir.name}/")
            if self._portraits_dir is not None:
                self.shell.rsync_to(target, f"{self._portraits_dir}/", f"{remote}/portraits/")
        # sandbox: staged on the Docker volume, copied into the workspace once its disk is chosen
        model_dir = SB_ADAPTER if self.cfg.sandbox else f"{remote}/model"
        if self.cfg.sandbox:
            self.shell.run(target, f"rm -rf {model_dir} && mkdir -p {model_dir}", timeout=60)
        self.shell.rsync_to(target, f"{adapter.adapter_dir}/", f"{model_dir}/")
        self._log("pushed", hotkey=hotkey, replica=replica, tapes=len(tapes))

    # -- validator artifact mirror (livecam.nodes.asset_mirror) --------------------------------------------
    def _setup_with_assets(
        self, target: SshTarget, adapter: MinerAdapter, run_dir: Path, *, harness_done: bool = False
    ) -> None:
        """Harness venv first (a few seconds on an idle link; started after the transfer it starves behind
        32 saturating streams: > 10 min measured), then start pulling the adapter's mirrored assets and run
        setup.sh at once while they stream in (setup.sh may start on each file as soon as it is verified),
        then wait for the transfer. A failed, stalled or too slow transfer is the validator's → `InfraFault`
        (retry on another node), also when setup.sh failed because of it; setup.sh failing on a complete
        transfer stays an adapter failure."""
        run_dir.mkdir(parents=True, exist_ok=True)
        if not harness_done:
            self._harness_setup(target, run_dir)
        started = self._start_assets(target, adapter, run_dir)
        deadline = time.monotonic() + adapter.assets_timeout_s
        streaming = any(e["status"] == "started" for e in started)
        try:
            self._adapter_setup(
                target,
                adapter,
                run_dir,
                timeout_s=adapter.setup_timeout_s + (adapter.assets_timeout_s if streaming else 0),
            )
        except AdapterNodeFailure as exc:
            self._finish_assets(target, run_dir, started, deadline=time.monotonic() + 30, setup_failed=exc)
            raise
        self._finish_assets(target, run_dir, started, deadline=deadline)

    def _start_assets(self, target: SshTarget, adapter: MinerAdapter, run_dir: Path) -> list[dict[str, Any]]:
        """Start one detached fetcher per mirrored asset (presigned GETs, many streams, every chunk verified).
        An asset without a mirror in the bucket is skipped: the adapter's own fallback (e.g. Hugging Face)
        installs it. Returns the report entries (status `started` / `no_mirror`)."""
        remote = self._remote()
        run_dir.mkdir(parents=True, exist_ok=True)
        report: list[dict[str, Any]] = []
        for spec in adapter.assets:
            entry: dict[str, Any] = {"name": spec.name, "prefix": spec.prefix, "dest": spec.dest}
            report.append(entry)
            if not spec.dest_allowed(remote):
                raise InfraFault(f"asset {spec.name}: dest {spec.dest} outside the node's data roots")
            try:
                manifest = load_manifest(self.store, spec.prefix)
            except ValueError as exc:  # our own bucket holds a broken manifest: fall back, loudly
                manifest = None
                entry["error"] = f"bad manifest: {exc}"[:300]
            if manifest is None:
                entry["status"] = "no_mirror"
                self._log("no asset mirror, adapter falls back", asset=spec.name, prefix=spec.prefix)
                continue
            need = max(manifest.total_bytes, int((adapter.min_disk_gb or 0) * 1e9))
            free = self._free_bytes(target, spec.dest)
            entry.update(free_bytes=free, need_bytes=need)
            if free is not None and free < need:  # e.g. Lium pods with a ~100 GB /var/lib/docker volume
                entry["status"] = "no_space"
                (run_dir / "assets.json").write_text(
                    json.dumps(report, indent=2, default=str), encoding="utf-8"
                )
                raise InfraFault(
                    f"node has {free / 1e9:.0f} GB free under {spec.dest}; {adapter.name} needs "
                    f"{need / 1e9:.0f} GB (artifact {manifest.total_bytes / 1e9:.0f} GB, min_disk_gb)"
                )
            files = fetch_spec(manifest, spec.name, lambda key: self._presign(key, "GET"), spec.prefix)
            local = run_dir / "assets" / f"{spec.name}.json"
            local.parent.mkdir(parents=True, exist_ok=True)
            local.write_text(json.dumps(files), encoding="utf-8")
            node_spec = f"{remote}/assets/{spec.name}.json"
            self.shell.run(target, f"mkdir -p {remote}/assets {remote}/out", timeout=60)
            self.shell.put(target, local, node_spec)
            local.unlink()  # presigned URLs: do not keep them in the run directory
            meta = f"{spec.dest}/.assets/{spec.name}"
            log = f"{remote}/out/assets_{spec.name}.log"
            job = node_fetch_command(remote, node_spec, spec.dest, spec.streams, first=spec.first)
            job += f" > {log} 2>&1; rm -f {node_spec}"
            script = (
                f"rm -f {meta}.complete {meta}.failed {meta}.fetching; "
                f"setsid -f bash -c {shlex.quote(job)} < /dev/null > /dev/null 2>&1; "
                f"for i in $(seq 1 120); do [ -f {meta}.fetching ] || [ -f {meta}.complete ] || "
                f"[ -f {meta}.failed ] && break; sleep 1; done; "
                f"ls {meta}.fetching {meta}.complete {meta}.failed 2>/dev/null; tail -3 {log}"
            )
            _rc, out = self.shell.run(target, script, timeout=300)
            if f"{spec.name}.fetching" not in out and f"{spec.name}.complete" not in out:
                why = "failed at start" if f"{spec.name}.failed" in out else "did not start"
                raise InfraFault(f"asset transfer {spec.name} {why} on the node: {out[-300:]}")
            entry.update(
                status="started",
                content_hash=manifest.content_hash,
                bytes=manifest.total_bytes,
                files=len(manifest.files),
                log=log,
                t0=time.monotonic(),
            )
            self._log("asset transfer started", asset=spec.name, gb=round(manifest.total_bytes / 1e9, 2))
        (run_dir / "assets.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        return report

    def _free_bytes(self, target: SshTarget, path: str) -> int | None:
        """Free bytes on the filesystem that holds path (its nearest existing parent); None if unknown."""
        q = shlex.quote(path)
        rc, out = self.shell.run(
            target,
            f'd={q}; while [ ! -d "$d" ]; do d=$(dirname "$d"); done; df -B1 --output=avail "$d" | tail -1',
            timeout=60,
        )
        tail = out.split("[stderr]")[0].strip().splitlines()
        try:
            return int(tail[-1].strip()) if rc == 0 and tail else None
        except ValueError:
            return None

    def _finish_assets(
        self,
        target: SshTarget,
        run_dir: Path,
        started: list[dict[str, Any]],
        *,
        deadline: float,
        setup_failed: AdapterNodeFailure | None = None,
    ) -> None:
        """Wait for every started transfer (`ASSETS_DONE` / `FETCH_FAILED` in its node log). Raises
        `InfraFault` when one failed or did not finish by the deadline. After a setup.sh failure
        (`setup_failed`) an unfinished transfer is the cause: `InfraFault` as well."""
        for entry in started:
            if entry.get("status") != "started":
                continue
            out = ""
            done: dict[str, Any] | None = None
            while True:
                _rc, out = self.shell.run(target, f"tail -5 {entry['log']}", timeout=60)
                done = parse_done(out)
                if done is not None or "FETCH_FAILED" in out or time.monotonic() >= deadline:
                    break
                time.sleep(15)
            _rc, full = self.shell.run(target, f"tail -400 {entry['log']}", timeout=60)
            (run_dir / f"assets_{entry['name']}.log").write_text(full or out, encoding="utf-8")
            entry.update(
                status="fetched" if done is not None else "failed",
                seconds=round(time.monotonic() - float(entry.pop("t0")), 1),
                node=done or {},
            )
            (run_dir / "assets.json").write_text(json.dumps(started, indent=2, default=str), encoding="utf-8")
            if done is None:
                why = "failed" if "FETCH_FAILED" in out else "did not finish in time"
                cause = f" (setup.sh failed meanwhile: {setup_failed.detail[-200:]})" if setup_failed else ""
                raise InfraFault(f"asset transfer {entry['name']} {why}{cause}: {out[-300:]}")
            self._log("assets fetched", asset=entry["name"], **done)

    def _setup(
        self, target: SshTarget, adapter: MinerAdapter, run_dir: Path, *, harness_done: bool = False
    ) -> None:
        if not harness_done:
            self._harness_setup(target, run_dir)
        self._adapter_setup(target, adapter, run_dir)

    def _harness_setup(self, target: SshTarget, run_dir: Path) -> None:
        """The validator's harness venv on the node (ours: a failure is infra)."""
        script = harness_setup_script(self._remote(), sandbox=self.cfg.sandbox)
        _rc, out = self.shell.run(target, script, timeout=HARNESS_SETUP_TIMEOUT_S)
        (run_dir / "setup.log").write_text(out[-20000:], encoding="utf-8")
        if "HARNESS_READY" not in out:
            raise NodeHarnessFault(f"validator harness setup failed on the node: {log_tail(out, 200)}")
        m = re.search(r"^NODE_FFMPEG (\S+)", out, re.MULTILINE)
        if m:  # the recorder encodes on the node: its ffmpeg is part of the measurement (node_info)
            (run_dir / "node_ffmpeg.txt").write_text(m.group(1), encoding="utf-8")

    def _adapter_setup(
        self, target: SshTarget, adapter: MinerAdapter, run_dir: Path, *, timeout_s: int | None = None
    ) -> None:
        """The miner's setup.sh (a failure is first blamed on the node, see `classify_adapter_failures`)."""
        remote = self._remote()
        script = (
            f"cd {remote}/model && export SIM={remote} && "
            f"bash setup.sh > {remote}/out/setup_model.log 2>&1; echo RC=$?"
        )
        limit = timeout_s or adapter.setup_timeout_s
        rc, out = self.shell.run(target, script, timeout=limit)
        _, tail = self.shell.run(target, f"tail -60 {remote}/out/setup_model.log", timeout=60)
        (run_dir / "setup_model.log").write_text(tail, encoding="utf-8")
        if "RC=" not in out:  # killed by the timeout: the log tail is wherever setup.sh happened to be
            detail = f"miner setup.sh {SETUP_TIMEOUT_MARK} ({limit} s): {log_tail(tail)}"
            raise AdapterNodeFailure("setup", detail)
        code = out.rsplit("RC=", 1)[1].split()[0]
        if code != "0":
            raise AdapterNodeFailure("setup", f"miner setup.sh failed: {exit_note(code)}\n{log_tail(tail)}")

    def _serve(self, target: SshTarget, adapter: MinerAdapter, run_dir: Path) -> None:
        if self.cfg.sandbox:
            self._sandbox_serve(target, adapter, run_dir)
            return
        remote, sock = self._remote(), adapter.socket
        script = (
            f"(kill $(cat {remote}/serve.pid) 2>/dev/null; sleep 2) ; cd {remote}/model && rm -f {sock} && "
            f"SIM={remote} LIVECAM_SOCKET_PATH={sock} LIVECAM_SHM_DIR=/dev/shm setsid -f bash -c "
            f"'echo $$ > {remote}/serve.pid; exec bash serve.sh > {remote}/out/serve.log 2>&1 < /dev/null'; "
            "echo started"
        )
        self.shell.run(target, script, timeout=60)
        deadline = time.monotonic() + adapter.warmup_timeout_s
        dead = False
        while time.monotonic() < deadline:
            _rc, out = self.shell.run(
                target,
                f"test -S {sock} && echo SOCK_UP; "
                f"kill -0 $(cat {remote}/serve.pid) 2>/dev/null || echo SERVE_DEAD",
                timeout=60,
            )
            if "SOCK_UP" in out:
                return
            if "SERVE_DEAD" in out:
                dead = True
                break
            time.sleep(15)
        _, tail = self.shell.run(target, f"tail -60 {remote}/out/serve.log", timeout=60)
        (run_dir / "serve_fail.log").write_text(tail, encoding="utf-8")
        why = "serve.sh exited" if dead else f"serve.sh {WARMUP_TIMEOUT_MARK} ({adapter.warmup_timeout_s} s)"
        raise AdapterNodeFailure("serve", f"model socket never appeared: {why}\n{log_tail(tail)}")

    # -- sandbox (livecam.nodes.sandbox_node): miner code only inside containers ---------------------------
    def _socket_args(self, adapter: MinerAdapter) -> str:
        return replay_socket_args() if self.cfg.sandbox else f"--socket {adapter.socket}"

    def _min_free_gb(self, adapter: MinerAdapter) -> float | None:
        """Free space the probe demands on the Docker volume: in sandbox mode the base image and the setup
        layer (pod base) or the adapter's assets and image (image mode); the pod-base workspace may sit on the
        root overlay instead and is checked when the sandbox is prepared."""
        if not self.cfg.sandbox:
            return adapter.min_disk_gb
        if adapter.image is None:
            return self.cfg.sandbox_extra_disk_gb
        return float(adapter.min_disk_gb or 0) + 4.0

    def _sandbox_plan(self, adapter: MinerAdapter, gpu_count: int) -> SandboxPlan:
        plan = SandboxPlan(
            remote=self._remote(),
            gpu_count=gpu_count,
            asset_dests=tuple(dict.fromkeys(s.dest.rstrip("/") for s in adapter.assets)),
            memory_fraction=self.cfg.sandbox_memory_fraction,
            workspace_gb=float(adapter.min_disk_gb or 0) if adapter.image is None else 0.0,
        )
        with self._guard:
            self._sb_plans[adapter.name] = plan
        return plan

    def _sandbox_setup(
        self,
        target: SshTarget,
        adapter: MinerAdapter,
        cand: CandidateSubmission,
        run_dir: Path,
        rec: PodRunRecord,
    ) -> None:
        """Workspace and base image (validator code), the miner's setup.sh in its setup container while the
        mirrored assets stream in, then the model image commit (validator code)."""
        for spec in adapter.assets:
            if not sandbox_dest_allowed(spec.dest):
                raise MinerFault(
                    f"asset {spec.name}: dest {spec.dest} is outside {', '.join(SANDBOX_ASSET_ROOTS)} "
                    "(sandboxed adapters keep their mirrored assets there)"
                )
        plan = self._sandbox_plan(adapter, cand.setup.gpu_count)
        t0 = time.monotonic()
        _rc, out = self.shell.run(target, prepare_script(plan), timeout=900)
        small = parse_marker(out, "SB_TOO_SMALL")
        if small is not None:  # the node, not the miner: another node of the class may have the room
            raise NodeTooSmall(f"node too small for {adapter.name}: {small}")
        if "SB_PREPARED" not in out:
            raise InfraFault(f"sandbox preparation failed on the node: {out[-300:]}")
        rec.sandbox["prepare_s"] = round(time.monotonic() - t0, 1)
        disk = parse_marker(out, "SB_DISK")
        if disk:
            rec.sandbox["disk"] = disk
        started = self._start_assets(target, adapter, run_dir) if adapter.assets else []
        deadline = time.monotonic() + adapter.assets_timeout_s
        streaming = any(e["status"] == "started" for e in started)
        try:
            self._sandbox_base(target, adapter, run_dir, rec)
            limit = adapter.setup_timeout_s + (adapter.assets_timeout_s if streaming else 0)
            self._sandbox_run_setup(target, plan, run_dir, rec, limit)
        except AdapterNodeFailure as exc:
            if streaming:
                soon = time.monotonic() + 30
                self._finish_assets(target, run_dir, started, deadline=soon, setup_failed=exc)
            raise
        if streaming:
            self._finish_assets(target, run_dir, started, deadline=deadline)
        self._weights_inventory(target, plan, run_dir, rec)
        _rc, out = self.shell.run(target, setup_commit_script(plan), timeout=3600)
        committed = parse_marker(out, "SB_COMMITTED")
        if committed is None:
            raise InfraFault(f"committing the model image failed on the node: {out[-300:]}")
        parts = committed.split()
        rec.sandbox["commit_s"] = float(parts[0]) if parts else None
        rec.sandbox["model_image_bytes"] = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else None
        self._log("sandbox model image ready", adapter=adapter.name, **rec.sandbox)

    def _weights_inventory(
        self, target: SshTarget, plan: SandboxPlan, run_dir: Path, rec: PodRunRecord
    ) -> None:
        """Hash the weights the artifact really runs. Evidence only: a failure never stops the run."""
        t0 = time.monotonic()
        try:
            _rc, out = self.shell.run(target, weights_inventory_script(plan), timeout=660)
        except Exception as exc:
            self._log("weights inventory failed", error=f"{type(exc).__name__}: {exc}"[:200])
            return
        rows = parse_weights_inventory(out)
        if rows is None:
            return
        (run_dir / "weights.sha256").write_text("".join(f"{h}  {p}\n" for h, p in rows), encoding="utf-8")
        # paths are left out of the digest: the same weights under other names are the same weights
        digest = hashlib.sha256("\n".join(sorted(h for h, _ in rows)).encode()).hexdigest()
        rec.sandbox["weights_sha256"] = digest if rows else None
        rec.sandbox["weights_files"] = len(rows)
        rec.sandbox["weights_s"] = round(time.monotonic() - t0, 1)

    def _sandbox_base(
        self, target: SshTarget, adapter: MinerAdapter, run_dir: Path, rec: PodRunRecord
    ) -> None:
        """The base image of the miner's containers: the node's root file system (validator) or the
        miner's own image. A verified image tar that does not load is the miner's (2-node rule); a transfer or
        registry problem and a failed import of the node's file system are ours."""
        img = adapter.image
        if img is None:
            script, timeout = pod_base_script(), 1800
        else:
            spec = next((a for a in adapter.assets if a.name == img.asset), None)
            script = image_base_script(
                img,
                asset_dest=spec.dest.rstrip("/") if spec else None,
                asset_name=spec.name if spec else None,
                wait_s=adapter.assets_timeout_s,
            )
            timeout = adapter.assets_timeout_s + 3600
        t0 = time.monotonic()
        _rc, out = self.shell.run(target, script, timeout=timeout)
        (run_dir / "sandbox_base.log").write_text(out[-5000:], encoding="utf-8")
        rec.sandbox["base_s"] = round(time.monotonic() - t0, 1)
        for marker, key in (
            ("SB_BASE_IMPORT_S", "base_import_s"),
            ("SB_IMAGE_WAIT_S", "image_wait_s"),
            ("SB_IMAGE_LOAD_S", "image_load_s"),
        ):
            val = parse_marker(out, marker)
            if val and val.split()[0].isdigit():
                rec.sandbox[key] = int(val.split()[0])
        ok = parse_marker(out, "SB_BASE_OK")
        if ok is not None:
            kind, _, size = ok.partition(" ")
            rec.sandbox["base"] = kind
            rec.sandbox["base_bytes"] = int(size) if size.strip().isdigit() else None
            return
        failed = parse_marker(out, "SB_BASE_FAILED")
        if failed is not None and img is not None:
            raise AdapterNodeFailure("image", f"miner image could not be loaded: {failed}")
        why = parse_marker(out, "SB_BASE_INFRA") or failed or out[-300:]
        raise InfraFault(f"sandbox base image: {why}")

    def _sandbox_run_setup(
        self, target: SshTarget, plan: SandboxPlan, run_dir: Path, rec: PodRunRecord, limit: int
    ) -> None:
        """The miner's setup.sh in its setup container; polled until it exits or `limit` seconds passed."""
        remote = self._remote()
        _rc, out = self.shell.run(target, setup_start_script(plan), timeout=300)
        if "SB_SETUP_STARTED" not in out:
            raise InfraFault(f"the setup container did not start: {out[-300:]}")
        t0 = time.monotonic()
        state = ""
        while True:
            _rc, out = self.shell.run(target, setup_state_script(remote), timeout=120)
            state = parse_marker(out, "SB_SETUP_EXIT=") or ""
            if state or time.monotonic() - t0 > limit:
                break
            touch_heartbeat(Path(self.cfg.heartbeat_path).expanduser())  # a long setup is alive, not stuck
            time.sleep(15)
        rec.sandbox["setup_s"] = round(time.monotonic() - t0, 1)
        if not state:  # still running at the limit: its log so far, then stop it
            self.shell.run(
                target,
                f"timeout 60 docker logs --tail 300 {SETUP_NAME} > {remote}/out/setup_model.log 2>&1\n"
                + stop_containers_script([SETUP_NAME]),
                timeout=180,
            )
        _, tail = self.shell.run(target, f"tail -60 {remote}/out/setup_model.log", timeout=60)
        (run_dir / "setup_model.log").write_text(tail, encoding="utf-8")
        if not state:
            detail = f"miner setup.sh {SETUP_TIMEOUT_MARK} ({limit} s): {log_tail(tail)}"
            raise AdapterNodeFailure("setup", detail)
        if state == "gone":
            raise InfraFault(f"the setup container disappeared on the node: {log_tail(tail)}")
        code = state.split()[0]
        if code != "0":
            raise AdapterNodeFailure("setup", f"miner setup.sh failed: {exit_note(code)}\n{log_tail(tail)}")

    def _sandbox_serve(self, target: SshTarget, adapter: MinerAdapter, run_dir: Path) -> None:
        """(Re)start the model in its serve container and wait for its socket."""
        remote = self._remote()
        with self._guard:
            plan = self._sb_plans.get(adapter.name)
        if plan is None:
            plan = self._sandbox_plan(adapter, adapter.gpu_count)
        _rc, out = self.shell.run(target, serve_start_script(plan), timeout=300)
        if "SB_SERVE_STARTED" not in out:  # docker itself refused (flags, GPUs, daemon): the node's problem
            why = parse_marker(out, "SB_SERVE_START_FAILED") or out[-300:]
            raise InfraFault(f"the model container could not be started: {why}")
        deadline = time.monotonic() + adapter.warmup_timeout_s
        dead: str | None = None
        while time.monotonic() < deadline:
            _rc, out = self.shell.run(target, serve_state_script(), timeout=60)
            if "SOCK_UP" in out:
                return
            dead = parse_marker(out, "SERVE_DEAD")
            if dead is not None:
                break
            touch_heartbeat(Path(self.cfg.heartbeat_path).expanduser())
            time.sleep(15)
        _, tail = self.shell.run(target, f"sleep 2; tail -60 {remote}/out/serve.log", timeout=60)
        (run_dir / "serve_fail.log").write_text(tail, encoding="utf-8")
        why = (
            f"serve.sh exited (exit code, OOM: {dead or '?'}){serve_exit_hint(dead)}"
            if dead is not None
            else f"serve.sh {WARMUP_TIMEOUT_MARK} ({adapter.warmup_timeout_s} s)"
        )
        raise AdapterNodeFailure("serve", f"model socket never appeared: {why}\n{log_tail(tail)}")

    def _replay(self, target: SshTarget, adapter: MinerAdapter, run_dir: Path) -> None:
        remote = self._remote()
        script = (
            f"cd {remote}/code && {remote}/hvenv/bin/python -m livecam.nodes.node_replay "
            f"{self._socket_args(adapter)} --tapes {remote}/tapes --out {remote}/out/replay "
            f"--window-id {self._window_id} --connect-timeout 120"
        )
        rc, out = self.shell.run(target, script, timeout=adapter.replay_timeout_s + 600)
        (run_dir / "replay.log").write_text(out[-20000:], encoding="utf-8")
        if rc == 124:  # a hung harness or node is as likely as a hung model: the 2-node rule decides (A2)
            limit = adapter.replay_timeout_s
            raise AdapterNodeFailure("replay", f"node replay {REPLAY_TIMEOUT_MARK} ({limit} s)")

    def _recover_crashes(
        self,
        target: SshTarget,
        adapter: MinerAdapter,
        cand: CandidateSubmission,
        run_dir: Path,
        rec: PodRunRecord,
    ) -> None:
        """A session the model crashed or hung in (not a protocol violation) is not counted at once (C1),
        and a session our harness failed (fault=infra) is played again (A2).

        w9401: Realita ran 11 clean sessions on a node, then one of its 8 GPUs failed (`CUDA error:
        unspecified launch failure` in the NCCL watchdog) in the 12th; that alone made the miner ineligible
        for the window. Now validator code checks every GPU (nvidia-smi, a GEMM each). A GPU that no longer
        works is the node's fault (`NodeGpuFault`: the node is excluded and the whole run repeats on another
        node, so a miner cannot skip tapes by wedging its GPU). Healthy GPUs: the model is restarted
        (serve.sh) and the crashed tapes are replayed once, at most `crash_replays` per run; that result
        counts. A second crash, crashed tapes beyond the limit, or a model that does not come back, stand as
        the miner's. Harness-failed sessions are replayed once each (no restart); failing again they stay
        infra (not counted).
        """
        remote = self._remote()
        out = self._session_listing(target)
        crashed = crashed_sessions(out)
        ours = harness_failed_sessions(out)[: self.cfg.harness_replays]
        if not crashed and not ours:
            return
        entry: dict[str, Any] = {}
        retry: list[tuple[str, str]] = []
        names = ", ".join(f"{t} ({c})" for t, c in crashed)
        if crashed:
            healthy, why = self._gpu_check(target, cand, run_dir)
            self._log(
                "model crashed; GPU check", hotkey=cand.hotkey, sessions=names, healthy=healthy, reason=why
            )
            if not healthy:
                self._note_node(rec, cand.hotkey, f"GPU failed after the model crashed in {names}: {why}")
                raise NodeGpuFault(f"GPU failed after the model crashed in {names}: {why}")
            retry = crashed[: self.cfg.crash_replays]
            entry.update(
                sessions=[t for t, _ in crashed], codes=[c for _, c in crashed], gpu_check=why,
                replayed=[t for t, _ in retry],
            )  # fmt: skip
        if ours:
            entry["harness_failed"] = [t for t, _ in ours]
        rec.crash_recovery.append(entry)
        if retry:
            try:
                self._serve(target, adapter, run_dir)
            except AdapterNodeFailure as exc:  # healthy GPUs, the model does not come back: the crash stands
                entry["restart"] = f"failed: {exc.detail[-200:]}"
                self._note_node(
                    rec, cand.hotkey, f"model crashed in {names}; GPUs ok; restart failed, crash stands"
                )
                retry = []
        todo = [*retry, *ours]
        if not todo:
            return
        tapes = " ".join(shlex.quote(t) for t, _ in todo)
        moves = " ".join(
            f"rm -rf {remote}/out/replay_crashed/{shlex.quote(t)}; "
            f"mv {remote}/out/replay/{shlex.quote(t)} {remote}/out/replay_crashed/{shlex.quote(t)}; "
            f"mv {remote}/out/replay_retry/{shlex.quote(t)} {remote}/out/replay/{shlex.quote(t)};"
            for t, _ in todo
        )
        script = (
            f"rm -rf {remote}/out/replay_retry; mkdir -p {remote}/out/replay_crashed; "
            f"cd {remote}/code && {remote}/hvenv/bin/python -m livecam.nodes.node_replay "
            f"{self._socket_args(adapter)} --tapes {remote}/tapes --out {remote}/out/replay_retry "
            f"--window-id {self._window_id} --connect-timeout 120 --only {tapes}; {moves} "
            f'for t in {tapes}; do [ -f "{remote}/out/replay/$t/error.txt" ] && echo "RECRASHED $t"; '
            "done; true"
        )
        _rc, out = self.shell.run(target, script, timeout=adapter.replay_timeout_s + 600)
        (run_dir / "replay_retry.log").write_text(out[-20000:], encoding="utf-8")
        again = set(re.findall(r"^RECRASHED (\S+)", out, re.MULTILINE))
        if retry:
            entry["outcome"] = {t: ("crashed again" if t in again else "completed") for t, _ in retry}
        if ours:
            entry["harness_outcome"] = {t: ("failed again" if t in again else "completed") for t, _ in ours}
        done = ", ".join(f"{t}: {'again' if t in again else 'completed'}" for t, _ in todo)
        self._log("failed sessions replayed", hotkey=cand.hotkey, outcome=done)
        what = f"model crashed in {names}; GPUs ok; " if retry else ""
        self._note_node(rec, cand.hotkey, f"{what}replayed ({done})")

    def _gpu_check(
        self, target: SshTarget, cand: CandidateSubmission, run_dir: Path, *, kill_leftovers: bool = False
    ) -> tuple[bool, str]:
        """Validator code only: does every GPU of the node still work (nvidia-smi, a GEMM each)? Out of memory
        in the check is the miner's leftovers, never a broken GPU (`parse_gpu_health`)."""
        script = gpu_health_script(self._remote(), kill_leftovers=kill_leftovers)
        if self.cfg.sandbox and kill_leftovers:
            script = stop_containers_script() + script
        _rc, out = self.shell.run(target, script, timeout=420)
        with (run_dir / "gpu_health.log").open("a", encoding="utf-8") as fh:
            fh.write(out[-20000:] + "\n")
        return parse_gpu_health(out, cand.setup.gpu_count)

    def _session_listing(self, target: SshTarget) -> str:
        """`CRASHED <tape> <error.txt header>` for every failed session of the replay."""
        remote = self._remote()
        listing = (
            f'for d in {remote}/out/replay/*/; do [ -f "$d/error.txt" ] && '
            'printf \'CRASHED %s %s\\n\' "$(basename "$d")" "$(head -1 "$d/error.txt")"; done; true'
        )
        return self.shell.run(target, listing, timeout=120)[1]

    def _canary(
        self,
        target: SshTarget,
        cand: CandidateSubmission,
        run_dir: Path,
        rec: PodRunRecord,
        tapes: Sequence[LoadedTape],
    ) -> None:
        """Can this node record a live session? (A4) The validator's reference artifact replays the first tape
        with our harness right after the harness is installed, before any miner code runs on the node — so
        the result is the node's and ours alone. No socket, a harness fault, or a recording that misses the
        harness frame gates (fps, gaps, black frames, first frame) → `NodeHarnessFault`: another node."""
        if not self.cfg.reference_check:
            return
        names = [t.companion_wav_path.parent.name for t in tapes if t.companion_wav_path is not None]
        if not names:  # the first tape pushed to this node (a replica run pushes only some)
            return
        script = reference_check_script(self._remote(), [names[0]], self._window_id)
        _rc, out = self.shell.run(target, script, timeout=420)
        (run_dir / "canary.log").write_text(out[-20000:], encoding="utf-8")
        res = parse_reference_check(out).get(names[0])
        result = f"{res[0]} {res[1]}".strip() if res else "no result"
        rec.reference = {"canary_tape": names[0], "canary": result}
        self._log("reference canary", hotkey=cand.hotkey, tape=names[0], result=rec.reference["canary"])
        why = ""
        if "REF_NO_SOCKET" in out or res is None:
            why = "the validator's reference artifact did not start on this node"
        elif res[0] == "missing":
            why = f"the validator's reference artifact produced no result on {names[0]}"
        elif res[0] == "gates" and res[1] != "ok":
            why = f"the validator's reference artifact failed {res[1]} on {names[0]}"
        elif res[0] == "fault":
            first = next(
                t for t in tapes if t.companion_wav_path and t.companion_wav_path.parent.name == names[0]
            )
            sound, local = self._tape_sound(first)
            if not sound:  # the tape itself is broken: every node would fail it, so no node is to blame
                raise InfraFault(
                    f"tape {names[0]} is broken: the reference artifact fails it on the validator too "
                    f"({local}); no node excluded"
                )
            why = f"the validator's reference artifact failed on {names[0]}: {res[1]}"
        if why:
            self._note_node(rec, cand.hotkey, f"{why}: the node cannot record a live session")
            raise NodeHarnessFault(f"{why}: the node cannot record a live session")

    def _tape_sound(self, tape: LoadedTape) -> tuple[bool, str]:
        """Does the validator's reference artifact complete `tape` on the validator itself? Cached per tape
        for the window (A4)."""
        key = tape.meta.tape_id
        with self._guard:
            lock = self._ref_locks.setdefault(key, threading.Lock())
        with lock:
            if key not in self._ref_results:
                tape_dir = tape.companion_wav_path.parent if tape.companion_wav_path is not None else None
                if tape_dir is None:
                    self._ref_results[key] = (True, "")
                else:
                    ok, why = self._reference_runner(tape_dir, window_id=self._window_id)
                    self._ref_results[key] = (ok, why)
                    self._log("reference replay on the validator", tape=key, ok=ok, reason=why)
            return self._ref_results[key]

    def _note_node(self, rec: PodRunRecord, hotkey: str, note: str) -> None:
        """Append `note` to this run's entry in the report card's node table (when the node was probed)."""
        if not rec.probe:
            return
        reason = f"{rec.probe.get('reason', '')}; {note}".strip("; ")
        rec.probe["reason"] = reason
        with self._guard:
            for p in reversed(self.probes.get(hotkey, [])):
                if p.get("pod_id") == rec.pod_id:
                    p["reason"] = reason
                    break

    def _multistream(
        self, target: SshTarget, adapter: MinerAdapter, cand: CandidateSubmission, run_dir: Path
    ) -> None:
        remote = self._remote()
        screen = [
            t.companion_wav_path.parent.name for t in self._tapes.get("screen", []) if t.companion_wav_path
        ]
        only = f" --only {' '.join(screen)}" if screen else ""
        script = (
            f"cd {remote}/code && {remote}/hvenv/bin/python -m livecam.nodes.node_replay "
            f"{self._socket_args(adapter)} --tapes {remote}/tapes --out {remote}/out/streams "
            f"--window-id {self._window_id} --streams {cand.n_streams} "
            f"--min-stream-fps {self.cfg.min_stream_fps} --max-overlap {self.cfg.max_stream_overlap}{only}; "
            f"cat {remote}/out/streams/stream_check.json"
        )
        rc, out = self.shell.run(target, script, timeout=adapter.replay_timeout_s + 600)
        try:
            data = json.loads(out[out.index("{") : out.rindex("}") + 1])
            check = StreamCheck(
                declared=cand.n_streams,
                verified=bool(data.get("verified")),
                passed=bool(data.get("passed")),
                per_stream_fps=[float(x) for x in data.get("per_stream_fps", [])],
                overlap_ratio=data.get("overlap_ratio"),
                reason=str(data.get("reason", ""))[:300],
            )
        except (ValueError, TypeError):
            check = StreamCheck(
                declared=cand.n_streams, verified=True, passed=False, reason=f"no stream report (rc={rc})"
            )
        (run_dir / "stream_check.json").write_text(check.model_dump_json(indent=2), encoding="utf-8")
        self._stream_checks[cand.hotkey] = check

    def _fetch(
        self, target: SshTarget, run_dir: Path, tapes: Sequence[LoadedTape], *, replica: bool, hotkey: str
    ) -> None:
        remote = self._remote()
        dst = run_dir / "pod_out" / "replay"
        dst.mkdir(parents=True, exist_ok=True)
        names = [t.companion_wav_path.parent.name for t in tapes if t.companion_wav_path is not None]
        if self.cfg.via_r2:
            base = f"{self._r2_window_prefix()}/results/{_SAFE_NAME.sub('_', hotkey)[:48]}" + (
                "-replica" if replica else ""
            )
            rels = [f"{n}/{f}" for n in names for f in RESULT_FILES]
            urls = {rel: self._presign(f"{base}/{rel}", "PUT") for rel in rels}
            rc, out = self.shell.run(target, node_upload_script(urls, f"{remote}/out/replay"), timeout=3600)
            m = re.search(r"UPLOADED=(\d+)", out)
            pulled = 0
            for rel in rels:
                key = f"{base}/{rel}"
                if not self.store.exists(key):
                    continue
                target_path = dst / rel
                target_path.parent.mkdir(parents=True, exist_ok=True)
                download = getattr(self.store, "download_file", None)
                if callable(download):
                    download(key, target_path)
                else:
                    target_path.write_bytes(self.store.get_bytes(key))
                pulled += 1
            self._log("results via R2", hotkey=hotkey, uploaded=m.group(1) if m else None, pulled=pulled)
            if pulled == 0 and rc != 0:
                raise InfraFault(f"no results could be moved through R2: {out[-300:]}")
        else:
            self.shell.rsync_from(target, f"{remote}/out/replay/", f"{dst}/")
        try:  # logs and GPU samples for the operator (best effort)
            if self.cfg.sandbox:  # bounded tails of the miner's own logs from its workspace
                self.shell.run(target, miner_logs_script(remote), timeout=120)
            self.shell.rsync_from(target, f"{remote}/out/", f"{run_dir / 'pod_out'}/")
        except Exception as exc:
            self._log("log fetch failed", error=str(exc)[:200])

    def close(self) -> None:
        """Nothing stays rented: every run terminates its pod in `finally` (keep_pods is for debugging)."""


def _default_lium() -> LiumClient:
    from livecam.common.config import load_settings

    return LiumClient(load_settings().lium_api_key.get_secret_value())


def default_analyzer(
    portraits_dir: Callable[[], Path | None],
) -> Callable[[Path, LoadedTape], RecordingAnalysisLike | None] | None:
    """`livecam.metrics.recording.analyze_recording` (agent M) bound to the tape — portrait, nonverbal spans
    excluded from lip-sync (`cached_eval.recording_analyzer`); None if the CV stack is missing (gates fail
    closed)."""
    return recording_analyzer(portraits_dir)
