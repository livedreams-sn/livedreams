"""Run an adapter on this machine exactly as a validator runs it on a rented node.

A validator never starts your model by hand: `setup.sh` runs in a setup container, the container is
committed, `serve.sh` runs in a hardened one (uid 10001, no network, no capabilities), and the harness plays
the tapes over the exchanged socket. `LocalSandboxEvaluator` is the validator's own evaluator
(`LiumRemoteEvaluator`) with two things replaced: no node is rented, and the node's shell is this machine's.
Every script, limit and timeout is the validator's.

It needs root, Docker with the NVIDIA runtime and a Linux GPU machine. The reference environment is a rented
Lium pod with Docker enabled: validators use that pod's own file system as the base image of your containers.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from livecam.miner.adapter_repo import AdapterError, files_not_fetched, lint_adapter, read_local_adapter
from livecam.nodes.ledger import SpendLedger
from livecam.nodes.lium import SshTarget
from livecam.nodes.remote_eval import (
    AdapterNodeFailure,
    LiumRemoteEvaluator,
    MinerAdapter,
    PodRunRecord,
    RemoteEvalConfig,
)
from livecam.nodes.sandbox_node import (
    BASE_POD,
    BASE_TAG,
    MODEL_TAG,
    SB_ROOT,
    SB_WS_ALT,
    stop_containers_script,
)
from livecam.scheduler.faults import InfraFault, MinerFault
from livecam.scoring.inputs import RecordingAnalysisLike
from livecam.storage.store import LocalFSStore

if TYPE_CHECKING:
    from livecam.scheduler.orchestrator import CandidateSubmission
    from livecam.tapes.demo_builder import LoadedTape

LOCAL = SshTarget(user="root", host="localhost")
# Marks the remote root as created by this tool: a directory without it is never touched.
MARKER = ".arena-lite-sandbox"


class LocalShell:
    """`NodeShell` on this machine: the validator's node scripts run in a local bash."""

    def run(self, target: SshTarget, script: str, *, timeout: int) -> tuple[int, str]:
        del target
        try:
            p = subprocess.run(["bash", "-s"], input=script, text=True, capture_output=True, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            return 124, f"timeout after {timeout}s: {exc}"
        return p.returncode, p.stdout + ("\n[stderr]\n" + p.stderr if p.stderr.strip() else "")

    def put(self, target: SshTarget, local: Path, remote: str) -> None:
        del target
        Path(remote).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local, remote)

    def rsync_to(self, target: SshTarget, src: str, dst: str) -> None:
        del target
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(src, dst)

    def rsync_from(self, target: SshTarget, src: str, dst: str) -> None:
        del target
        shutil.copytree(src, dst, dirs_exist_ok=True)


def machine_problems(*, needs_base_image: bool) -> list[str]:
    """Why the sandbox cannot run here (empty = it can)."""
    if platform.system() != "Linux":
        return ["the sandbox needs a Linux GPU machine (rent one RTX 5090 on Lium with Docker enabled)"]
    out: list[str] = []
    if os.geteuid() != 0:
        out.append("run it as root (sudo): the node scripts create containers and hand over files")
    if shutil.which("docker") is None:
        out.append("docker not found (on Lium: rent the pod with Docker enabled)")
    if shutil.which("nvidia-smi") is None:
        out.append("nvidia-smi not found: the sandbox passes the declared GPUs to the containers")
    if needs_base_image and not Path("/.dockerenv").exists():
        out.append(
            "this is not a rented pod. Validators use the pod's own file system as the base image, and here "
            "that would copy your whole disk: pass --base-image <ref>, or declare `image` in model.json"
        )
    return out


def stage_adapter(src: Path, dst: Path) -> tuple[Path, list[str]]:
    """Copy only the files a validator fetches into `dst`; returns it and the files left out."""
    files = read_local_adapter(src)
    problems = lint_adapter(files)
    if problems:
        raise AdapterError("; ".join(problems))
    shutil.rmtree(dst, ignore_errors=True)
    for rel, data in files.items():
        path = dst / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return dst, files_not_fetched(src)


class LocalSandboxEvaluator(LiumRemoteEvaluator):
    """The validator's evaluator with this machine as the node (see the module doc)."""

    def __init__(
        self,
        *,
        adapter: MinerAdapter,
        hotkey: str,
        work_dir: Path,
        remote_root: str = "/root/sim",
        base_image: str | None = None,
        any_gpu: bool = False,
        reuse_workspace: bool = False,
        shell: LocalShell | None = None,
        analyzer: Callable[[Path, LoadedTape], RecordingAnalysisLike | None] | None = None,
        say: Callable[[str], None] = print,
    ) -> None:
        state = work_dir / "sandbox_state"
        state.mkdir(parents=True, exist_ok=True)
        config = RemoteEvalConfig(
            remote_root=remote_root,
            via_r2=False,
            sandbox=True,
            ledger_path=str(state / "spend.sqlite"),
            heartbeat_path=str(state / "heartbeat"),
            latch_path=str(state / "latch"),
            artifact_failures_path=str(state / "artifact_failures.json"),
        )
        config.node_probe.enabled = False
        config.node_probe.slow_nodes_path = str(state / "slow_nodes.json")
        super().__init__(
            adapters={hotkey: adapter},
            config=config,
            private_store=LocalFSStore(state / "store"),  # no mirror: setup.sh downloads its own weights
            run_root=work_dir / "runs",
            shell=shell or LocalShell(),
            ledger=SpendLedger(state / "spend.sqlite", daily_cap_usd=0.0),
            analyzer=analyzer,
        )
        self._base_image = base_image
        self._any_gpu = any_gpu
        self._reuse = reuse_workspace
        self._say = say

    def _fresh_node(self) -> None:
        """A rented node is empty; make this machine look the same (only directories this tool created)."""
        root = Path(self.cfg.remote_root)
        if root.exists() and any(root.iterdir()) and not (root / MARKER).is_file():
            raise InfraFault(f"{root} exists and was not created by arena-lite: move it away first")
        root.mkdir(parents=True, exist_ok=True)
        (root / MARKER).touch()
        for name in ("tapes", "portraits", "out", "code"):
            shutil.rmtree(root / name, ignore_errors=True)
        if not self._reuse:
            script = (
                f"{stop_containers_script()}rm -rf {SB_ROOT} {SB_WS_ALT}; "
                f"docker rmi -f {MODEL_TAG} {BASE_TAG} >/dev/null 2>&1; true"
            )
            self.shell.run(LOCAL, script, timeout=900)

    def _run_pod(
        self,
        cand: CandidateSubmission,
        run_dir: Path,
        rec: PodRunRecord,
        *,
        replica: bool,
        only: Sequence[LoadedTape] | None,
    ) -> None:
        """`LiumRemoteEvaluator._run_pod` from the moment the node answers, step for step."""
        adapter = self.adapters[cand.hotkey]
        run_dir.mkdir(parents=True, exist_ok=True)
        rec.host = rec.pod_id = "local"
        tapes = list(only) if only is not None else self._all_tapes()
        t0 = time.monotonic()

        def step(name: str, text: str) -> None:
            rec.steps[name] = round(time.monotonic() - t0, 1)
            self._say(f"[{rec.steps[name]:7.1f} s] {text}")

        self._fresh_node()
        try:
            rec.driver_version = self._verify_hardware(LOCAL, cand.setup, run_dir, rec)
        except InfraFault as exc:
            if not self._any_gpu:
                raise
            self._say(f"warning: {exc} (--any-gpu: timing here says nothing about the declared setup)")
        self._push(LOCAL, adapter, run_dir, tapes, replica=replica, hotkey=cand.hotkey)
        self._harness_setup(LOCAL, run_dir)
        step("push_s", "harness ready; checking that this machine can record a live session")
        self._canary(LOCAL, cand, run_dir, rec, tapes)
        if self._base_image and adapter.image is None:
            pull = f"docker pull -q {self._base_image} && docker tag {self._base_image} {BASE_POD}"
            rc, out = self.shell.run(LOCAL, pull, timeout=5400)
            if rc != 0:
                raise InfraFault(f"cannot pull the base image {self._base_image}: {out[-300:]}")
        step("canary_s", "running setup.sh in the setup container (root inside, network on)")
        try:
            self._sandbox_setup(LOCAL, adapter, cand, run_dir, rec)
            step("setup_s", "running serve.sh in the serve container (uid 10001, no network)")
            self._serve(LOCAL, adapter, run_dir)
            step("serve_s", f"model socket is up; playing {len(tapes)} tape(s)")
            self._replay(LOCAL, adapter, run_dir)
            self._recover_crashes(LOCAL, adapter, cand, run_dir, rec)
            if cand.n_streams > 1 and not replica:
                self._multistream(LOCAL, adapter, cand, run_dir)
            self._fetch(LOCAL, run_dir, tapes, replica=replica, hotkey=cand.hotkey)
            step("replay_s", "replay finished; analysing the recordings")
        finally:
            self.shell.run(LOCAL, stop_containers_script(), timeout=180)

    def _adapter_fault(
        self, hotkey: str, rec: PodRunRecord, run_dir: Path, exc: AdapterNodeFailure
    ) -> MinerFault | InfraFault:
        """A validator needs the same failure on two nodes before it counts; here one is enough."""
        log = {"setup": "setup_model.log", "serve": "serve_fail.log"}.get(exc.stage, "replay.log")
        return MinerFault(f"{exc} (log: {run_dir / log})")
