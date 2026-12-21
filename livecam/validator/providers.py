"""Provider-neutral interfaces a full validator plugs its infrastructure into.

The subnet requires MODELS and a hardware class, not vendors. Our implementations:

* GPU nodes for miner evaluation: `NodeProvider` (below); ours is `livecam.nodes.lium.LiumClient`.
* Object storage for tapes, recordings and public bundles: `ObjectStore` / `PresigningStore`
  (`livecam.storage.store`); ours is `R2Store`, which talks to any S3 endpoint via `LIVECAM_S3_ENDPOINT_URL`.
  Contract: S3 API + SigV4 presigned GET/PUT.
* Model endpoints (dialogue, portraits, TTS, judges): `livecam/validator-manifest.json` (model id, precision,
  API style); ours are Venice and ElevenLabs.

`NodeProvider` is the subset of `LiumClient` that the remote evaluator (`livecam.nodes.remote_eval`) and the
pod reaper (`livecam.nodes.reaper`) call. Another GPU cloud (RunPod, Vast, your own racks behind a small API)
needs an adapter with these methods and these semantics:

* `rent_by_spec(spec, dry_run=True)` quotes the cheapest node matching `RentSpec` (GPU model string, count
  1..8, max price per GPU-hour, minimum VRAM/disk/RAM, optional country) without renting; `dry_run=False`
  rents it with `spec.user_public_key` installed for root SSH, names it `spec.pod_name` (always `livecam-*`)
  and arms a **server-side** kill switch after `spec.termination_hours`. Returns a `LiumPod` (id, status, GPU
  type/count, price, country, `raw` with the provider's node/executor id and driver if known). No capacity →
  raise `LiumApiError(409, ...)` (the evaluator then tries the next country / reports capacity, never a miner
  fault).
* `wait_until_running(pod_id, timeout_s=..., poll_interval_s=...)` blocks until the node accepts SSH and
  returns the pod with `ssh_target` (user, host, port) set; raises on a terminal state or timeout (infra
  fault).
* `rent_executor(node_id, pod_name=..., user_public_key=..., template_id=..., termination_hours=...,
  gpu_count=..., expected_price_per_gpu_hour=...)` rents one specific node. Used only to step around a node
  that failed the performance probe: it is called with ids from `quote.raw["alternatives_considered"]`, so an
  adapter whose quotes list no alternatives never receives it (404/409 = taken or repriced).
* `get_pod(pod_id)` / `list_pods()` report status and `raw["created_at"]` (ISO-8601) for the budget reaper.
* `terminate_pod(pod_id)` deletes the node; returns False when it was already gone; must be idempotent.
* `close()` releases the HTTP client.

The node itself must offer: root SSH, Docker with the NVIDIA container runtime (the miner sandbox runs with
`--gpus device=...`, no network, read-only rootfs), the declared GPUs fully visible to `nvidia-smi`, outbound
HTTPS to Hugging Face and to the presigned storage URLs, and enough disk for the miner's weights plus
recordings. The validator benchmarks every node with `livecam.nodes.probe` before any miner code runs, so a
slower provider shows up as infra faults (retried elsewhere), never as lower miner scores.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from livecam.nodes.lium import LiumPod, RentSpec


@runtime_checkable
class NodeProvider(Protocol):
    """GPU node provider used for miner evaluation (Lium is our implementation)."""

    def rent_by_spec(self, spec: RentSpec, *, dry_run: bool = True) -> LiumPod: ...

    def wait_until_running(
        self, pod_id: str, *, timeout_s: float = 300.0, poll_interval_s: float = 5.0
    ) -> LiumPod: ...

    def rent_executor(
        self,
        executor_id: str,
        *,
        pod_name: str,
        user_public_key: str,
        template_id: str,
        termination_hours: int = 1,
        gpu_count: int | None = None,
        expected_price_per_gpu_hour: float | None = None,
        idempotency_key: str | None = None,
    ) -> LiumPod: ...

    def get_pod(self, pod_id: str) -> LiumPod: ...

    def list_pods(self) -> list[LiumPod]: ...

    def terminate_pod(self, pod_id: str) -> bool: ...

    def close(self) -> None: ...


NODE_PROVIDER_METHODS: tuple[str, ...] = (
    "rent_by_spec",
    "rent_executor",
    "wait_until_running",
    "get_pod",
    "list_pods",
    "terminate_pod",
    "close",
)

__all__ = ["NODE_PROVIDER_METHODS", "NodeProvider"]
