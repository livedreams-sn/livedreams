# Infrastructure interfaces: GPU nodes and storage

The subnet requires a hardware class and an S3 API, not a vendor. Lium and Cloudflare R2 are our implementations.

## GPU nodes: `NodeProvider`

Defined in [`livecam/validator/providers.py`](../../livecam/validator/providers.py); our implementation is
`livecam.nodes.lium.LiumClient` (a test checks that it satisfies the protocol). The remote evaluator
(`livecam.nodes.remote_eval`) and the pod reaper (`livecam.nodes.reaper`) only use these methods:

| Method | Must do |
|---|---|
| `rent_by_spec(spec, dry_run=True)` | Quote the cheapest node matching `RentSpec` (GPU model string, count 1..8, max $/GPU-hour, min VRAM / disk / RAM, optional country) without renting. With `dry_run=False`: rent it, install `spec.user_public_key` for root SSH, name it `spec.pod_name` (always `livecam-*`), arm a **server-side** kill switch after `spec.termination_hours`. Return a `LiumPod` (id, status, GPU type / count, price, country, `raw` with the provider's node id and driver if known). No capacity → `LiumApiError(409, …)`. |
| `wait_until_running(pod_id, timeout_s, poll_interval_s)` | Block until the node accepts SSH; return the pod with `ssh_target` (user, host, port). Terminal state or timeout → raise (infra fault). |
| `rent_executor(node_id, …)` | Rent one specific node. Only called with ids from `quote.raw["alternatives_considered"]`, to step around a node that failed the performance probe; an adapter whose quotes list no alternatives never receives it. 404 / 409 = taken or repriced. |
| `get_pod(pod_id)`, `list_pods()` | Status and `raw["created_at"]` (ISO-8601) for the budget reaper. |
| `terminate_pod(pod_id)` | Delete the node; `False` if already gone; idempotent. |
| `close()` | Release the client. |

The node itself must offer:

- root SSH; Docker with the NVIDIA container runtime (the miner sandbox runs with `--gpus device=…`, no network,
  read-only rootfs, no capabilities, seccomp, uid 10001);
- the declared GPUs, fully visible to `nvidia-smi` (the validator verifies model and count);
- outbound HTTPS to Hugging Face (miner weights) and to the presigned storage URLs (tapes in, recordings out);
- disk for the miner's weights plus recordings (`min_disk_gb` of the miner adapter);
- RAM: `min_ram_gb` of the adapter, 48 GB per GPU otherwise. Count what the rented pod may really use (its cgroup limit),
  not what the machine has: Lium gives a pod the share (RAM − reserve) × rented GPUs / all GPUs. The evaluator checks the
  limit on the node before it installs anything.

**Performance class.** Before any miner code runs, the validator benchmarks the node (`livecam.nodes.probe`:
bf16 GEMM, on-device and host↔device bandwidth, NCCL all-reduce / all-to-all on multi-GPU nodes). Every metric must
reach 0.80 × the reference in the manifest (`node_probe.reference`, medians of 13 single-GPU and 14 eight-GPU
RTX 5090 nodes). A slower node is an infrastructure fault, retried on another node. So a slower or oversubscribed
provider costs you retries, never a miner's score — and a provider whose RTX 5090 nodes cannot reach the reference
cannot be used for scoring at all.

**One pod per machine.** The validator never puts two of its own pods on one machine: they compete for disk, network and
PCIe. If every matching machine already runs one, the run waits and is retried. Return the machine id in the quote
(`selected_executor.id`), otherwise this rule cannot work.

**Budget safety.** Every rented node is named `livecam-*`; the reaper (`livecam nodes guard`) terminates this
validator's nodes older than their budget; spending is reserved in a ledger before renting. Keep a low balance on
the provider account used by the validator.

**Another provider needs a code change today.** Lium is the only adapter in this repository and no setting selects
another one. Implement the methods above (an adapter class with the same signatures) and map its errors to
`LiumApiError` status codes (409 capacity, 404 gone). Then pass it in three places: `LiumRemoteEvaluator(...,
lium_factory=...)` in `livecam/scheduler/window_config.py`, the pod reaper (`livecam nodes guard`) and the health check.
Try it against a fake client before you rent real nodes.

## Storage: any S3-compatible service

`livecam.storage.store.R2Store` speaks the S3 API through boto3 with SigV4. Cloudflare R2 is the default endpoint
(`https://<R2_ACCOUNT_ID>.r2.cloudflarestorage.com`); set `LIVECAM_S3_ENDPOINT_URL` (and `LIVECAM_S3_REGION`) for AWS
S3, MinIO, Backblaze B2, Wasabi or anything else. Requirements:

- three buckets: **artifacts** (private: tapes, portraits, recordings), **public** (served over HTTPS without
  auth: window bundles, audit inputs, report cards, leaderboard, bundle links — this is what miners and the signer
  read), **archive** (logs, telemetry);
- presigned GET and PUT URLs (GPU nodes never receive storage credentials);
- separate tokens: the validator's token never needs to be on a GPU node.

## Model endpoints

See [models.md](models.md): any server or provider exposing the listed model with the listed API style.
