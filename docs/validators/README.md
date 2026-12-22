# Validating LiveCam (SN136)

Anyone can validate SN136 on the same terms as the subnet team. This folder is the operator guide.

**The requirement is the models, not the providers.** A validator must run the models listed in
[`livecam/validator-manifest.json`](../../livecam/validator-manifest.json) with the listed versions, precision and
parameters, the SHA-256-pinned CV weights, and the published scoring policy. Where they run is your choice. Our
setup (Venice for the LLM / image / judge models, ElevenLabs for speech, Lium for GPU nodes, Cloudflare R2 for
storage) is one implementation. You can self-host every open model, use any provider that serves the same model,
and use any S3-compatible store. GPU nodes come from Lium today; another GPU cloud needs a small adapter in the code
([node-providers.md](node-providers.md)).

```bash
# in the repository folder, after `uv sync --frozen` (or: source .venv/bin/activate)
livecam validator manifest            # every model, its precision, open/closed, the API style it needs
livecam validator manifest --check    # the manifest matches what this code version actually uses
livecam validator manifest --env      # which key / endpoint variables are set (never prints values)
```

| Document | What |
|---|---|
| [models.md](models.md) | Each model: role, version, precision, API style, how to self-host it, its env variables |
| [registration.md](registration.md) | Chain steps: keys, registration, stake for the permit, the ops key |
| [install.md](install.md) | Step-by-step install of a full validator (`deploy/`, your host, your `.env`) and the container images |
| [follower.md](follower.md) | Follower (auditor) mode: CPU-only, no API keys; how the primary anchors bundles on chain |
| [node-providers.md](node-providers.md) | The GPU-node interface (`NodeProvider`) and the storage contract, for providers other than ours |
| [chain-loop.md](chain-loop.md) | The window loop on the evaluation server and the signer on another host |
| [consensus.md](consensus.md) | How several validators agree, what a disagreement costs, which mode to start with |

## Two modes

**Start as a follower.** It is cheap, it checks every published decision, and its weights agree with the consensus.
Run a full validator next to it when you want to measure miners yourself ([consensus.md](consensus.md#which-mode-to-run)).

| | Full validator | Follower (auditor) |
|---|---|---|
| What it does | Generates its own secret tapes, rents the GPU setup each miner declares, runs the miner's model in a sandbox, analyses the recordings, judges them, scores, publishes the window bundle, sets weights | Downloads the primary's published window bundle, checks its SHA-256 against the primary's on-chain commitment and the hash chain, recomputes every gate, score, the crown and the payout on CPU, sets its own weights from the recomputation |
| Models | All of the manifest (LLM, image, TTS, three judges, CV models) | None (the recomputation uses the published judge verdicts and CV measurements) |
| Hardware | 4 vCPU / 16 GB RAM / 200 GB disk host, no GPU; GPU nodes rented per candidate | 1 vCPU / 1 GB RAM / 10 GB disk |
| Keys | model endpoints (or your own servers), S3 storage, GPU provider, a validator hotkey | a validator hotkey only |
| Running cost | $40 to $1,000+ per month plus the host, see [below](#what-it-costs) | only a small VPS |
| Stake for the permit | stake weight of 1000 or more, about 9 TAO at the price of 2026-12-22 ([registration.md](registration.md)) | the same |
| Failure rule | Our failure (provider down, judge error, storage error) never burns or zeroes weights: the last on-chain vector is re-submitted | Any missing commitment, hash / chain / recompute mismatch or unknown policy: re-submit the follower's own last vector (never zero, never copy the primary's row) |

## Hardware

- **Miner evaluation.** The validator rents exactly the setup a miner declares (GPU model × count, 1..8) and runs the
  miner's artifact there. The reference class is **NVIDIA RTX 5090 (32 GB) × N**. Before any miner code runs, every
  rented node is benchmarked (`livecam.nodes.probe`, reference in the manifest: bf16 GEMM TFLOPS, on-device and
  host↔device bandwidth, NCCL all-reduce / all-to-all on 8×). A node below 0.80 × the reference is an
  infrastructure fault and is retried on another node; it never lowers a miner's score.
- **Validator host (full).** 4 vCPU, 16 GB RAM, ~200 GB disk, Ubuntu 24.04+, Docker optional. One analysis process
  needs 2.6 GB RAM and 20 to 110 s per one-minute recording, depending on the CPU. A window stores about 1.2 GB on the
  host (the last 14 windows are kept) and about 1 GB in your bucket.
- **Self-hosted judge tier 1 (optional).** `Qwen/Qwen4-35B-A3B-FP8`: 1× RTX PRO 6000 96 GB or 1× H100 80 GB (or 2×
  RTX 5090 with tensor parallel 2).
- **Follower and signer.** Any small VPS: 1 vCPU, 1 GB RAM.

## What it costs

Measured on our own windows and priced with the public price lists of 2026-12-22 (RTX 5090 median $0.60/h on Lium,
Venice, ElevenLabs API). One window per day, 30 per month; your VPS comes on top.

| Per window | Quiet: only the king, 1 GPU | Usual: king + 8 challengers, 1–2 GPUs each | Heavy: king + 8 challengers, 8 GPUs each |
|---|---|---|---|
| GPU nodes (12–40 min per candidate; $0.25 each on 1–2 GPUs, $3.60 on 8) | $0.25 | $2.25 | $32 |
| Tapes: 12 portraits, ~7,000 characters of speech, 12 dialogue calls | $0.80 | $0.80 | $0.80 |
| Judges ($0.015 per session, 10 to 108 sessions) | $0.15 | $0.40 | $1.60 |
| **Per month** | **≈ $36** | **≈ $105** | **≈ $1,030** |

`livecam window auto --daily-cap-usd` (default 60) stops renting nodes above the cap. So the worst case is about
$1,900 per month. A follower or a signer costs only its VPS. Self-hosting judge tier 1 does not save money at this
volume: the hosted model costs a few cents per window.

The stake is not a running cost, but for most newcomers it is the largest sum: 1000 alpha cost about 9 TAO (≈ $1,500 on
2026-12-22) plus slippage. You can unstake it later at the price of that day.

## Keys and endpoints (environment variables)

Every model has a key variable and base-URL / model overrides (the manifest's `override_env`), so a validator can point
any role at its own server. Templates: [`deploy/env/full.env.example`](../../deploy/env/full.env.example),
[`deploy/env/follower.env.example`](../../deploy/env/follower.env.example),
[`deploy/env/signer.env.example`](../../deploy/env/signer.env.example).

The overrides are read from the process environment. The systemd units, `livecam-run` and Docker's `env_file` pass
your `.env` on; in your own shell run `set -a; . ./.env; set +a` first, or an override in `.env` is ignored.

| Role | Model | Key today | Endpoint override |
|---|---|---|---|
| tape dialogue LLM | `deepseek-v4-1-flash` (open, FP8) | `VENICE_API_KEY` | `LIVECAM_DIALOGUE_BASE_URL`, `LIVECAM_DIALOGUE_MODEL`, `LIVECAM_DIALOGUE_API_KEY` |
| persona portraits | `qwen-image-3` (open weights unverified) | `VENICE_API_KEY` | `LIVECAM_PORTRAIT_BASE_URL`, `LIVECAM_PORTRAIT_MODEL`, `LIVECAM_PORTRAIT_API_KEY` |
| TTS | `eleven_v4_turbo` (**closed, ElevenLabs only**) | `ELEVENLABS_API_KEY` | `LIVECAM_TTS_BASE_URL` |
| judge tier 1 | `qwen-4-35b-a3b` (open, FP8) | `VENICE_API_KEY` (+ `OPENROUTER_API_KEY` fallback) | `LIVECAM_JUDGE_TIER1_BASE_URL`, `…_MODEL`, `…_API_KEY` |
| judge tier 2 | `gemini-3-5-flash-lite` (**closed**, several resellers) | `VENICE_API_KEY` (+ `OPENROUTER_API_KEY` second route) | `LIVECAM_JUDGE_TIER2_BASE_URL`, `…_MODEL`, `…_API_KEY` |
| judge tie-break | `nvidia-nemotron-3-5-super-vl-120b-a12b` (**open weights**, NVFP4; self-hostable) | `VENICE_API_KEY` (+ `OPENROUTER_API_KEY` fallback) | `LIVECAM_JUDGE_TIEBREAK_BASE_URL`, `…_MODEL`, `…_API_KEY` |
| storage | any S3-compatible service | `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY` | `LIVECAM_S3_ENDPOINT_URL`, `LIVECAM_S3_REGION` (else `R2_ACCOUNT_ID`) |
| GPU nodes | Lium (another provider: an adapter in the code) | `LIUM_API_KEY` | — |
| chain | any subtensor endpoint | — | `BT_CHAIN_ENDPOINT` / `LIVECAM_NETWORK` |
| weights | your validator hotkey (or a `Weights` / `Validate` proxy key) | `BT_WALLET`, `BT_WALLET_HOTKEY`, `BT_WALLET_PATH` | — |

Never put a coldkey on a validator server. Weights and the bundle commitment are hotkey operations and both work
through a `Validate` proxy (ops key), so the validator hotkey itself can stay off the server.

## Quick start

```bash
# follower (auditor), Docker (copy the hotkey first: follower.md)
cp deploy/env/follower.env.example deploy/docker/follower.env      # fill in, chmod 600
docker compose -f deploy/docker/compose.follower.yml up -d --build  # dry run until LIVECAM_FOLLOW_EXECUTE=1

# follower, systemd on your VPS
deploy/install.sh --host <ip> --mode follower --env follower.env

# full validator on your VPS, and its signer on another one
deploy/install.sh --host <ip> --env .env
deploy/install.sh --host <signer-ip> --mode signer --env signer.env
```

Details: [install.md](install.md), [follower.md](follower.md).
