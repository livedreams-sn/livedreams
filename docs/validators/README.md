# Validating LiveCam (SN136)

Anyone can validate SN136 on the same terms as the subnet team. This folder is the operator guide.

**The requirement is the models, not the providers.** A validator must run the models listed in
[`livecam/validator-manifest.json`](../../livecam/validator-manifest.json) with the listed versions, precision and
parameters, the SHA-256-pinned CV weights, and the published scoring policy. Where they run is your choice. Our
setup (Venice for the LLM / image / judge models, ElevenLabs for speech, Lium for GPU nodes, Cloudflare R2 for
storage) is one implementation. You can self-host every open model, use any provider that serves the same model,
and use any S3-compatible store and any GPU cloud that meets the hardware class.

```bash
livecam validator manifest            # every model, its precision, open/closed, the API style it needs
livecam validator manifest --check    # the manifest matches what this code version actually uses
livecam validator manifest --env      # which key / endpoint variables are set (never prints values)
```

| Document | What |
|---|---|
| [models.md](models.md) | Each model: role, version, precision, API style, how to self-host it, its env variables |
| [install.md](install.md) | Step-by-step install of a full validator (`deploy/`, your host, your `.env`) and the container images |
| [follower.md](follower.md) | Follower (auditor) mode: CPU-only, no API keys; how the primary anchors bundles on chain |
| [node-providers.md](node-providers.md) | The GPU-node interface (`NodeProvider`) and the storage contract, for providers other than ours |
| [consensus.md](consensus.md) | How several validators agree: secret tapes, Yuma, why models / precision / policy are pinned |
| [README-ru.md](README-ru.md) | Summary in Russian |

## Two modes

| | Full validator | Follower (auditor) |
|---|---|---|
| What it does | Generates its own secret tapes, rents the GPU setup each miner declares, runs the miner's sealed model in a sandbox, analyses the recordings, judges them, scores, publishes the window bundle, sets weights | Downloads the primary's published window bundle, checks its SHA-256 against the primary's on-chain commitment and the hash chain, recomputes every gate, score, the crown and the payout on CPU, sets its own weights from the recomputation |
| Models | All of the manifest (LLM, image, TTS, three judges, CV models) | None (the recomputation uses the published judge verdicts and CV measurements) |
| Hardware | 4 vCPU / 16 GB RAM / 200 GB disk host, no GPU; GPU nodes rented per candidate (RTX 5090 ×N class); optional 1× RTX 5090 analysis worker | 1 vCPU / 1–2 GB RAM / 10 GB disk |
| Keys | model endpoints (or your own servers), S3 storage, GPU provider, a validator hotkey | a validator hotkey only |
| Cost | ≈ $10 per 10-candidate window on rented RTX 5090 nodes (≈ $2 with warm nodes) + judge ≈ $0.08–0.15 per window + TTS a few cents per window | ≈ $5 / month VPS |
| Failure rule | Our failure (provider down, judge error, storage error) never burns or zeroes weights: the last on-chain vector is re-submitted | Any missing commitment, hash / chain / recompute mismatch or unknown policy: re-submit the follower's own last vector (never zero, never copy the primary's row) |

## Hardware

- **Miner evaluation.** The validator rents exactly the setup a miner declares (GPU model × count, 1..8) and runs the
  miner's artifact there. The reference class is **NVIDIA RTX 5090 (32 GB) × N**. Before any miner code runs, every
  rented node is benchmarked (`livecam.nodes.probe`, reference in the manifest: bf16 GEMM TFLOPS, on-device and
  host↔device bandwidth, NCCL all-reduce / all-to-all on 8×). A node below 0.80 × the reference is an
  infrastructure fault and is retried on another node; it never lowers a miner's score.
- **Validator host (full).** 4 vCPU, 16 GB RAM, ~200 GB disk, Ubuntu 24.04+, Docker optional. CPU-only CV analysis
  manages ~45–60 recordings/h (a 110-recording window ≈ 2 h). An optional 1× RTX 5090 + 32 vCPU analysis worker
  does ~330 recordings/h (≈ 20–25 min per window).
- **Self-hosted judge tier 1 (optional).** `Qwen/Qwen4-35B-A3B-FP8`: 1× RTX PRO 6000 96 GB or 1× H100 80 GB (or 2×
  RTX 5090 with tensor parallel 2).
- **Follower.** Any small VPS: 1 vCPU, 1–2 GB RAM.

## Keys and endpoints (environment variables)

Every model has a key variable and (proposed, see the manifest's `override_env`) base-URL / model overrides, so a
validator can point any role at its own server. Templates: [`deploy/env/full.env.example`](../../deploy/env/full.env.example),
[`deploy/env/follower.env.example`](../../deploy/env/follower.env.example).

| Role | Model | Key today | Endpoint override |
|---|---|---|---|
| tape dialogue LLM | `deepseek-v4-1-flash` (open, FP8) | `VENICE_API_KEY` | `LIVECAM_DIALOGUE_BASE_URL`, `LIVECAM_DIALOGUE_MODEL`, `LIVECAM_DIALOGUE_API_KEY` |
| persona portraits | `qwen-image-3` (open weights unverified) | `VENICE_API_KEY` | `LIVECAM_PORTRAIT_BASE_URL`, `LIVECAM_PORTRAIT_MODEL`, `LIVECAM_PORTRAIT_API_KEY` |
| TTS | `eleven_v4_turbo` (**closed, ElevenLabs only**) | `ELEVENLABS_API_KEY` | `LIVECAM_TTS_BASE_URL` |
| judge tier 1 | `qwen-4-35b-a3b` (open, FP8) | `VENICE_API_KEY` (+ `OPENROUTER_API_KEY` fallback) | `LIVECAM_JUDGE_TIER1_BASE_URL`, `…_MODEL`, `…_API_KEY` |
| judge tier 2 | `gemini-3-5-flash-lite` (**closed**, several resellers) | `VENICE_API_KEY` (+ `OPENROUTER_API_KEY` second route) | `LIVECAM_JUDGE_TIER2_BASE_URL`, `…_MODEL`, `…_API_KEY` |
| judge tie-break | `nvidia-nemotron-3-5-super-vl-120b-a12b` (**open weights**, NVFP4; self-hostable) | `VENICE_API_KEY` (+ `OPENROUTER_API_KEY` fallback) | `LIVECAM_JUDGE_TIEBREAK_BASE_URL`, `…_MODEL`, `…_API_KEY` |
| storage | any S3-compatible service | `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY` | `LIVECAM_S3_ENDPOINT_URL`, `LIVECAM_S3_REGION` (else `R2_ACCOUNT_ID`) |
| GPU nodes | any provider implementing `NodeProvider` | `LIUM_API_KEY` (our adapter) | — |
| chain | any subtensor endpoint | — | `BT_CHAIN_ENDPOINT` / `LIVECAM_NETWORK` |
| weights | your validator hotkey (or a `Weights` / `Validate` proxy key) | `BT_WALLET`, `BT_WALLET_HOTKEY`, `BT_WALLET_PATH` | — |

Never put a coldkey on a validator server. Weights and the bundle commitment are hotkey operations and both work
through a `Validate` proxy (ops key), so the validator hotkey itself can stay off the server.

## Quick start

```bash
# follower (auditor), Docker
cp deploy/env/follower.env.example deploy/docker/follower.env      # fill in, chmod 600
docker compose -f deploy/docker/compose.follower.yml up -d --build  # dry run until LIVECAM_FOLLOW_EXECUTE=1

# follower, systemd on your VPS
deploy/install.sh --host <ip> --mode follower --env follower.env

# full validator on your VPS
deploy/install.sh --host <ip> --env .env
```

Details: [install.md](install.md), [follower.md](follower.md).
