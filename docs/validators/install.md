# Installing a full validator

Two ways, same pinned dependencies (`uv.lock`):

- **VPS with systemd** (`deploy/install.sh` + `deploy/bootstrap.sh`): the setup the subnet team runs and tests.
- **Container images** (`deploy/docker/Dockerfile`, targets `full` and `follower`): the same environment as an
  image, for operators who prefer Docker.

For the follower mode see [follower.md](follower.md).

## 0. Prerequisites

- A server: Ubuntu 24.04+ (4 vCPU, 16 GB RAM, ~200 GB disk, no GPU), root SSH by key from your machine.
- A hotkey registered on netuid 136 with a validator permit ([registration.md](registration.md)). Keep the hotkey off the server: create an ops key and
  give it a `Validate` proxy from the validator hotkey (weights + commitments, nothing that moves funds).
- Model access for every role in `livecam validator manifest` — your own servers, any provider serving the same
  models, or ours (Venice + ElevenLabs). ElevenLabs is the only source of the TTS model.
- An S3-compatible store with three buckets (artifacts private, public served over HTTPS, archive).
- A GPU provider that implements the [`NodeProvider`](node-providers.md) contract (ours: Lium) with a low balance.

## 1. Configure

```bash
git clone https://github.com/livedreams-sn/livedreams.git && cd livedreams
cp deploy/env/full.env.example .env && chmod 600 .env     # fill in; never commit it
uv sync --frozen --extra metrics --extra obs --extra iqa   # local check only
.venv/bin/livecam validator manifest --check --env         # models in sync with the code, which variables are set
```

Point any role at your own endpoint with its override variables (`LIVECAM_<ROLE>_BASE_URL`, `…_MODEL`,
`…_API_KEY`; full list in the manifest's `override_env` and in `.env` comments). For storage other than Cloudflare
R2 set `LIVECAM_S3_ENDPOINT_URL`.

## 2. Install on the server

```bash
deploy/install.sh --host <server-ip> --env .env
```

This syncs the code to `/opt/livecam-validator`, installs `.env` (mode 600, owner `livecam`), and runs
`deploy/bootstrap.sh` on the server (idempotent): apt packages (ffmpeg, rsync, GL libs), uv + Python 3.12 venv,
CPU torch 2.9 + pyiqa, exactly one OpenCV build (`opencv-contrib-python-headless`), the CV model files
(SHA-256-checked), the service user's SSH key for GPU nodes, systemd units, logrotate, `livecam-status`.
Re-run it for updates; `--code-only` for a quick code sync; `--ref <git-ref> --app <dir>` for a second slot.

Layout on the server:

| Path | What |
|---|---|
| `/opt/livecam-validator` | code + `.venv` + `.env` (600) |
| `/var/lib/livecam-validator` | data: runs, judge cache, CV assets, state, the service user's SSH key |
| `/var/log/livecam-validator` | logs (logrotate: daily, 14 days) |

## 3. Run windows and anchor them

```bash
livecam-run .venv/bin/livecam window run --config <window-config.json>     # one evaluation window
systemctl start livecam-anchor@<window-id>          # dry run: re-verifies the bundle, prints the commitment
# after checking the output, in .env:  LIVECAM_ANCHOR_FLAGS=--proxy-for <validator hotkey> --execute
livecam-run .venv/bin/livecam weights set --bundle-dir <dir> --proxy-for <validator hotkey>   # dry run first
```

Every chain write is a dry run until `--execute`. Weights are never zeroed or burned because of your own failure:
without a verified window decision the last on-chain vector is re-submitted.

`livecam-status` shows units, timers, health checks and recent errors. `livecam-guard.timer` terminates this
validator's GPU nodes older than their budget every 10 minutes.

## 4. Container images

```bash
docker build -f deploy/docker/Dockerfile --target full -t livecam-validator:full .
docker run --rm --env-file .env -v livecam-state:/var/lib/livecam livecam-validator:full validator manifest --check
docker run --rm --env-file .env -v livecam-state:/var/lib/livecam livecam-validator:full window run --config /var/lib/livecam/window.json
```

The `full` image contains ffmpeg, the CV model files (checked against their pinned hashes at build time) and runs
`livecam validator manifest --check` during the build. The GPU nodes are rented through the provider API, so the
validator container itself needs no GPU; mount an SSH key for the nodes at `/var/lib/livecam/.ssh/`.

## Pinned versions

- `uv.lock`: every Python dependency (bittensor 11.3.14, CPU torch 2.9.1 from the PyTorch CPU index, pyiqa 0.1.17,
  mediapipe, OpenCV 5.1.0.95 …). Install with `uv sync --frozen`.
- `livecam/validator-manifest.json`: models, versions, precisions, CV weight hashes, policy hash, node-probe
  reference.
- Container base: `python:3.12-slim-bookworm`, uv 0.9.
