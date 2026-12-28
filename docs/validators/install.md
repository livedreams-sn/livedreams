# Installing a full validator

Two ways, same pinned dependencies (`uv.lock`):

- **VPS with systemd** (`deploy/install.sh` + `deploy/bootstrap.sh`): the setup the subnet team runs and tests.
- **Container image** (`deploy/docker/`): the same environment as an image, for operators who prefer Docker.

## 0. Prerequisites

- A server: Ubuntu 24.04+ (4 vCPU, 16 GB RAM, ~200 GB disk, no GPU), root SSH by key from your machine.
- A hotkey registered on netuid 136 with a validator permit ([registration.md](registration.md)). The hotkey stays
  off this server: the signer host holds an ops key with a `Validate` proxy (weights and commitments, nothing that
  moves funds).
- Model access for every role in `livecam validator manifest` — your own servers, any provider serving the same
  models, or ours (Venice + ElevenLabs). ElevenLabs is the only source of the TTS model.
- An S3-compatible store with three buckets (artifacts private, public served over HTTPS, archive).
- A GPU provider that implements the [`NodeProvider`](node-providers.md) contract (ours: Lium) with a low balance.

## 1. Configure

```bash
git clone https://github.com/livedreams-sn/livedreams.git && cd livedreams
cp deploy/env/full.env.example .env && chmod 600 .env     # fill in; never commit it
uv sync --frozen --extra metrics --extra obs --extra iqa   # local check only
( set -a; . ./.env; set +a; .venv/bin/livecam validator manifest --check --env )   # models in sync, which variables are set
```

`LIVECAM_PRIMARY_HOTKEY` is your own validator hotkey (public SS58): the window loop does not start without it.
`LIVECAM_OWNER_HOTKEYS` lists hotkeys that are never evaluated as miners (yours and the subnet owner's), separated by
commas. Point any role at your own endpoint with its override variables ([models.md](models.md)); for storage other
than Cloudflare R2 set `LIVECAM_S3_ENDPOINT_URL` and leave `R2_ACCOUNT_ID` empty.

**Use a separate GPU-provider account for each validator.** When a window pass stops, it terminates every
`livecam-eval*` node of the account. Two validators on one account would stop each other's nodes.

## 2. Install on the server

```bash
deploy/install.sh --host <server-ip> --env .env
```

This syncs the code to `/opt/livecam-validator`, installs `.env` (mode 600, owner `livecam`), and runs
`deploy/bootstrap.sh` on the server: apt packages (ffmpeg, rsync, GL libraries), uv + Python 3.12 venv from
`uv.lock`, the CV model files (SHA-256-checked), the service user's SSH key for GPU nodes, systemd units, logrotate,
`livecam-status`. It takes 2 to 4 minutes and about 7 GB of disk.

| Path | What |
|---|---|
| `/opt/livecam-validator` | code + `.venv` + `.env` (600) |
| `/var/lib/livecam-validator` | data: windows, judge cache, CV assets, state, the service user's SSH key |
| `/var/log/livecam-validator` | logs (logrotate: daily, 14 days) |

Installing by hand instead? The analysis also needs these system packages; `manifest --check --stack` does not
notice when they are missing: `apt-get install ffmpeg libgl1 libegl1 libgles2 libglib2.0-0t64`.

## 3. Check it, then start the window loop

```bash
livecam-status                                                   # units, keys, storage, disk, recent errors
livecam-run .venv/bin/livecam validator manifest --check --stack  # must print "ok": true twice
livecam-run .venv/bin/livecam window auto --plan                  # reads the chain, shows the next window, rents nothing
systemctl enable --now livecam-queue.timer                        # reads commitments every 10 minutes
systemctl enable --now livecam-chainloop.timer                    # one pass every hour
tail -f /var/log/livecam-validator/chainloop.log
```

`livecam-run` runs a command as the service user with your `.env`, like the units do. The loop publishes each window
to **your** public bucket and holds no Bittensor key. A second host, the signer, anchors the windows and sets the
weights: [chain-loop.md](chain-loop.md).

**Check your keys before the first miner arrives.** `window auto` (with and without `--plan`) names every missing key at
once and ends with exit code 2 before it reads the chain; models you moved to your own server ask for their own keys.
`livecam-status` shows the same list and also tries your buckets and your GPU account. Neither tests that a model key
is valid. The `R2_BUCKET_*` names have no default: set all three.

**The first pass takes a few minutes:** it reads all commitments of the subnet. The public chain endpoint limits requests
per IP (`RpcPolicyError: … traffic policy`), so do not run several passes at once. `BT_CHAIN_ENDPOINT=wss://…` selects your
own node.

Every chain write is a dry run until you allow it. Weights are never zeroed or burned because of your own failure:
without a verified window decision the last on-chain vector is re-submitted.

`livecam-guard.timer` terminates GPU nodes of this validator that are older than 6.5 hours, every 10 minutes. A pass
does not start when less than 10 GB of disk is free. The loop deletes the working files of windows older than the last
14; your bucket keeps everything, so give the artifacts bucket a lifecycle rule if you want a limit.

## 4. Update, roll back, second slot

```bash
git pull && deploy/install.sh --host <server-ip>                 # new version (about 1 minute; safe to repeat)
deploy/install.sh --host <server-ip> --ref <commit or tag>       # roll back, or pin a release
deploy/install.sh --host <server-ip> --code-only                 # code and units only, seconds
deploy/install.sh --host <server-ip> --ref <ref> --app /opt/livecam-validator-dev --env .env   # second slot, no units
```

The installer refuses to replace the code while a window pass runs (`--force` overrides it). Data, `.env` and enabled
timers survive an update and a reboot; a pass interrupted by a reboot resumes with the same secret and tapes.

## 5. Docker instead of systemd

```bash
cp deploy/env/full.env.example .env && chmod 600 .env             # fill in
docker compose -f deploy/docker/compose.full.yml up -d --build    # window loop + node guard
docker compose -f deploy/docker/compose.full.yml exec window livecam validator manifest --check --stack
docker compose -f deploy/docker/compose.full.yml exec window livecam window auto --plan
docker compose -f deploy/docker/compose.full.yml logs -f
```

The image (3.5 GB) contains ffmpeg and the CV model files (hashes checked at build time) and creates its own SSH key
for the GPU nodes on the first start. The container needs no GPU. `livecam-status` is for systemd hosts only.

## Pinned versions

- `uv.lock`: every Python dependency (bittensor 11.3.14, CPU torch 2.9.1 from the PyTorch CPU index, pyiqa 0.1.17,
  mediapipe, OpenCV 5.1.0.95 …). Install with `uv sync --frozen`.
- `livecam/validator-manifest.json`: models, versions, precisions, CV weight hashes, policy hash, node-probe
  reference.
- Container base: `python:3.12-slim-bookworm`, uv 0.9.
