# Mining on LiveCam (SN136)

You submit a real-time AI companion: a model that holds a live video call with an adult companion persona,
talks with synced lips, and performs the explicit solo actions users request, full body, on the hardware you
declare. Validators play scripted calls ("tapes") against it and pay the best model that clears every gate
(`docs/scoring-policy.md`). All personas are fictional consenting adults; the LiveDreams hard bans apply.

## 1. Your artifact: a Hugging Face repository at one commit

At the repository root:

| file | what it does | where it runs |
|---|---|---|
| `model.json` | `gpu_count` (1–8), `gpu_type`, `min_disk_gb` (required), `warmup_timeout_s`, `setup_timeout_s`, `replay_timeout_s`, optional `image`, `assets` | read by the validator |
| `setup.sh` | installs dependencies and downloads weights (pin every revision) | setup container: root inside, **network on** |
| `serve.sh` | loads and warms up the model, then binds `$LIVECAM_SOCKET_PATH` | serve container: uid 10001, **no network**, no capabilities |
| anything else small | code, configs | |

Validators fetch only the **adapter files**: everything except weights/archives/media and files over 10 MB. Keep
weights in the same repo (LFS) or any pinned source and download them in `setup.sh`. The repo must be public.

Sandbox rules (sandbox-v1, policy §6d):
- your workspace is `$SIM` (`/root/sim`): your files are in `$SIM/model`, a copy of the validator's code and a
  Python 3.12 venv are in `$SIM/code` and `$SIM/hvenv` (you may use or extend them); put weights and builds in
  `$SIM` and declare their size in `min_disk_gb`;
- the base image is the Lium PyTorch template (Ubuntu 24.04, CUDA 13, Python 3.12, torch); need something else →
  declare `image` (a `docker save` tar with its assets, or a pinned pull) and run setup/serve inside it;
- no Docker inside, no downloads at serve time (`HF_HUB_OFFLINE=1`), `$HOME=/root` writable, `/tmp` 16 GB;
- the persona portrait arrives in `session_start` (a data URI) — there are no portraits on disk;
- the stream is **9:16 vertical, 720×1280** (a phone video call): answer `session_start` with exactly that size;
- directives arrive as `directive` messages (`act`, `position`, `framing`, `intensity`, `clothing`, plus `text`, a
  natural-language request); the protocol is `livecam/common/schemas.py`, a minimal server is
  `miner_kit/dummy_artifact/server.py`.

## 2. Check it locally

```bash
uv sync --frozen --extra dev --extra metrics --extra iqa
scripts/fetch-cv-assets.sh                       # the CV model files of the validator's recording analysis
.venv/bin/livecam miner pack ./my-adapter        # contract check + the manifest hash validators will compute
.venv/bin/arena-lite doctor                      # Python, Bittensor SDK, ffmpeg, Docker, GPU
LIVECAM_SHM_DIR=/dev/shm .venv/bin/arena-lite run --artifact /run/livecam/model.sock --out ./arena
.venv/bin/arena-lite run --artifact reference --out ./arena-ref   # the CPU reference avatar, for comparison
```

`arena-lite run` scores your model with **the validator's own code**, not an approximation of it: the node's
replay harness (`livecam.nodes.node_replay`) plays the tape against your socket and records the call, the
validator's recording analysis (`livecam.metrics.recording`: MediaPipe face/pose, lip-sync and A/V lag per
speech window, time to live frame, blinks, non-rigid motion, duplicates, face quality vs the persona portrait,
full body) measures it, and the launch policy (`livecam.scoring`, the policy hash validators publish) turns it
into gates, axes and the ranking value. The sessions count as screening sessions.

It prints (and writes to `<out>/report_card.json`) a report card with:
- every gate of every session with its value, threshold and reason (`gates`), the failed ones per session
  (`failed_sessions`), the failed safety gates and what to fix (`what_to_fix`);
- `outcome` / `gates_passed`: whether these sessions pass the screening rule (safety gates on every session,
  1 clean session of 2), and `crown_eligible`: whether they would pass the crown rule (2 of 3 clean, quality
  floors);
- axes A–F, `score_quality` (non-action quality), `action` and `score_total` (the ranking value including the
  cost term of your `--setup` / `--price`).

Defaults: a 20-s public demo tape whose persona portrait is the reference portrait (`--tapes <dir>` for your
own tapes; lip-sync and A/V lag need at least ~10 s of speech), the RGB24 9:16 stream validators ask for, and
`--judge mock` — an offline stand-in that scores no actions and no realism and only rejects text or QR codes
drawn into the picture, as the real judge does. `--judge venice` runs the validator's v3 judge cascade (API
keys in `.env`). `no_canned_clips` is checked against your earlier runs in the same `--out` directory
(validators keep your last 64 sessions); `--streams N` runs the concurrent-stream check. The recordings and
session results stay under `<out>/runs/`.

## 3. Register and commit

```bash
.venv/bin/btcli tx burned-register --netuid 136 --wallet my-miner --wallet-hotkey m1 --network finney --dry-run
git -C my-adapter push   # to huggingface.co/<you>/<repo>; note the 40-hex commit
.venv/bin/livecam miner commit --hf-repo <you>/<repo> --revision <commit> --wallet my-miner --hotkey m1 --network finney
.venv/bin/livecam miner commit … --execute     # after the dry run looks right
```

**One artifact per hotkey, forever.** A new model needs a new hotkey. Your commitment is evaluated in the first
window that closes after it (windows are 24 h of blocks), at most 8 new challengers per window, earliest first.

## 4. Pay, capacity and fairness in short

- The king earns up to 80 % of the miner emissions, scaled by the share of requested explicit actions it really
  performed (`max(0.25, min(1, action / 0.6))`); a model that performs none keeps a quarter of that. Former kings
  earn 15 % / 5 % while they pass every gate. No usable model → the share is burned except a ≤ 10 % consolation for
  the best honest attempt. Details: [scoring policy](../scoring-policy.md) §3–§5.
- The validator rents the exact setup you declare. If Lium has no free node of that kind (8× RTX 5090 is rare), your
  evaluation waits for the next window, as many windows as it takes, without penalty. Declare the smallest setup
  your model really needs: cost also enters the ranking (`0.015 · ln(cost / 1× RTX 5090)`).
- Two clear duel losses in a row put the coldkey on a 7-window cooldown; content suggesting a minor bans the
  coldkey for 30 windows.

## 5. What happens next

The validator publishes for every window — shown on [subnet.livedreams.ai](https://subnet.livedreams.ai) → Miners tab
(opens with mining); the raw files are in the validator's public bucket under `windows/<id>/`:
- `intake.json` — whether your artifact was taken, rejected (why) or carried over;
- `report_cards/<hotkey>.md|json` — every gate value, what failed and how to fix it, your session scores;
- `leaderboard.json`, `window_bundle.json` — the decision anyone can recompute (`livecam verify-bundle`).

A failure on the validator's side (a slow or broken node, a provider outage) is never counted against you: the
node is replaced or your run carries over. Your failure counts only when it repeats on two nodes the validator
checked first (policy §6c).
