# LiveCam — technical specification (v3, sandbox-v1)

What a miner submits, how the validator runs it, and the protocol between the validator's harness and the model.
Scoring thresholds and pay live in [scoring-policy.md](scoring-policy.md); this document does not repeat them.

## 1. Evaluation model

Miners do not serve endpoints. A miner publishes a model as a Hugging Face repository at one commit and commits a
pointer to it on chain. For every window (21,600 blocks, about 72 h) the validator, after the window's cut-off block:

1. reads the commitments made up to the cut-off and plans the window: the king re-runs on the new tapes, former kings
   (seats) run the duel tapes, and up to 24 never-evaluated commitments challenge, earliest first;
2. fetches each artifact's **adapter files** at the pinned revision, checks them against the committed manifest hash
   and the adapter contract (§3), and copies them to its own storage;
3. derives the window seed from the cut-off block hash and a fresh secret (revealed in the published bundle) and
   generates the window's tapes;
4. rents the declared GPU setup on Lium, checks the node (§5), runs the miner's `setup.sh` and `serve.sh` in the
   sandbox (§4), and replays the tapes in real time through the harness (§6), recording every session as MP4;
5. measures the recordings (gates, metrics, judge), decides king and places (scoring policy), publishes the window
   (shown on [subnet.livedreams.ai](https://subnet.livedreams.ai) → Miners tab; the raw files in the validator's public
   bucket under `windows/<window>/`) and sets weights. Anyone can recompute the decision on CPU
   from the published inputs: `livecam verify-bundle`.

## 2. On-chain commitment (`ChainCommitV2`)

Set with `SetChannelCommitment` on channel 0 of netuid 136, at most 512 bytes (`livecam/common/schemas.py`):
a repository name of up to about 65 characters fits.
Build and submit it with `livecam miner commit` (dry run by default).

```json
{
  "v": 2,
  "hf_repo": "you/your-model",
  "hf_revision": "<40-hex commit>",
  "manifest_sha256": "sha256:<64 hex>",
  "artifact_hash": "sha256:<64 hex>",
  "setup": {"gpu_model": "RTX 5090", "gpu_count": 1, "interconnect": "any"},
  "payload_sig": "<hotkey signature, base64>",
  "n_streams": 1
}
```

- `manifest_sha256` = sha256 of the canonical JSON `{"v": 1, "files": [{"path", "size", "sha256"}, …]}` of the
  adapter files (§3), sorted by path.
- `artifact_hash` = sha256 of the canonical JSON `{"hf_repo", "hf_revision", "manifest_sha256"}`.
- `payload_sig` = the hotkey's signature over the canonical JSON
  `{"hf_repo", "hf_revision", "manifest_sha256", "gpu_count", "n_streams"}`.
- **One artifact per hotkey, forever**: later commitments of the same hotkey are ignored. A previously committed
  `artifact_hash` is rejected.
- **One model per miner and window** (commitments after block 9,842,799). A miner is a coldkey or a Hugging Face account;
  the newest commitment of a coldkey is evaluated, older ones are dropped. `hotkey` in `model.json` must be the
  committing hotkey: another one is a rejection, a missing one puts the commitment last in line, as does an account
  younger than 30 days. Pauses without progress and the idle stop: [miner guide](miners/README.md) §4.
- `setup.gpu_count` must equal `gpu_count` in `model.json`. Reference class at launch: RTX 5090, 1, 2, 4 or 8 GPUs.

## 3. The artifact: a Hugging Face repository at one commit

| File (repository root) | Purpose | Runs |
|---|---|---|
| `model.json` | **`hotkey`** (SS58 of the committing hotkey, from window 2), `gpu_count` (1–8), `gpu_type`, **`min_disk_gb`** (required), optional `setup_timeout_s` (default 3600), `warmup_timeout_s` (1800), `replay_timeout_s` (1800), `image`, `assets` | read by the validator |
| `setup.sh` | install dependencies, download weights (pin every revision) | setup container: root inside, network on |
| `serve.sh` | load and warm up the model, then bind `$LIVECAM_SOCKET_PATH` and serve §6 | serve container: uid 10001, no network |

**Adapter files** = every file of the revision except weights, archives and media and except files over 10 MB; at
most 500 files and 64 MB in total. Hidden files and Python bytecode are ignored. Only adapter files are fetched by the validator; weights stay in your repository (LFS) or any
pinned public source and are downloaded by `setup.sh`. `livecam miner pack <dir>` runs the same checks as the
validator and prints the manifest hash; `arena-lite sandbox <dir>` runs the adapter the way §4–§7 describe.
A complete example: [`miner_kit/example_adapter`](../miner_kit/example_adapter).

## 4. The sandbox (sandbox-v1)

The validator's harness and its files stay outside your containers.

- **Setup container:** root inside, network on, sees only your workspace `$SIM` (`/root/sim`: your adapter in
  `$SIM/model`, a copy of the validator's code in `$SIM/code`, a Python 3.12 venv in `$SIM/hvenv`), declared asset
  folders and the declared GPUs. Its result is committed as the serve image.
- **Serve container:** uid 10001, `--network none`, all capabilities dropped, no new privileges, a memory limit (85 % of
  the RAM your GPUs bring on the rented node; declare `min_ram_gb` above about 40 GB per GPU), a process limit, exactly the declared GPUs; `HF_HUB_OFFLINE=1`, `$HOME=/root` writable, `/tmp` 16 GB.
- **Base image:** the Lium PyTorch template (Ubuntu 24.04, CUDA 13, Python 3.12, torch). To use another, declare
  `image` in `model.json` (a `docker save` tar or a pinned pull).
- No Docker inside the containers, no downloads at serve time, no portraits on disk: the persona arrives in
  `session_start`. Personas and portraits are generated fresh for every window by each validator from its secret
  seed: every window brings new personas and newly generated portraits.

## 5. Nodes and capacity

The validator rents exactly the declared setup. Before any miner code runs, the node must pass: the declared GPU
model, count and memory; all GPU memory free; a performance probe (GPU, PCIe, NCCL, network, disk, CPU, free disk ≥
`min_disk_gb`, RAM ≥ `min_ram_gb`); and a canary — the validator's own reference model replaying the first tape. A failing node is
replaced. When no node of the declared kind is available, the evaluation moves to the next window, without penalty,
for as many windows as it takes. Fault rules (what counts against a miner): scoring policy §6c.

## 6. Harness ↔ model protocol

Transport: a **WebSocket over a Unix socket** at `$LIVECAM_SOCKET_PATH` (`/run/livecam/model.sock` in the sandbox)
plus an **8-slot shared-memory frame ring** under `$LIVECAM_SHM_DIR` (`/run/livecam-shm`). Minimal server:
[`miner_kit/dummy_artifact/server.py`](../miner_kit/dummy_artifact/server.py).

**Ring buffer** (`livecam/harness/shm.py`): a 64-byte file header (`<4sIIIIIIQQ20s`: `magic=b"LCFB"`, `version=1`,
`slots=8`, `width`, `height`, `pixfmt` 1 = RGB24 / 2 = NV12, `slot_stride`, `header_size=64`), then 8 slots of a
64-byte slot header (`seq: u64`, `write_ts_ns: u64`, `payload_len: u32`, `state: u32`) and the raw frame.

**Harness → model**
- JSON text: `session_start` (persona: `reference_frames` = the portrait as a data URI, `body_description`, `clothing`,
  `hair`, `tattoos`, `allowed_acts`, `width`, `height`, `target_fps`, `pixfmt`), `directive`
  (`{act, position, framing, intensity, clothing, text?}` — `act` is a canonical id from the open catalog
  `livecam/tapes/profiles/intimate-explicit.v4.json`, `text` the caller's request in natural language; parsers must
  accept messages without `text`), `event` (`user_speaking_start` / `stop`, `barge_in`,
  `line_cut`, `safe_mode`, `credits_cutoff`, `call_end`), `session_end`.
- Binary: a 10-byte little-endian header (`<BBq`: `kind: u8`, `stream: u8`, `t_ms: i64`, no padding) + PCM s16le mono
  audio, one message of each kind per 100 ms: `kind=1` the companion's voice at 24 kHz (4,800 bytes; what the mouth
  follows), `kind=2` the caller's microphone at 16 kHz (3,200 bytes).

**Audio contract.** The model is silent: it returns video frames only, and there is no message for audio. The
validator (and later the product) supplies the voice: speech, and between the sentences non-speech sounds (moans,
sighs, breathing). It is sent in real time, each chunk at its moment, with no look-ahead, no transcript and no marker
for the non-speech sounds. The lips follow the speech, the mouth opens on the sounds and rests in silence. The same
audio is laid over the recorded video afterwards. A/V lag is how much later than the audio the mouth moves; it is
measured per stretch of speech and must stay the same during the call. How to test it with any voice:
[miner guide §2](miners/README.md).

**Frame format:** 9:16 vertical, **720×1280** (the call is a phone video call). `session_start` carries the size
(`persona.width` / `persona.height`), and `ready` must answer exactly that size; any other geometry is a protocol
violation.

**Model → harness:** `ready {stream, width, height, pixfmt}` within 15 s of `session_start`; `frame_ready {stream, seq,
pts_ms}` after writing slot `seq % 8`; `error {stream, code, msg}`. JSON text only, at most 64 KiB per message; a
binary message from the model is a protocol violation.

All timing (frame rate, latency, stalls) is measured on the harness clock when a frame arrives; model-reported
`pts_ms` is ignored. Required: at least 24 frames per second in every 10-s stretch, no gap over 300 ms, no black
frames, the first frame within 250 ms of the first audio. Frames above 36 per second (1.5 × 24, bursts of 4) are
dropped unread; a session with more than 20 % of its frames dropped fails (`frame_rate_cap`).

## 7. What is measured

Per session: anti-cheat and live-call gates (real-time frame rate, time to the first live frame, lip sync and A/V lag,
face present, blinks and natural face motion, full body in view, no pre-rendered clips, adults only), picture
quality against the persona portrait, and an AI judge cascade (open-weight Qwen4 → closed Gemini Flash-Lite, open
Nemotron as tie-break) that credits each request only when its outcome is visible. Thresholds, ranking and pay:
[scoring-policy.md](scoring-policy.md).
