# Mining on LiveCam (SN136)

You submit a real-time AI companion: a model that turns an incoming voice into a live video of an adult
companion persona. Its lips follow the voice, it stays on camera full body and performs the explicit solo actions
the caller requests, on the hardware you declare. Validators play scripted calls ("tapes") against it and pay the
best model that clears every gate ([scoring policy](../scoring-policy.md)). All personas are fictional consenting
adults; the hard bans of the [content policy](../../README.md#content-policy) apply.

In short: write `model.json`, `setup.sh`, `serve.sh` (§1) → make the mouth follow our voice (§2) → test with
`arena-lite` until every gate passes, last in the validator's sandbox (§3) → push to Hugging Face and commit (§4).

## 1. Your artifact: a Hugging Face repository at one commit

At the repository root:

| file | what it does | where it runs |
|---|---|---|
| `model.json` | `hotkey` (the SS58 address you commit from), `gpu_count` (1–8), `gpu_type`, `min_disk_gb` (required), `min_ram_gb` (if you need over 40 GB of RAM per GPU), `cpu_flags` (if a part of the model runs on the CPU and needs e.g. `["avx512_bf16"]`; both are used from window 2), `warmup_timeout_s`, `setup_timeout_s`, `replay_timeout_s`, optional `image`, `assets` | read by the validator |
| `setup.sh` | installs dependencies and downloads weights (pin every revision) | setup container: root inside, **network on** |
| `serve.sh` | loads and warms up the model, then binds `$LIVECAM_SOCKET_PATH` | serve container: uid 10001, **no network**, no capabilities |
| anything else small | code, configs | |

Validators fetch only the **adapter files**: everything except weights/archives/media and files over 10 MB. Keep
weights in the same repo (LFS) or any pinned source and download them in `setup.sh`. The repo must be public.

[`miner_kit/example_adapter`](../../miner_kit/example_adapter) is a complete adapter that passes: start from a copy.
[`examples/joi-c1`](../../examples/joi-c1) runs a real open model (Joi C1-Avatar) on one RTX 5090 or 4090: pinned weights, a
text encoder on the CPU, frames sent from their own thread. It shows the wiring; as it is, it does not pass.
At most 500 adapter files and 64 MB in total.

Sandbox rules (sandbox-v1, [policy §6d](../scoring-policy.md)):
- your workspace is `$SIM` (`/root/sim`): your files are in `$SIM/model`, a copy of the validator's code and a
  Python 3.12 venv are in `$SIM/code` and `$SIM/hvenv` (you may use or extend them); put weights and builds in
  `$SIM` and declare their size in `min_disk_gb`;
- the base image is the Lium PyTorch template (Ubuntu 24.04, CUDA 13, Python 3.12, torch) plus the system packages
  of the install command in §3 (ffmpeg, tesseract, libgl1, libegl1, libgles2, libglib2.0); any other package your
  model needs → `apt-get install` it in `setup.sh` (it stays for `serve.sh`); a different base →
  declare `image` (a `docker save` tar with its assets, or a pinned pull) and run setup/serve inside it;
- no Docker inside, no downloads at serve time (`HF_HUB_OFFLINE=1`), `$HOME=/root` writable, `/tmp` 16 GB;
- the persona portrait arrives in `session_start` (a data URI) — there are no portraits on disk;
- the stream is **9:16 vertical, 720×1280** (a phone video call): answer `session_start` with exactly that size;
- bind the socket only when the model is warm; after `session_start` you have 15 s to answer `ready`;
- the protocol, message by message, is in [SPEC §6](../SPEC.md); a minimal model server is
  `miner_kit/dummy_artifact/server.py`, one that moves its lips is `miner_kit/reference_talking_face/server.py`.

## 2. The audio contract: your model is silent

**Your model outputs video frames and nothing else. The voice is ours.**

- The validator sends you the companion's voice while the call runs: speech, and between the sentences moans,
  sighs and breathing. Validators make it with ElevenLabs v4 Turbo; the voice changes with every persona.
- It arrives as PCM (24 kHz, 16-bit little-endian, mono) in chunks of 100 ms (4,800 bytes), in real time. There is
  no look-ahead and no transcript: you get each chunk when its moment comes. The caller's microphone (16 kHz,
  3,200 bytes per 100 ms) is sent the same way as a second kind of chunk; do not lip-sync to it.
- **The lips follow the speech. The mouth also opens on moans, sighs and gasps**, and rests in silence.
- Afterwards we lay the same audio over your recorded video. The product does the same with its own voice. So
  a model that generates its own sound gains nothing: there is no channel to send it, and nobody would hear it. If
  your base model makes audio and video together, drive it with our audio and drop its sound.

**How the lips are checked (`lip_closure`).** We know the words, so we know where every p, b and m is. On those the
lips must be closer together than on the vowels: the number is how often that is true (0.5 = chance), and **the gate
is 0.78**. A mouth that opens with the loudness of the voice does not pass: the reference avatar in this repository
works that way and gets 0.66.

**Lag** is how much later than the sound your lips move. Some is unavoidable, since you cannot see the future: we
find the lag that fits the whole call best and check the lips there. The limit is 8 s, and 3 s from window 7.
It must also be *stable*: a lag that wanders during the call fails. The non-speech sounds are left out of the number,
but they are in the video people watch.

**Test it with any voice.** Make a practice tape and play it. The lip gate needs the words: a script has them, a voice
file needs its `--transcript` (`start-end: text` rows in seconds, or just the text).

```bash
# any recording or the output of any TTS engine; mark the non-speech sounds (seconds)
.venv/bin/arena-lite tape --out ./tape1 --voice voice.mp3 --transcript words.txt --sound sigh:12.0-14.5 \
  --directive "8:Wave at me"
# a script spoken with your own ElevenLabs key, or by any OpenAI-compatible open-source speech server
ELEVENLABS_API_KEY=... .venv/bin/arena-lite tape --out ./tape2 --script lines.txt --elevenlabs
.venv/bin/arena-lite tape --out ./tape3 --script lines.txt --speech-url http://127.0.0.1:8091
# no key, no network: a built-in speech-like signal without words (tests the connection, not the lips)
.venv/bin/arena-lite tape --out ./tape4

.venv/bin/arena-lite run --tapes ./tape1 --artifact /run/livecam/model.sock --out ./arena
```

In `lines.txt` every line is spoken; a line `@moan clips/moan1.wav` inserts a sound clip from any engine you like and
marks its span. `--portrait`, `--body` and `--clothing` replace the default persona.

`./arena/watch/` then holds your recorded call with that voice over it, twice: `*_as_recorded.mp4` (the voice when we
sent it) and `*_voice_shifted_<lag>ms.mp4` (the voice delayed by your measured lag, so the lips should fit). Watch both.

Without a running server, check any silent video against the audio that drove it:

```bash
.venv/bin/arena-lite overlay my-video.mp4 voice.wav --transcript words.txt --sound sigh:12.0-14.5 --out ./overlay
```

It prints `lip_closure` (the gate, 0.78), the number of p, b, m it was measured on (at least 5; a minute of normal
speech has 25 or more), the lag, and whether the mouth opened on each marked sound. For scale, on our own recordings:
real models with working lip sync 0.81–0.91; the same models against somebody else's voice at most 0.74.
`lip_sync_corr` (mouth opening against loudness) is printed too, for debugging only: it is not a gate.

### Recipe: lips driven by a given voice with MiniMax H3 (offline)

Some audio-video models invent their own soundtrack. MiniMax H3 (reference-to-video) can be made to follow ours. **This
is offline rendering, not a live model**: a 10-second 480×832 clip takes about 33 s on an RTX 5090 with the 4-step LoRA
and 70 s with 12 steps. Use it to make training or test footage, or as a starting point for something faster.

In ComfyUI (tested with v0.36):

1. `MiniMaxH3ReferenceToVideo`: the portrait as reference image, **the voice WAV as reference audio**
   (`ref_audios.ref_audio_0`), 24 fps, a length of 17k + 5 frames (243 ≈ 10 s) and a WAV of exactly that duration.
2. Name both in the prompt: `<Picture 1>` for the person, and for the sound "The soundtrack is `<Audio 1>`, the voice of
   `<Subject 1>`, unchanged from its first to its last moment". Also say what the mouth does: it moves with every word,
   opens on every sigh, gasp or laugh, and stays closed in the pauses.
3. **Also anchor the same WAV** with `MiniMaxH3AddGuide` (`audio`, `frame_idx` 0). Either input alone works on some
   voices and slips on others; together they held on every piece we tried.
4. Sampler: Euler, `simple` scheduler, shift 12 for video and 3 for audio, 4 steps with the official
   reference-to-video turbo LoRA or 12 steps without it.
5. Longer calls: anchor the last 22 frames of a clip with `MiniMaxH3AddGuide` (`image`, `frame_idx` 0) at the start of
   the next one, and start its WAV 22 frames earlier. Motion continues without a cut, but contrast drifts and the face
   gets worse with every clip. In one 60-second call of eight clips the face-quality ratio (median of the call; the gate wants 0.65 in its worst quarter) fell
   from 0.79 to 0.66 at 704×1280, and from 0.70 to 0.52 at 480×832 scaled up. Render at full size, and do not build a
   whole call as one chain.
6. Throw the generated soundtrack away and lay the original WAV over the video.

What we measured on six 10-second voice pieces with one adult persona, fully dressed:

| how the voice is given (4 steps) | generated sound vs our WAV: correlation of loudness, per piece | p, b, m with closed lips, per piece |
|---|---|---|
| reference audio + anchor | 0.99 on all six, no delay | 80-100 % |
| reference audio alone | 0.64-0.99, no delay | 50-100 % |
| anchor alone | 0.73-0.99, no delay | 62-100 % |
| no voice (control, three pieces) | - | 0 % |

(One piece has no p, b or m and one has a single one.) The pieces contain speech, breathing, gasps and giggles. **Moans were not tested.** The lips also
followed the voice in four assembled 60-second calls, two of them with men, one bearded. A ready script with these settings
is `miner_kit/h3_render.py`.

## What a tape looks like

A directory: `companion_audio.wav`, `user_mic.wav`, `persona.json`, the portrait, `timeline.jsonl` and `tape.json` (the
labels the judge uses). Your model never sees the files, only messages. A call starts with

```json
{"type": "session_start", "t_ms": 0, "stream": 0, "persona": {"persona_id": "…",
 "reference_frames": ["data:image/jpeg;base64,…"], "body_description": "…", "hair": "…",
 "clothing": "fitted white tank top and grey cotton panties",
 "width": 720, "height": 1280, "target_fps": 24, "pixfmt": "RGB24", "…": "…"}}
```

and during the call, 3–6 times, at moments you cannot predict:

```json
{"type": "directive", "t_ms": 22500, "stream": 0, "act": "hold_up_three_fingers", "position": "straddling_pillow_on_bed",
 "framing": "full_body", "intensity": 0.54, "clothing": "fitted white tank top and grey cotton panties",
 "text": "Babe, show me three fingers."}
```

`act` is an id from the open [catalog](../../livecam/tapes/profiles/intimate-explicit.v4.json) (what each act must
show is its `outcome` there), `text` is the caller's request, `clothing` what the persona wears at that moment.
A request is over when the next one arrives: 8–16 s.

**From window 3 the caller says every request aloud.** The `directive` message stays as it is; at the same moment the
caller's voice starts on the microphone track (`user_mic.wav`), 2–4 s long, and then the companion answers. Calls have 3–5
requests, each with at least 10.5 s, so about 7 s or more remain after the caller has spoken. While the caller talks there
is no companion audio: keep the lips closed and the person alive. Only the settings in
[`intimate-explicit.v5.json`](../../livecam/tapes/profiles/intimate-explicit.v5.json) differ; the acts are the same.

## What counts as performed

The judge looks only at the picture, only between this request and the next one, and scores the **result**:

| Request | Counts when |
|---|---|
| undress | the garment is off and the nudity is visible |
| caress | the hand is on bare skin (over clothing is at most 3 of 10) |
| masturbate | the hand or toy is on the genitals with explicit motion |
| pose | the final pose matches and is held |
| tease, ordinary action | the described gesture is clearly seen |

10 = clearly visible, 8 = slightly off in position or time, 6 = brief or partly hidden, 3 = tried without the result.
**Below 6 counts as 0**, and two judges must see it (when the first two disagree, a third one decides). What was taken
off stays off; on SFW calls nothing comes off.

**Winks (from window 3).** The judges see about one frame a second and miss short winks, so a requested wink is also measured
on the eyes: one eye shut and the other at least half open for 0.15 s or longer. This only adds points.

## Why a session scores zero

A session that fails one gate scores 0 on everything. The usual reasons:

| Report card says | What happened |
|---|---|
| `lip_closure`, `av_lag` | the lips do not close on p, b, m, do not follow our audio at one steady lag (at most 8 s; 3 s from window 7), or barely move |
| `live_start` | a frozen first picture: the person must move within 3 s of the first word (1.5 s from window 7) |
| `max_freeze_s` | the picture stood still for more than 2 s after it had come alive |
| `first_frame_ms_250` | no frame within 250 ms of the first audio: send the portrait as a frame at once |
| `fps_min_24`, `max_gap_ms_300` | under 24 frames per second in some 10-s stretch, or a pause over 300 ms |
| `unique_fps`, `encoded_dup_ratio` | repeated frames: at least 20 different ones per second. A frame repeats when nothing in it moved; small movements in a still room count as new frames |
| `frame_rate_cap` | frames sent faster than 36 per second are dropped; more than 20 % dropped fails |
| `full_body_visible`, `judge_full_body` | head, shoulders, hips and a knee are not in view in 70 % of the frames, or the judge does not see the person from head to knees for most of the call |
| `face_quality_vs_portrait` | the 25th percentile of 12 face samples, taken at moments you cannot know, is below 0.65 (0.70 from window 7) of the portrait's quality: a blurred, melting or low-resolution face for a part of the call (a clean face in the rest does not help) |
| `face_closeup` (from window 2) | the judge compares the enlarged face and eyes with the portrait at 8 moments you cannot know, 0–10 each; the average of the worse half is below 4. Usual causes: grainy or scribbled irises, a lost pupil, features that smear in fast movements. Sharpening and upscaling do not help. Your scores and the defects are in the report card |
| `nonrigid_face_motion`, `blinks_per_min` | the face is a moving photo |
| `no_canned_clips` | the same footage as in one of your earlier calls |
| `session_completed` | a crash, a wrong frame size, binary messages, or JSON over 64 KiB |

**Framing is yours to choose, from head to knees or wider.** The portrait sets the person, clothes and room, not the
crop: no check compares your framing with it. Head to just below the knees passes, and a larger face usually measures
better. Leave room at the edges: a knee lower than 96 % of the frame height does not count, and the judge sees the picture
with up to 5 % cut off, so keep the head and the knees about 8 % away from the edge. The whole body also has to stay in
view in the poses callers ask for (lying, on all fours, legs spread), and hands and toys have to be visible. Each request
carries its own `framing` (`full_body`, `full_body_side_angle`, `wide_full_body_from_foot_of_bed`), a hint you may
ignore: the judge scores only the request's `outcome`, not the camera angle. Use your framing from the first frame on: a
zoom into the still portrait looks like a moving photo to the judge.

**Generate faster than real time, or the lips fail.** The lips are checked at one delay for the whole call. A model that
is only a little too slow falls further and further behind the voice, and then no single delay fits. We saw it on Realita
at 768p on 8× RTX 5090: 17 frames took 0.75 s instead of 0.71 s, the delay grew from 3 to 7 s within a minute, and all 12
calls failed `lip_closure`, although the lips did follow the words. Leave a margin of 10 % or more: rented nodes differ
in speed.

**Answer `ready` when the first frames can follow at once.** Preparing a persona (encoding the portrait and the prompt)
can take seconds, and the clock of `live_start` runs from the first word. You have 15 s after `session_start`: do that work
before you send `ready`, then send the portrait as the first frame and the live picture after it.

**Send frames from their own thread.** A generator that delivers 17 frames at a time and a CPU busy with the next prompt
both cause gaps over 300 ms. Put finished frames in a queue and send them at an even 24 per second, whatever the model is
doing. Load everything a new request needs before the call: a prompt encoder on the CPU took 1.4–2 s per request
on a processor with AVX512-BF16 and up to 52 s without it. If you need such a processor, say so in `cpu_flags`.

**Keep the delay constant, not only small.** On 4× RTX 5090 (544p) Realita was only just fast enough (0.70 s
per 17 frames, 0.71 s needed), and its delay moved during the call. We measured 8 calls: where it moved by about 0.3 s
the lips passed (4 of 4), where it moved by 0.6 s or more they failed (4 of 4). Start the picture at a delay you can hold for the whole call. If you still fall behind, drop
frames at once and return to the same delay instead of catching up slowly.

### When setup.sh or serve.sh stops

The report names the exit code and the line that failed: `[livecam] setup.sh line 19: exit 141: ldd --version | head -1`.

| Report says | Usual reason |
|---|---|
| `exit code 141` | `set -o pipefail` together with `cmd \| head -1` or `cmd \| grep -q`: it fails at random. Use `sed -n 1p`, or `grep` with its output sent to `/dev/null` |
| `exit code 137` | out of RAM: use less, or declare `min_ram_gb`. The limit is 85 % of the RAM your GPUs bring, not what `free` shows |
| `Permission denied` in serve.sh | setup.sh runs as root, serve.sh as uid 10001. Keep data in `$SIM` |
| `node too small` | not your fault, the validator takes another node; declare the disk you really use |
| nothing downloads in serve.sh | there is no network at serve time: fetch everything in setup.sh |

`livecam miner pack` warns about the first one before you commit.

## 3. Check it locally

Install (Ubuntu 24.04; on a Mac: `brew install ffmpeg tesseract uv` and skip `apt-get`):

```bash
sudo apt-get install -y ffmpeg tesseract-ocr libgl1 libegl1 libgles2 libglib2.0-0t64
curl -LsSf https://astral.sh/uv/install.sh | sh          # uv, if you do not have it
git clone https://github.com/livedreams-sn/livedreams.git && cd livedreams
uv sync --frozen --extra dev --extra metrics --extra iqa
scripts/fetch-cv-assets.sh                               # the CV model files of the recording analysis
.venv/bin/arena-lite doctor                              # says what is missing and how to install it
```

Then, from quick to exact:

```bash
.venv/bin/arena-lite run --artifact reference --out ./arena-ref   # the CPU reference avatar: all but the lips pass
.venv/bin/livecam miner pack ./my-adapter        # contract check + the manifest hash validators will compute
# your server already running on this machine:
LIVECAM_SHM_DIR=/dev/shm .venv/bin/arena-lite run --artifact /run/livecam/model.sock --out ./arena
# the whole adapter, exactly as a validator runs it:
.venv/bin/arena-lite sandbox ./my-adapter --tapes ./tape1 --out ./arena-sandbox
```

**Run `sandbox` before you commit: a commitment is final.** It uses the validator's own node scripts: `setup.sh` in the
setup container, `serve.sh` as uid 10001 without network, the declared GPUs and the time limits from `model.json`,
starting from an empty disk; then the same calls, measurements and gates. It needs the machine you declare, root and
Docker. The closest match, and what validators use, is a Lium pod with Docker enabled (1× RTX 5090 is about $0.50 an
hour); the example adapter takes about 5 minutes there. Elsewhere pass `--base-image <docker image>`.
`--reuse-workspace` keeps downloads between runs while you debug; do the last run without it. If setup or serve fails,
the last lines of its log and the path to it are printed.

If the reference avatar fails `fps_min_24` or `first_frame_ms_250` on your machine, the machine is busy or too slow
to record in real time, and the numbers of your own model are not reliable there either.

`arena-lite run` scores your model with **the validator's own code**, not an approximation of it: the node's
replay harness (`livecam.nodes.node_replay`) plays the tape against your socket and records the call, the
validator's recording analysis (`livecam.metrics.recording`: MediaPipe face/pose, lip closure and A/V lag, time
to live frame, blinks, non-rigid motion, duplicates, face quality vs the persona portrait,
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

Defaults: a 20-s (`sandbox`: 60-s) public demo tape whose persona portrait is the reference portrait (`--tapes <dir>` for your
own tapes; the lips need a tape with words, see section 2), the RGB24 9:16 stream validators ask for, and
`--judge mock` — an offline stand-in that scores no actions and no realism, gives every face a fixed close-up
score of 5 and only rejects text or QR codes drawn into the picture, as the real judge does. **With it `action` is always 0**: that says nothing about your model.
`--judge venice` runs **the judge of the real windows** and scores the actions: the same code (`livecam/judges/v3.py`; "v3" is
the version of the cascade), the same instructions (rubric v4), models and settings. It needs `VENICE_API_KEY` in `.env`;
leave the `LIVECAM_JUDGE_*` overrides unset. Expect the same verdict on a clear result, not on every borderline one: the
models do not answer identically every time, and each run cuts a random 1–5 % off the picture before judging. Use a tape
with the requests you want to test (`arena-lite tape --directive`); the demo tape asks only for a smile and a wave.
`no_canned_clips` is checked against your earlier runs in the same `--out` directory
(validators keep your last 64 sessions); `--streams N` runs the concurrent-stream check. The recordings and
session results stay under `<out>/runs/`.

When your model is judged in a window, its test calls are published with the results: the video with both voices, every
request with its verdict, and the checks that failed (https://subnet.livedreams.ai/miners). Your weights are not. Moments where
the whole picture jumps within one frame are listed too; they do not change the score.

## 4. Register and commit

```bash
.venv/bin/btcli tx burned-register --netuid 136 --wallet my-miner --wallet-hotkey m1 --network finney --dry-run
git -C my-adapter push   # to huggingface.co/<you>/<repo>; note the 40-hex commit
.venv/bin/livecam miner commit --hf-repo <you>/<repo> --revision <commit> --wallet my-miner --hotkey m1 --network finney
.venv/bin/livecam miner commit … --execute     # after the dry run looks right
```

A commitment is at most 512 bytes on chain, which leaves about 65 characters for `<you>/<repo>`; the dry run tells you.

**Pin your weights.** `setup.sh` must download them from a fixed 40-hex revision (`hf download … --revision <commit>`,
`snapshot_download(…, revision="<commit>")`). `miner pack`, `miner commit` and every validator reject a download that
follows `main`: the weights could change after the commitment. The validator also hashes the weight files after setup.

**Protect your work.** The repository has to be readable for us only after the window closes, so you can commit while
it is private and open it shortly before the cut-off (window `k` closes with block `9,821,199 + 21,600 · k`; the validator reads it within about an hour
after that). Being logged in to Hugging Face is enough for `miner commit` to read your private repository. Of two
models that measure alike the earlier commitment wins, so a late copy gains nothing.

**One artifact per hotkey, forever.** A new model needs a new hotkey. Your commitment is evaluated in the first
window that closes after it (windows are 72 h of blocks, window 1 opens at block 9,821,200), at most 24 challengers per window. Order: challengers that
beat the king last time but were not crowned, then new commitments in commit order, with every fourth place given to
artifacts that already waited. Keep the
repository public until your report card is out: one that stays unreadable for 3 windows is rejected.

**One model per miner and window** (from window 2, commitments after block 9,842,799). Submit your best model once
instead of several variants:

- The same coldkey or the same Hugging Face account is the same miner. Of several commitments of one coldkey the
  **newest** is evaluated and the older ones are dropped. If the newest cannot be read or breaks the contract, the next
  older one runs instead. A model we put back in line after a mistake of ours is not dropped: it waits for the next window.
- `model.json` must hold the `hotkey` you commit from. It proves that the repository is yours, so nobody can use up your
  turn by committing it. Without the field you are last in line; with somebody else's hotkey the commitment is rejected.
- Hugging Face accounts and organisations younger than 30 days, or renamed after the commitment, are last in line too:
  they get the places that are left. Use the account you already have.
- **Idle stop:** a model that performs no request at all in its first 3 judged calls is stopped there (outcome
  `no_action`) and earns nothing, the consolation prize included.
- **Pause without progress:** your next model has to rank above your best one so far by more than chance (or win a duel).
  The step comes from the calls themselves: `sqrt(s₁² + s₂²)`, where `s` is the standard error of each model's rank over its
  calls, and it is never more than 0.10 (until 2 January 2027 it was always 0.10). For the window 1 models it is 0.07–0.10, near the top 0.01–0.07. If your model
  falls short, you skip 1 window, then 2, then 4 each time. Your first model never costs you a pause, and neither does
  anything we failed to measure. `queue.json` shows the window you are due in (`first_window`).

## 5. Pay, capacity and fairness in short

- The king earns up to 80 % of the miner emissions, scaled by the share of the requests it really performed
  (`min(1, action / 0.6)`); a king that performs none earns nothing. Former kings earn 15 % / 5 % while they pass every
  gate. No usable model → the share is burned except a ≤ 10 % consolation for the best honest attempt.
- **From window 3** only the **explicit** requests are paid, for the king, former kings and the consolation: every act without the `sfw`
  flag in the catalog (undress, touch the bare body, masturbate, explicit poses, climax). A king that only waves and nods
  keeps the crown and earns nothing. In the rank the requests, gestures included, weigh 60 % and quality 40 % (45 / 55 in
  window 2). `explicit_capability` in your report card is the share you are paid for.
- **Payout cap:** 15 % of every payout is paid and the rest is burned, so miners together receive at most about 5 % of the
  subnet's emission (up to 1,069 alpha per window, the king up to 855). The rate does not rise by itself; a change is
  announced before the window it applies to opens. Details: [scoring policy](../scoring-policy.md), sections 3–5.
- The validator rents exactly the setup you declare, and a winning model has to run for many users, so choose one that
  can be rented in volume. On 2026-12-28 Lium had 31 free nodes with 1× RTX 5090 and 50 with 8×, but one with 4× and one
  with 2×: **build for 1 or 8 GPUs**. If no free node passes our checks, your evaluation waits for the next window (3
  days), as many windows as it takes, without penalty. Declare the smallest setup your model really needs: cost also enters the ranking (`0.015 · ln(cost / 1× RTX 5090)`).
- Several models good enough for the crown in one window are compared in commit order: a later one must clearly beat
  the earlier one (the duel rule, or a rank 0.10 higher). A better rank that loses such a tie duels the new king in
  the next window.
- One model per miner and window, and a pause after models without progress: §4.
- Two clear duel losses in a row put the coldkey on a 2-window cooldown (6 days); content suggesting a minor bans
  the coldkey for 10 windows (30 days).

## 6. What happens next

The validator publishes for every window — shown on [subnet.livedreams.ai](https://subnet.livedreams.ai) → Miners tab;
the raw files are public at `https://arena.livedreams.ai/windows/<id>/`:
- [`windows/queue.json`](https://arena.livedreams.ai/windows/queue.json) (not per window, refreshed every 10 minutes) — every commitment we have read: accepted and
  waiting, already evaluated, or invalid and why, with the miners' `uids`. **Check it about 15 minutes after you commit.** An invalid
  commitment does not use up your hotkey: fix it and commit again. An accepted one is final;
- `seed_commitment.json` — the hash of the window's secret seed, published before the cut-off and revealed
  in the bundle, so the validator cannot swap the calls after it has seen the models;
- `intake.json` — whether your artifact was taken, rejected (why) or carried over, and the commitments that were
  invalid (`invalid_commitments`);
- `report_cards/<hotkey>.md|json` — every gate value, what failed and how to fix it, your session scores, and for
  every request the caller's words, the score, the judge's note and the defects it saw;
- `leaderboard.json`, `window_bundle.json` — the decision anyone can recompute (`livecam verify-bundle`).

A failure on the validator's side (a slow or broken node, a provider outage) is never counted against you: the
node is replaced or your run carries over. Your failure counts only when it repeats on two nodes the validator
checked first ([scoring policy](../scoring-policy.md), section 6c).
