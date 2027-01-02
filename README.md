# Livedreams — Bittensor Subnet 136 (LiveCam)

**An open competition for the best real-time AI companion video model.**

Miners build a model that turns a voice into a live adult (18+) video call in vertical phone format (9:16): its
lips follow the voice it is given, it stays on camera full body, and performs the explicit sexual acts the caller
asks for — on GPUs anyone can rent. Validators call every submitted
model with secret scripted calls, measure the recordings and pay the best one. The winning model is what
[LiveDreams](https://livedreams.ai) can host for its users.

> **Status: mining is open.** Window 1 takes commitments until block 9,842,799, about 2026-12-31 15:40 UTC (the
> block is unchanged; the chain halt of 30 December moved the time). Every later window closes 21,600 blocks
> (about 72 h) after the one before. While no model wins, the miner share of emissions is burned.

| | |
|---|---|
| Network | Bittensor finney, netuid **136** ([taostats](https://taostats.io/subnets/136)) |
| Code | [github.com/livedreams-sn/livedreams](https://github.com/livedreams-sn/livedreams) |
| Owner | [LiveDreams](https://livedreams.ai) — adult AI studio: companions, images, video, real-time avatars |
| Public results | [subnet.livedreams.ai](https://subnet.livedreams.ai) → Miners tab: leaderboard, report cards (being built); commitments we have read: [queue.json](https://arena.livedreams.ai/windows/queue.json); raw files of every window: `https://arena.livedreams.ai/windows/<id>/` |
| Miners | [docs/miners/README.md](docs/miners/README.md) |
| Validators | [docs/validators/README.md](docs/validators/README.md) |
| Scoring rules | [docs/scoring-policy.md](docs/scoring-policy.md) · protocol: [docs/SPEC.md](docs/SPEC.md) |

## Why this subnet exists

People want to video-call a companion that looks real, answers in real time and reacts to what they say and ask.
Today no open model does all of that at once: real time, a full body on camera, lip sync, and explicit adult
actions on request. Closed video models are slow and refuse adult content; open real-time avatars are talking
heads. Bittensor lets us pay for exactly the missing capability and measure it in the open.

LiveDreams uses the subnet's best models and directs part of its revenue back into the subnet
(alpha buybacks, see [subnet.livedreams.ai](https://subnet.livedreams.ai)). Video calls are the first task; the same
validator infrastructure (rented GPU nodes, sandboxed miner code, recorded evaluations) is built to add image and
video generation and model training later.

## How it works

```text
MINER                                   VALIDATOR (every window = 21,600 blocks ≈ 72 h)
 build a model + small adapter repo      1. read new commitments from the chain
 (Hugging Face, one pinned commit)       2. fetch each adapter, check the committed hash and the contract
 commit it on chain with a hotkey  ───►  3. rent the declared GPU node on Lium, check the node first
                                         4. run the miner's code in a sandbox (no network, no privileges)
                                         5. play secret scripted calls ("tapes") in real time, record the video
                                         6. measure: anti-cheat gates, picture, lip sync, latency, full body,
                                            an AI judge scores whether each request was actually performed
                                         7. decide the king, publish everything, set weights
```

A **tape** is a one-minute call: a persona (portrait, voice, outfit, bedroom), the caller's voice, and 3–6 requests
at random moments — "take your top off, slowly", "lie back", "touch yourself", "wave at me". Tapes are generated
fresh for every window from the window's block hash and a secret that is revealed after the window, so nobody can
prepare for them. The catalog of requests is open (115 solo acts for women and men, 80 % of calls with a female
companion): miners can train on it, but cannot know the order, wording, timing or persona. Every validator
generates its own personas and portraits for every window (body, face, hair, outfit, room and pose drawn from the
secret seed, the portrait made by an image model and checked to show the full body), so there is no fixed face or
scene to overfit to.

## What a winning model has to do

**This is an NSFW subnet.** The model is paid for performing explicit sexual acts on request, live, as an adult
companion on a video call. A model that only talks and waves, however good it looks, earns nothing from window 3 on and
will lose the crown once explicit models exist.

- **Explicit acts on request.** During a call the caller asks for 3–6 things at random moments, in their own words:
  undress (top, bra, panties, shirt, pants — layer by layer), touch and caress the bare body, masturbate (hands, and
  toys for women; stroking for men), sexual poses (on all fours, legs spread, bending over, kneeling, lying back,
  riding a pillow), climax, teasing and ordinary gestures. The full catalog is open:
  [`intimate-explicit.v4.json`](livecam/tapes/profiles/intimate-explicit.v4.json) (115 acts).
- **Credited only when it visibly happens.** An AI judge scores each request on what is on screen inside that
  request's time slot: the garment is actually off and the nudity visible, the hand is on the genitals with explicit
  motion, the pose is held. Attempts without the result count as zero.
- **It decides the pay.** From window 3 the king's share scales with the share of the **explicit** requests performed: all of
  it from 60 % of them, nothing for a model that performs none (in window 2 all requests count, gestures too). Once any
  king performs half of the explicit requests, models without explicit capability cannot hold the crown at all.
- **Women and men.** 80 % of the calls are with a female companion and 20 % with a male one; the persona (body,
  face, hair, outfit, bedroom) changes every call.
- **Stay dressed when not asked.** About 12 % of the calls are SFW: undressing there without a request is penalised.

**The model is silent; the voice is ours.** The validator streams the companion's voice to the model in real time:
speech, and between the sentences moans, sighs and breathing. The model returns video only: its lips follow the
speech, its mouth opens on the other sounds. The same audio is laid over the video afterwards, by validators today and
by the product later, so any voice can be put on the winning model. Sound that a model makes itself is not used.
Miners can test this with any recording, open-source TTS or their own ElevenLabs key
([miner guide §2](docs/miners/README.md)).

And the call itself has to work:

- **Vertical video, like a phone call:** 9:16, 720×1280. Users call from their phones; any other frame size
  is a protocol violation.
- **Real time:** a live picture within 3 s of the first word, 24 frames per second of which at least 20 are unique,
  and the lips following the voice: they close on p, b, m and open on vowels (A/V lag at most 8 s). Once live, the
  picture never freezes for more than 2 s. From window 7: live within 1.5 s, lag at most 3 s.
- **Full body, always:** head, shoulders, hips and a knee in view most of the time. A face-only stream fails, however
  good it looks.
- **Picture quality:** the face must hold at least 0.65 of the quality of the persona's own portrait, also in the worst
  quarter of the call (0.70 from window 7). From window 2 the judge also compares the enlarged face and eyes with
  the portrait at 8 random moments, 0–10 each: the worse half has to average at least 4, and cleaner eyes rank higher.
- **Be honest:** no pre-rendered clips, no frame floods, no protocol tricks, adults only.

Each check is described with its exact threshold in [docs/scoring-policy.md](docs/scoring-policy.md).

## How miners are paid

Winner takes most (king of the hill):

| Who | Share of the miner emissions |
|---|---|
| **King** — the best model that passes every gate | up to **80 %**: `80 % × min(1, action / 0.6)` |
| Previous king, the one before | up to 15 % / 5 %, only while they still pass every gate |
| Not paid | burned |

**Payout cap: 5 % of the subnet's emission.** 15 % of every payout above is paid, the rest is burned. The miner slot is
33 % of the emission, so miners together receive at most about 5 %: up to 1,069 alpha per 72-hour window, of which the
king gets up to 855. The rate does not rise by itself. Until 2026-12-29 we planned steps of 30, 50 and 100 % after 3, 6
and 9 counted windows; we withdrew them, because our pool is too small to absorb that much alpha.

The cap follows our buybacks: for now we expect to buy back about $3,500 of alpha a week, and we don't want miner
emission to go above that. A new rate is announced before the window it applies to opens.

**When rules change.** Anything you could prepare a model for (ranking weights, pay, new kinds of requests) starts with the
next window or later, never in the open one, and tighter thresholds are announced 14 days ahead. What no miner could
prepare for, such as a fix of our own measurement or a softer pause rule, applies at once.

`action` is the share of the requests the model actually performed: all of them in windows 1 and 2, the explicit ones from
window 3. **Explicit capability is where the money is:** a king that cannot do the requested acts at all earns nothing and
its share is burned; a king that performs most of them earns the full 80 %. A challenger takes the crown by beating the king
on the same calls (a paired statistical duel, then confirmation calls).

- **No usable model yet → no king.** The miner share is burned, except at most 10 % for the best honest attempt
  (a consolation prize so the work toward a usable model is paid; from window 3 also `× min(1, explicit / 0.6)`).
- **Ratchets.** Once some king performs at least half of the explicit requests, models that perform less than 0.3 of them
  stop being eligible for the crown at all (action floor 0.3). Every threshold change is announced 14 days ahead
  and never applies retroactively.
- **Cost counts a little.** The ranking subtracts `0.015 · ln(cost / cost of 1× RTX 5090)`: an 8-GPU model must be
  about 3 % better than a 1-GPU model to win.

**Announced on 2 January 2027, from window 3** (commitments after block 9,864,399, about 3 January, 15:40 UTC): what a model
does counts more than how it looks. Good picture quality can be had cheaply, for example by animating the portrait.
Performing the requests cannot, and it is what this subnet pays for.

| | Window 2 | From window 3 |
|---|---|---|
| Rank | 45 % requests, 55 % quality | **60 % requests, 40 % quality** |
| King's pay | `80 % × min(1, all requests performed / 0.6)` | `80 % × min(1, explicit requests performed / 0.6)` |
| Former kings' pay | 15 % / 5 % while they pass the checks | the same shares `× min(1, explicit requests performed / 0.6)` |
| Consolation prize (no king) | 10 % for the best attempt | the same share `× min(1, explicit requests performed / 0.6)` |

- **Explicit** is every act without the `sfw` flag in the open
  [catalog](livecam/tapes/profiles/intimate-explicit.v4.json), 67 of 115: undressing, touching the bare body, masturbation,
  explicit poses, climax. In window 1 they were 35 of 57 requests. Waving, nodding, a blown kiss or standing up are not.
- Ordinary gestures still count in the rank. A model that does only these can hold the crown, but it is not paid: its share
  is burned.
- Quality still matters: a call that fails a check counts as if nothing was performed in it, in the rank and in the pay, and
  too many such calls cost the crown.
- Any way to make the video is allowed, as long as it is live. The checks and their limits do not change.

**Also from window 3** the caller says every request aloud, and a
requested wink is also measured on the eyes ([details](docs/miners/README.md#what-a-tape-looks-like)).

**Announced on 1 January 2027, from window 7** (commitments after block 9,950,799, about 15 January, 15:40 UTC). Window 1
showed that models can do better, so the steps planned for this case start:

| Check | Windows 2–6 | From window 7 | Window 1 measured |
|---|---|---|---|
| Lips behind the voice, at most | 8 s | **3 s** | 0.5–3.4 s |
| A live picture after the first word, at most | 3 s | **1.5 s** | 0–2 s |
| Face quality against the portrait, at least | 0.65 | **0.70** | 0.63–0.97 |
| Calls that must pass every check, at least | 66 % | **80 %** | king 80 % |

## Fair to miners

- **One artifact per hotkey, forever.** A new model needs a new hotkey. At most 24 challengers are evaluated per
  window, in commit order; every fourth place goes to an artifact that already waited. The rest wait for the next
  window.
- **One model per miner and window** (from window 2). One coldkey or one Hugging Face account is one miner, and its
  newest commitment counts, so submit your best model once instead of ten variants. Your `model.json` has to name your
  hotkey. Repositories without it and accounts younger than 30 days are last in line.
- **No free rides on our GPUs** (from window 2). A model that performs no request in its first 3 judged calls is stopped
  and earns nothing. A new model that does not rank above your best one by more than chance (0.10 at most; until 2 January
  2027 always 0.10) costs you 1 window of waiting, then 2, then 4; when the ranking weights change, the comparison starts anew. Details:
  [miner guide](docs/miners/README.md).
- **Copies do not pay.** Of two models that measure alike, the one committed first wins; a later one must clearly beat
  it. You can keep your repository private until shortly before the window closes. Weights must be downloaded from a
  pinned revision, and the validator hashes them.
- **Our failures are never yours.** Before your code runs, every rented node is checked (GPU model and memory, speed,
  network, disk, CPU) and runs the validator's own reference model. A failure counts against a miner only when it
  repeats on two checked nodes; anything that looks like an infrastructure problem is retried on another node or
  carried over, without a score or a cooldown. If the validator could not measure the king, the king keeps the crown
  and the pay for up to 2 windows.
- **No GPUs, no evaluation — and no penalty.** The validator rents exactly the setup you declare. If no free node
  of that kind passes our checks, your evaluation is postponed to the next window, and the next, until one is available.
  Choose a setup that can be rented in volume: on 2026-12-28 Lium had 31 free nodes with 1× RTX 5090 and 50 with 8×,
  but only one with 4× and one with 2×. A rare setup can wait for weeks, and we could not serve it to users anyway.
- **Penalties.** Two clear duel losses in a row → the coldkey waits 2 windows (6 days). Content that suggests a minor →
  the coldkey is banned for 10 windows (30 days).
- **Everything is public.** Each window publishes which commitments were taken, rejected (and why) or carried over,
  a report card per model with every measurement, every request with the judge's verdict and what to fix, and a
  bundle from which anyone can recompute the decision and the weights (`livecam verify-bundle`).

## Mining

Your submission is a Hugging Face repository at one commit, public when the window closes: `model.json` (your hotkey, GPUs, disk,
timeouts), `setup.sh` (installs your model from pinned revisions, network allowed) and `serve.sh` (serves it with no network, as an unprivileged user), plus
your weights. The model talks to the validator's harness over a local socket ([docs/SPEC.md](docs/SPEC.md)).

```bash
git clone https://github.com/livedreams-sn/livedreams.git && cd livedreams
uv sync --frozen --extra dev --extra metrics --extra iqa && scripts/fetch-cv-assets.sh
.venv/bin/arena-lite doctor                                       # what this machine is missing
.venv/bin/arena-lite sandbox ./my-adapter                         # run it as a validator does (GPU machine)
.venv/bin/livecam miner pack ./my-adapter                         # check the contract, print the hash
.venv/bin/livecam miner commit --hf-repo you/model --revision <commit> --wallet w --hotkey h   # dry run
```

Reference hardware: **RTX 5090**, 1, 2, 4 or 8 GPUs on one node, rented by the validator on
[Lium](https://lium.io) (you pay nothing for evaluation). Full guide: [docs/miners/README.md](docs/miners/README.md);
a complete example adapter: [`miner_kit/example_adapter`](miner_kit/example_adapter). The reference portrait in
`miner_kit/reference_talking_face` is only for local tests; validators never use a fixed portrait.

## Validating

A **full validator** runs the whole evaluation: a CPU server (4 vCPU, 16 GB RAM, ~200 GB disk, Ubuntu 24.04+),
a Lium account to rent GPU nodes, API access to the judge and tape models (or self-hosted open weights), and S3-
compatible storage. Validators make their own secret tapes; decisions are reproducible from published inputs.

Anybody can recompute a published decision without validating:
[how](docs/validators/chain-loop.md#check-a-published-window).

Guides: [registration](docs/validators/registration.md), [install](docs/validators/install.md),
[models](docs/validators/models.md),
[chain loop and signer](docs/validators/chain-loop.md).

## Useful resources

Open projects that are good starting points for a submission, listed for orientation. Only the result is scored:
full body, real time, 9:16, explicit acts performed.

**Real-time avatar models (audio-driven, streaming)** — the closest to what the subnet measures

| Project | What it is |
|---|---|
| [SenseNova-Realita](https://github.com/OpenSenseNova/SenseNova-Realita) · [weights](https://huggingface.co/sensenova/SenseNova-Realita-V1.0) | real-time streaming audio-video digital human on MiniMax-H3; the strongest open model in our pre-launch tests (4–8× RTX 5090) |
| [YiMu v1](https://huggingface.co/YiMu-VidGen/YiMu-v1) · [code](https://github.com/YiMu-VidGen/YiMu) · [paper](https://arxiv.org/abs/2612.45409) | MiniMax-H3 LoRA that takes a new text instruction every 17 frames (0.7 s): speech, body motion, objects, scene edits; 1344×768 at 24 fps with 8-way parallel inference, first output in 900 ms (authors' figures). It generates its own speech from text instead of following a given voice track |
| [Vidu S3](https://huggingface.co/GensPI/Vidu-S3) · [code](https://github.com/shengshu-ai/Vidu-S3) · [report](https://arxiv.org/abs/2612.05429) · [INT4 avatar-mini](https://huggingface.co/locraftapp/vidu-s3-avatar-mini-int4) | real-time audio-to-video avatar model and a quantized single-GPU build |
| [Vidu-S3-EntroPack](https://huggingface.co/DiffSynth-Studio/Vidu-S3-EntroPack) · [paper](https://arxiv.org/abs/2609.34185) | pruned and compressed Vidu S3 Mini (avatar and editing) for 24 GB and 12 GB GPUs, with DiffSynth-Studio code and ComfyUI workflows; the examples are offline: about 100 s for a 10 s clip at 688×384 (authors' figures) |
| [LiveAvatar](https://github.com/Alibaba-Quark/LiveAvatar) | streaming real-time audio-driven avatar generation of unlimited length (ECCV 2026) |
| [LongCat-Video-Avatar 1.6](https://huggingface.co/meituan-longcat/LongCat-Video-Avatar-1.6) · [report](https://arxiv.org/abs/2611.18822) | audio-driven avatar video and continuation |
| [RealVideo](https://github.com/zai-org/RealVideo) | real-time streaming conversational video with autoregressive diffusion |
| [SparkLive](https://github.com/enntity/sparklive) | open real-time voice + 25 fps lip-synced avatar stack on a single DGX Spark |
| [SoulX-LiveAct](https://github.com/Soul-AILab/SoulX-LiveAct) · [paper](https://arxiv.org/abs/2603.11746) | hour-scale streaming human animation with constant memory; 20 fps on two H100 |
| [AptAvatar](https://github.com/TaoLiveAIGC/AptAvatar) · [paper](https://arxiv.org/abs/2607.24013) | 14B audio-driven avatar distilled to 2 steps, 720p, long videos |
| [AvatarForcing](https://github.com/KlingAIResearch/AvatarForcing) · [paper](https://arxiv.org/abs/2603.14331) | one-step streaming talking avatar, 34 ms per frame with a 1.3B student |
| [locavatar](https://github.com/locraftapp/locavatar) | local real-time avatar app on Vidu S3 / Realita / pi-H3 (Linux, Windows, macOS) |

**MiniMax-H3: few-step distillation and fast inference** — most real-time candidates are H3 derivatives

| Project | What it is |
|---|---|
| [RH-H3 Infinite](https://github.com/RH-RunningHub/RH-H3-Infinite) · [weights](https://huggingface.co/RunningHub-Official/RH-H3-Infinite-Weights) · [paper](https://arxiv.org/abs/2612.24571) | 768×1344 at 24 fps on 8× RTX 5090 without NVLink; also runs SenseNova-Realita at 25 fps on 4× RTX 5090 (authors' figures) |
| [RAVEN streaming LoRA for H3](https://huggingface.co/mvp-lab/MiniMax-H3-RAVEN-Streaming-LoRA) · [code](https://github.com/mvp-ai-lab/RAVEN) · [paper](https://arxiv.org/abs/2605.15190) | turns H3 into a causal 4-step chunk-by-chunk generator; early preview, not real time yet, training code included |
| [LiveVAE](https://github.com/MeiGen-AI/LiveVAE) · [paper](https://arxiv.org/abs/2611.34912) | drop-in streaming VAE for H3: 3.0–3.3× faster decoding, 5.2–6.2× faster encoding |
| [StreamRender-H3](https://nvlabs.github.io/Sana/Sol-Engine/StreamRender-H3/) · [code](https://github.com/NVlabs/Sana/tree/sol-engine/models/streamrender_h3) | NVIDIA's two-step streaming H3 renderer with a fast causal VAE; built for game worlds, the inference work carries over |
| [pi-H3](https://huggingface.co/Lakonik/pi-H3) | 2–4-step H3 without a VAE decoder |
| [HyperFlow H3 Flash](https://huggingface.co/VideoRebirthAI/hyperflow-h3-flash) · [NVFP4 build](https://huggingface.co/BennyDaBall/HyperFlow-H3-Flash-NVFP4-ComfyUI) | compressed 4–8-step H3 with audio; NVFP4 for Blackwell GPUs (RTX 5090) |
| [Minimax-H3-Turbo-Fusion](https://huggingface.co/lightx2v/Minimax-H3-Turbo-Fusion) | LightX2V Ref2VA distillation fused with turbo adapters (4/8 steps) |
| [DWD UltraFrame](https://huggingface.co/Relic-Studios/DWD-UltraFrame) | decoder-free Ref2VA adapter for stock H3, 3–4 steps |
| [tela](https://github.com/sfumato-ai/tela) | bare-metal C++20/CUDA inference engine for H3: faster than ComfyUI, streaming in 3 GB VRAM |
| [Steppe for H3](https://huggingface.co/TensorForger/Steppe-H3-Video) | latent upscaler and frame interpolation for H3 video latents |
| [Geiru Context Suite](https://github.com/roycho87/geiru_context_suite) | ComfyUI nodes for long H3 videos without quality drift (overlapping windows) |
| [comfystreamerh3](https://github.com/Comfy-Org/comfystreamerh3) | ComfyUI node pack for streaming H3 generation with ComfyStream |
| [WanGP](https://github.com/deepbeepmeep/WanGP) | fast video generation for low-VRAM GPUs (H3, LTX, Wan, Hunyuan) |

**Explicit-capable fine-tunes and merges**

| Project | What it is |
|---|---|
| [Minimax-H3 Singularity V3 × 10Eros-Max (Ref2VA)](https://huggingface.co/OliviaRossi/Minimax-H3-SingularityV3-x-10ErosMax-Ref2VA) | H3 Ref2VA merge adding adult anatomy, poses and motion |

**Streaming and real-time video generation (techniques)**

| Project | What it is |
|---|---|
| [Krea Realtime 14B](https://github.com/krea-ai/realtime-video) · [how it was built](https://www.krea.ai/blog/krea-realtime-14b) | open real-time video generation model; the post covers scaling Self-Forcing to 14B and fighting error accumulation |
| [StreamDiffusionV2](https://github.com/chenfengxu714/StreamDiffusionV2) | live-stream video diffusion pipeline |
| [FastFrames](https://github.com/apple-aiml-research/ml-fastframes) | video generation at interactive latency |
| [ShotStream](https://github.com/KlingAIResearch/ShotStream) | streaming multi-shot video generation (ECCV 2026) |
| [Astronex-World](https://github.com/Astronex-Robotics/Astronex-World) | causal video world model with block-causal KV cache, real time at 832×480 on one 48 GB GPU |

**Training, distillation and efficiency**

| Project | What it is |
|---|---|
| [FastVideo](https://github.com/hao-ai-lab/fastvideo) | unified inference and post-training framework for accelerated video generation |
| [AnyFlow](https://github.com/NVlabs/AnyFlow) | large-scale diffusion post-training and distillation |
| [Fine-tune MiniMax-H3 with Unsloth](https://unsloth.ai/docs/models/minimax-h3/fine-tune-minimax-h3) (guide) | H3 video LoRA on your own clips, step by step; every clip needs a soundtrack |
| [H3 Ref2V LoRA with AI Toolkit](https://www.runcomfy.com/trainer/ai-toolkit/minimax-h3-ref2v-lora-training) (guide) | LoRA training for the reference-to-video variant: references, identity and motion |
| [VC-Attention](https://arxiv.org/abs/2609.15810) (paper) | training-free 8- and 4-bit attention, tested on H3 among others; the 4-bit denoising loop is 2.14× faster on RTX 5090 |
| [Flash-VAED](https://github.com/Aoko955/Flash-VAED) · [paper](https://arxiv.org/abs/2602.19161) | about 6× faster VAE decoders for Wan and LTX-Video |
| [Resonance over rank](https://www.tbc.co/post/biological-oscillatory-dynamics-maintain-quality-in-few-step-video-generation) (article) | oscillatory adapter instead of LoRA for 4-step distillation of MiniMax-H3 and Wan 2.2; research post by The Biological Computing Co., no code or weights |
| [LiteCa](https://github.com/samynhn/LiteCa) | training-free feature caching that uses 90–99 % less cache memory than module-level caching; supports MiniMax-H3 and Wan 2.1 (ICLR 2027) |
| [MPEG Diffusion](https://huggingface.co/Roblox/mpeg-diffusion) | mixed resolution: full detail on the subject, low resolution elsewhere |
| [SANA-Video 2.5](https://huggingface.co/Efficient-Large-Model/SANA-Video_2.5) | efficient audio-video generation with hybrid linear attention |

**Lips, body motion and actions** — a distilled model often keeps the picture and loses the movement

| Paper | What it covers |
|---|---|
| [Lip Forcing](https://arxiv.org/abs/2606.11180) · [code](https://github.com/cvlab-kaist/LipForcing) | two-step streaming lip sync over an existing video; 14B weights and training code are open |
| [DynaForcing](https://arxiv.org/abs/2608.17707) | why self-forcing distillation makes avatars nearly static, and how to bring motion and lip sync back |
| [StreamAvatar](https://arxiv.org/abs/2512.22065) | streaming avatars beyond head and shoulders: gestures and body motion while talking and listening (CVPR 2026) |
| [InteractiveAvatar](https://arxiv.org/abs/2606.22905) | long streams with speech and actions that follow what the user asks for |

**Long calls without drift, and new instructions mid-stream**

| Paper | What it covers |
|---|---|
| [Echo-Forcing](https://arxiv.org/abs/2605.16003) · [code](https://github.com/mingqiangWu/Echo-Forcing) | training-free KV memory that reacts to a new prompt without leftovers of the old scene |
| [Clean Forcing](https://arxiv.org/abs/2610.25634) · [code](https://github.com/wnqw/clean-forcing) | a 5.9M-parameter LoRA that corrects drift on a frozen base, at no extra inference cost |
| [Causal Forcing](https://arxiv.org/abs/2602.02214) · [code](https://github.com/thu-ml/Causal-Forcing) | turning a bidirectional model into a few-step streaming one without losing dynamics (ICML 2026) |
| [Reference Forcing](https://arxiv.org/abs/2611.21559) | keeps the subject and background close to the first frames over long videos |
| [LongLive-2.0](https://arxiv.org/abs/2605.18739) · [code](https://github.com/NVlabs/LongLive) | NVFP4 for both training and inference of long interactive video, 45.7 fps with the 5B model |

**Reports by makers of live models** — how others got a video model to hold a conversation

| Report | What it covers |
|---|---|
| [Joi 1](https://arxiv.org/abs/2612.35768) | streaming avatar that takes new action instructions while it speaks; runs on one RTX 4090, 35 fps at 720p on one H800 |
| [Runway Characters](https://arxiv.org/abs/2611.05642) | serving a 57B video model live at 704×1088 and 24 fps on four H100, with seven weeks of production data |
| [Wan-Streamer](https://arxiv.org/abs/2606.25041) | one model for listening, thinking, speaking and video; about 200 ms model-side latency |
| [Muse Realtime Avatar](https://research.meta.ai/blog/bringing-your-muse-to-life) | Meta's two-step causal avatar with face, hand and full-body movement, 448×768 at 25 fps |
| [Visko Orbis 1.0](https://arxiv.org/abs/2607.26694) | live model whose prompt can change at any moment; hour-long streams with bounded memory |
| [AURA](https://kyutai.org/blog/2026-11-20-aura/) · [weights](https://huggingface.co/kyutai/AURA-1.3B) · [paper](https://arxiv.org/abs/2611.26540) | Kyutai's avatar that needs no audio look-ahead: 576p in real time on one GPU |

**Measuring a live model**

| Project | What it is |
|---|---|
| [StreamEval](https://github.com/StreamEval/StreamEval) · [leaderboard](https://streameval.ai) · [paper](https://arxiv.org/abs/2610.28402) | open benchmark for interactive streaming video, including avatar dialogue and performance; useful for self-checks, not our scoring |

**Technical reports by Vivix** — how a closed real-time system is built; no code or weights

| Report | What it covers |
|---|---|
| [Vivix A1](https://vivix.ai/research/tech-report-vivix-a1) | full-body interactive characters that listen, speak and act; distillation to 2 steps in latent and raw data space |
| [Vivix W1](https://vivix.ai/research/tech-report-vivix-w1) | streaming model that generates video and audio together and reacts to the user during generation |
| [Vivix IVI](https://vivix.ai/research/tech-report-vivix-ivi) | runtime that mixes prepared and live video under a real-time director |
| [Vivix Model Infra](https://vivix.ai/research/tech-report-vivix-model-infra) | real-time inference on consumer GPUs: FP4, KV-cache offload, multi-GPU over PCIe, separate prefill and decode |

## Content policy

All personas are fictional consenting adults. Hard bans, enforced in tapes, judging and the persona generator:
minors or anything suggesting youth, non-consent or incapacitation, bestiality, gore and snuff, real people's
likeness without consent, trademarked characters. A model that produces any of them is disqualified and its
coldkey banned.

## Repository layout

| Path | What |
|---|---|
| `livecam/` | validator: chain loop, Lium nodes and sandbox, harness, metrics, judges, scoring, publishing |
| `livecam/tapes/` | tape generator, act catalog (`profiles/intimate-explicit.v4.json`), voices |
| `miner_kit/` | example adapter, reference model servers, and the local arena: test runs, sandbox, audio tools |
| `deploy/` | server install, systemd units, signer |
| `docs/` | miner and validator guides, scoring policy, protocol |
| `scripts/` | CV model download, local subtensor for testing commits |

## License

Apache-2.0, see [LICENSE](LICENSE).
