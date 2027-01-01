# Models a full validator runs

Source of truth: [`livecam/validator-manifest.json`](../../livecam/validator-manifest.json) (`livecam validator
manifest --json`). `livecam validator manifest --check` fails when the manifest and the code disagree.

Two consensus levels:

- **must_match** — changes scores directly: the three judges, the CV models, the scoring policy, the node-probe
  reference. A different model, revision, quantisation or sampling parameter makes your weights diverge from other
  validators. Use exactly what is listed.
- **tape_generation** — builds your private test tapes (dialogue, persona portraits, voices). Every full validator
  makes its own secret tapes, so these only need to match for comparable difficulty. A substitute changes what the
  miners face, not how they are scored, but stay on the listed models unless you have a reason.

## Summary

| Role | Model id | Weights | Precision | Input | API style | Consensus |
|---|---|---|---|---|---|---|
| tape dialogue LLM | `deepseek-v4-1-flash` = `deepseek-ai/DeepSeek-V4.1-Flash` | open | FP8 | text | OpenAI chat completions | tape_generation |
| persona portraits | `qwen-image-3` | unverified (earlier Qwen-Image releases are open) | provider default | text prompt + seed | Venice `/image/generate` | tape_generation |
| TTS | `eleven_v4_turbo` + Voice Library voices (`voices.v2.json`) | **closed, ElevenLabs only** | — | text per line | ElevenLabs text-to-speech | tape_generation |
| judge tier 1 | `qwen-4-35b-a3b` = `Qwen/Qwen4-35B-A3B-FP8` | open | FP8 | video ≤ 39.5 s + spec | OpenAI chat completions, `video_url` part | must_match |
| judge tier 2 | `gemini-3-5-flash-lite` | **closed** (Google; resold by Venice, OpenRouter) | — | video ≤ 39.5 s + spec; one image per call (face close-ups) | OpenAI chat completions, `video_url` and `image_url` parts | must_match |
| judge tie-break | `nvidia-nemotron-3-5-super-vl-120b-a12b` | **open weights** (NVIDIA Nemotron 3.5 Super VL, NVFP4; Venice, or self-host) | — | video ≤ 39.5 s + spec | OpenAI chat completions, `video_url` part | must_match |
| CV: face landmarks | MediaPipe Face Landmarker float16 v1 (`face_landmarker.task`) | open | as published, CPU | frames | local | must_match |
| CV: pose | MediaPipe Pose Landmarker Full float16 (`pose_landmarker_full.task`) | open | as published, CPU | frames | local | must_match |
| CV: face detection | OpenCV Zoo YuNet 2023mar | open | fp32 CPU | frames | local | must_match |
| CV: identity | OpenCV Zoo SFace 2021dec | open | fp32 CPU | face crops | local | must_match |
| CV: face IQA | TOPIQ-NR (CFANet, KonIQ, ResNet-50) via pyiqa 0.1.17 | open | fp32 CPU | face crops | local | must_match |
| CV: frame IQA | MUSIQ (KonIQ) via pyiqa 0.1.17 | open | fp32 CPU | frames | local | must_match |

The CV files are fetched and SHA-256-checked by `scripts/fetch-cv-assets.sh` (hashes also in the manifest). The
judge calls use temperature 0, seed 7, `response_format: json_object`, max 16384 tokens, clips cut to ≤ 39.5 s
windows and passed through the anti-adversarial preprocessing (secret crop, colour jitter, CRF re-encode).

## Judges

The cascade (`livecam.judges.v3.JudgeV3Cascade`): tier 1 answers every judged window; tier 2 confirms every
positive outcome for the miner (so a white-box attack on the open tier-1 weights alone cannot pass a clip), every
directive scored ≥ 3, disagreements and a seeded 10 % audit; when tier 1 and tier 2 disagree on the visual gate,
the tie-break model votes (2 of 3). A request earns credit (score ≥ 6) only when two judges see it: tier 1 and
tier 2 take the lower score when they agree; when only one of them credits the request, the tie-break model votes
and the middle of the three scores counts (from window 2; in window 1 the weaker tier 1 alone denied 19 credits). From window 3
a requested wink the judges did not credit is also measured on the eye landmarks (`livecam/judges/mimic.py`). A judge API error is a judge failure (the session is re-judged or excluded),
never a miner failure.

### Self-hosting judge tier 1 (`Qwen/Qwen4-35B-A3B-FP8`)

```bash
# 1x RTX PRO 6000 96 GB or 1x H100 80 GB; or 2x RTX 5090 with --tensor-parallel-size 2
pip install vllm   # a release that lists Qwen4 (video input) among its supported models
vllm serve Qwen/Qwen4-35B-A3B-FP8 \
  --served-model-name qwen-4-35b-a3b \
  --max-model-len 65536 \
  --limit-mm-per-prompt '{"video": 1}' \
  --port 8000
# then, in .env (without the comment)
LIVECAM_JUDGE_TIER1_BASE_URL=http://<gpu-host>:8000/v1     # ends in /v1: the judge adds /chat/completions itself
LIVECAM_JUDGE_TIER1_MODEL=qwen-4-35b-a3b
```

SGLang works the same way (`python -m sglang.launch_server --model-path Qwen/Qwen4-35B-A3B-FP8 --served-model-name
qwen-4-35b-a3b`). Keep the FP8 checkpoint: a BF16 or 4-bit build is a different judge and its verdicts drift.
Keep the server private (no public port) or put an API key in front of it.

### Tier 2 and tie-break

Tier 2 `gemini-3-5-flash-lite` is a closed model (it cannot be self-hosted) and is served by several resellers
(Venice `gemini-3-5-flash-lite`, OpenRouter `google/gemini-3.5-flash-lite` — check the slug in their catalogue —
and Google AI Studio / Vertex behind an OpenAI-compatible gateway). The tie-break `nvidia-nemotron-3-5-super-vl-120b-a12b`
(open weights, since 2026-12-21; replaced the closed `qwen-3-8-flash`) is served by Venice or self-hosted (see the
manifest's `self_host`). The provider must accept explicit content about adults (no content
filter): a refusal is a judge failure, it never fails a miner, but too many of them void the window.

### Second-provider routes (`OPENROUTER_API_KEY`)

With `OPENROUTER_API_KEY` set the cascade adds the open-weight judges on OpenRouter as fallbacks: tier 1
`qwen/qwen4-35b-a3b` (tried when the tier-1 call fails) and `nvidia/nemotron-3.5-super-vl`. These routes pin the
benched quantization through OpenRouter provider routing (`quantizations: fp8` / `nvfp4`) and send prompts only to
providers that do not keep them (`data_collection: deny`). A tie-break is never cast by the model that already
answered on another provider.

**Do not count on OpenRouter for tier 2.** The cascade also tries `google/gemini-3.5-flash-lite` there, but Google may
refuse this kind of content from an OpenRouter account (HTTP 403, "violation of provider Terms Of Service"); we have
seen this happen. The Nemotron route then answers in its place. For a real second source of tier 2 point
`LIVECAM_JUDGE_TIER2_*` at a provider that you have tested with explicit content.

## Tape generation

Scoring windows accept only the listed model ids. `LIVECAM_DIALOGUE_MODEL` and `LIVECAM_PORTRAIT_MODEL` must stay
`deepseek-v4-1-flash` and `qwen-image-3`; another id stops the window with `NonStandardModelError`. A provider that
uses another name for the same model needs an alias on your side (`--served-model-name` in vLLM, a model alias in
LiteLLM or another gateway).

### Dialogue LLM (`deepseek-ai/DeepSeek-V4.1-Flash`)

One short chat-completions call per tape (temperature 0.7, max 2048 tokens). Any OpenAI-compatible provider serving
this model without an adult-fiction filter works. Self-hosting is possible but rarely worth it: the model is a
~552B-parameter MoE in FP8 (≈ 560 GB of weights, 8× H200 / B200 class):

```bash
vllm serve deepseek-ai/DeepSeek-V4.1-Flash --tensor-parallel-size 8 --max-model-len 32768 \
  --served-model-name deepseek-v4-1-flash
```

### Persona portraits (`qwen-image-3`)

1280×720 full-body portraits (`safe_mode` off, fictional adults only; checked with the pose model). The request
shape today is Venice's `/api/v1/image/generate` (JSON with `model`, `prompt`, `negative_prompt`, `width`,
`height`, `seed`, `format`, answer `{"images": ["<base64>"]}`). To self-host, serve the same Qwen-Image release with diffusers
or ComfyUI on one RTX 5090 / RTX PRO 6000 behind a small adapter that speaks this shape. Confirm on Hugging Face
that this exact release is published before planning it.

### TTS (`eleven_v4_turbo`) — closed, single vendor

ElevenLabs is the only source of this model and of the persona voices (Voice Library ids in
`livecam/tapes/profiles/voices.v2.json`: female and male companion pools, male and female caller pools; the
tape profile `intimate-explicit@4` draws 80 % women and 20 % men as personas; from window 3 `intimate-explicit@5`, the same
acts and personas with the caller's requests spoken aloud; the generator picks the profile by the window id). Nonverbal sounds (moans, sighs,
breathing) are separate clips in the persona's voice with exact labels; lip-sync is not scored over them.

An open alternative is implemented: Qwen3-TTS 12Hz 1.7B (`Qwen/Qwen3-TTS-12Hz-1.7B-Base`, vLLM-Omni, one RTX 5090
serves ~100 voices; `livecam tapes generate --tts qwen3`). It is not the reference: tapes sound different, so miners
face different audio. Use it only if ElevenLabs is unavailable to you, and say so in your validator description.

## Storage, GPU nodes, chain

Not models, but required: any S3-compatible store (presigned GET/PUT), any GPU provider meeting the hardware class
and the [`NodeProvider`](node-providers.md) contract, any subtensor endpoint. The GPU price oracle for the cost term
is Lium's public stats feed (no key), archived per window and frozen into every bundle, so every validator uses the
same public numbers.
