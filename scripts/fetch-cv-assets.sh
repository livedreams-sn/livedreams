#!/usr/bin/env bash
# Download the CV model files used by `livecam.metrics.recording.analyze_recording` into the CV asset cache.
#
#   scripts/fetch-cv-assets.sh [DIR]
#
# DIR defaults to the `cv_assets_dir` setting (env LIVECAM_CV_ASSETS_DIR, else ~/.cache/livecam/cv-assets).
# Every file is pinned by SHA-256: the metrics are calibrated on these exact weights, so a changed upstream file
# fails loudly instead of silently shifting gate values. Binaries are never committed to git.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DIR="${1:-}"
if [[ -z "$DIR" ]]; then
  if [[ -x "$ROOT/.venv/bin/python" ]]; then
    DIR="$(cd "$ROOT" && .venv/bin/python -c 'from livecam.common.config import load_settings; print(load_settings().cv_assets_dir)' 2>/dev/null || true)"
  fi
  DIR="${DIR:-${LIVECAM_CV_ASSETS_DIR:-$HOME/.cache/livecam/cv-assets}}"
fi
DIR="${DIR/#\~/$HOME}"
mkdir -p "$DIR/pyiqa" "$DIR/aligner"

sha256() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

fetch() {  # fetch <relative path> <sha256> <url>
  local dst="$DIR/$1" want="$2" url="$3"
  if [[ -s "$dst" && "$(sha256 "$dst")" == "$want" ]]; then
    echo "ok      $1"
    return
  fi
  curl -sfL --retry 3 -o "$dst.part" "$url"
  local got
  got="$(sha256 "$dst.part")"
  if [[ "$got" != "$want" ]]; then
    rm -f "$dst.part"
    echo "error   $1: sha256 $got != pinned $want (upstream changed? recalibrate before updating the pin)" >&2
    exit 1
  fi
  mv "$dst.part" "$dst"
  echo "fetched $1"
}

MP=https://storage.googleapis.com/mediapipe-models
ZOO=https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models
IQA=https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/main

fetch face_landmarker.task 64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff \
  "$MP/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
fetch pose_landmarker_full.task 4eaa5eb7a98365221087693fcc286334cf0858e2eb6e15b506aa4a7ecdcec4ad \
  "$MP/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"
fetch face_detection_yunet_2023mar.onnx 8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4 \
  "$ZOO/face_detection_yunet/face_detection_yunet_2023mar.onnx"
fetch face_recognition_sface_2021dec.onnx 0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79 \
  "$ZOO/face_recognition_sface/face_recognition_sface_2021dec.onnx"
fetch pyiqa/cfanet_nr_koniq_res50-9a73138b.pth 9a73138beb3748dd6a83365610ac88fa1cd53225342c77fc9ed44a3be461354c \
  "$IQA/cfanet_nr_koniq_res50-9a73138b.pth"
fetch pyiqa/musiq_koniq_ckpt-e95806b9.pth e95806b9eae5f3814c410f574ba8e552362bd5bc63d758ed5b97860f5d6185aa \
  "$IQA/musiq_koniq_ckpt-e95806b9.pth"
# letter alignment of the voice for the lip gate (torchaudio MMS_FA, 1.2 GB)
fetch aligner/model.pt 20ef12963ab4924bef49ac4fc7f58ad5da2ee43b2c11bc8c853c9b90ecdbc680 \
  https://dl.fbaipublicfiles.com/mms/torchaudio/ctc_alignment_mling_uroman/model.pt

echo "CV assets ready in $DIR"
