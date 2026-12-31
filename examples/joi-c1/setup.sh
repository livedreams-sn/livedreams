#!/usr/bin/env bash
# Joi C1-Avatar for a LiveCam test: runs as root in the validator's setup container (network on).
# Pins follow the project's own installer (skills/setup-joi-avatar-turbo/scripts/bootstrap.py).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/profile.conf"
# only the workspace stays writable for the serve user in the validator's sandbox
if [ "${LIVECAM_SANDBOX:-}" = 1 ]; then D=${SIM:-/root/sim}/data; else D=${LC_DATA:-/var/lib/docker/lcdata}; fi
R=$D/joi
SRC=$R/src
COMMIT=cf860e43271218f5876c626d09df2a1dc807246a
FA=flash_attn-2.8.3.post2+cu12torch2.8cxx11abiTRUE-cp311-cp311-linux_x86_64.whl
FA_SHA=92aabf18ecfcf5d620ac7fe97fafe88f83e714b7a790e4bf219dff4a404cfb38
mkdir -p "$D" "$R/models" "$R/cache" "$R/wheels"
cp -a "$HERE/warm" "$R/"
base64 -d "$HERE/warm/warm.png.b64" > "$R/warm/warm.png"  # validators do not fetch pictures from an adapter repository
stamp() { echo "[setup $(date +%H:%M:%S)] $*"; }
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv,noheader || true
free -g | sed -n 1,2p; nproc; df -h "$D" | tail -1; ldd --version | sed -n 1p
UV=$(command -v uv || echo /root/.local/bin/uv)
[ -x "$UV" ] || { curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null; UV=/root/.local/bin/uv; }
export UV_PYTHON_INSTALL_DIR=$R/python UV_CACHE_DIR=$R/uvcache UV_LINK_MODE=copy UV_HTTP_TIMEOUT=300
command -v git >/dev/null && command -v gcc >/dev/null && ldconfig -p | grep libnuma >/dev/null || {
  export DEBIAN_FRONTEND=noninteractive; apt-get update -qq; apt-get install -y -qq git gcc libnuma1 libgl1 libglib2.0-0 >/dev/null; }
if [ ! -d "$SRC/.git" ]; then
  git init -q "$SRC"; git -C "$SRC" remote add origin https://github.com/Tencent/Joi-C1-Avatar
  git -C "$SRC" fetch -q --depth 1 origin "$COMMIT"; git -C "$SRC" checkout -q FETCH_HEAD
fi
stamp "code at $(git -C "$SRC" rev-parse HEAD)"
PY=$R/venv/bin/python
[ -x "$PY" ] || "$UV" venv -q --python 3.11 "$R/venv"
pipi() { "$UV" pip install -q --python "$PY" "$@"; }
pipi "setuptools<81" wheel packaging ninja psutil
pipi "torch==2.8.0+cu128" "torchvision==0.23.0+cu128" --index-url https://download.pytorch.org/whl/cu128
pipi "triton==3.4.0"
pipi --only-binary=:all: --no-deps "comfy-kitchen==0.2.43"
pipi -r "$SRC/requirements/turbo.txt" "pydantic>=2.7"
[ -f "$R/wheels/$FA" ] || curl -sfL --retry 3 -o "$R/wheels/$FA" \
  "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post2/${FA//+/%2B}"
echo "$FA_SHA  $R/wheels/$FA" | sha256sum -c -
pipi --no-deps "$R/wheels/$FA"
stamp "python packages ready"
"$PY" -c "import torch,triton; from comfy_kitchen.backends import cuda as ck; assert torch.cuda.is_available() and ck._EXT_AVAILABLE; print(torch.cuda.get_device_name(0), torch.__version__, triton.__version__)"
export JOI_MODEL_ROOT=$R/models HF_HOME=$R/cache/hf HF_HUB_ENABLE_HF_TRANSFER=0 JOI_HF_MIRROR=off
cd "$SRC"
"$PY" "$HERE/prefetch.py" "$PROFILE" &   # parallel downloads into the installer's own staging directory
PF=$!
wait $PF || stamp "prefetch incomplete, the installer fetches the rest"
"$PY" run.py assets prepare --scope upload --profile "$PROFILE"
rm -rf "$R/models/.cache" "$R/uvcache" "$R/models/models/Qwen3-VL-32B-Instruct-Q4_K_M.gguf"
stamp "weights ready: $(du -sh "$R/models" | cut -f1)"
