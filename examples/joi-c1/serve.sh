#!/usr/bin/env bash
# Joi engine (py3.11, GPU) in the background, LiveCam protocol server in the foreground; the socket appears only after
# the weights are loaded and the warm-up has run.
set -euo pipefail
exec < /dev/null
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/profile.conf"
SIM=${SIM:-/root/sim}
# only the workspace stays writable for the serve user in the validator's sandbox
if [ "${LIVECAM_SANDBOX:-}" = 1 ]; then D=${SIM:-/root/sim}/data; else D=${LC_DATA:-/var/lib/docker/lcdata}; fi
R=$D/joi
mkdir -p "$R/ipc" "$R/portraits" "$R/cond" "$R/stats" "$SIM/out/adapter_stats"
rm -f "$R/ipc/engine.sock"
export CUDA_VISIBLE_DEVICES=0  # one card does all the work
export PROFILE JOI_SRC=$R/src JOI_MODEL_ROOT=$R/models ENGINE_SOCK=$R/ipc/engine.sock WARM_DIR=$R/warm
export JOI_CONDITION_CACHE=$R/cond JOI_CONDITION_RAM_MIB=2048 HF_HUB_OFFLINE=1 ENGINE_STATS_DIR=$SIM/out/adapter_stats
mkdir -p "$R/triton"; export TRITON_HOME=$R/triton TRITON_CACHE_DIR=$R/triton/cache
export TORCHINDUCTOR_CACHE_DIR=$R/triton/inductor JOI_RECAVSR720_MODE=${JOI_RECAVSR720_MODE:-5090d} JOI_WS_VIDEO_CPU=${JOI_WS_VIDEO_CPU:-0} JOI_WS_AUDIO_CPU=${JOI_WS_AUDIO_CPU:-0}
export JOI_OFFLOAD_NONSTREAM=${JOI_OFFLOAD_NONSTREAM:-0}  # keep the prompt modules on the GPU: a live prompt costs no transfer
export PORTRAITS=$R/portraits STATS_DIR=$SIM/out/adapter_stats PYTHONUNBUFFERED=1
LIMIT=$(cat /sys/fs/cgroup/memory.max 2>/dev/null || echo max)
[ "$LIMIT" = max ] && LIMIT=$(awk '/MemTotal/{printf "%d",$2*1024}' /proc/meminfo)
if [ "$LIMIT" -ge 75000000000 ]; then export JOI_QWEN_RESIDENT=${JOI_QWEN_RESIDENT:-on}; else export JOI_QWEN_RESIDENT=off; fi
export JOI_QWEN_CPU_DTYPE=bf16  # same format as the GPU pass, whose keys and values the CPU encoder continues
export JOI_QWEN_THREADS=${JOI_QWEN_THREADS:-$(( $(nproc) > 48 ? 32 : ($(nproc) * 9 / 20) ))}
echo "[serve] profile=$PROFILE memory_limit=$LIMIT resident=$JOI_QWEN_RESIDENT threads=$JOI_QWEN_THREADS cpus=$(nproc)"
"$R/venv/bin/python" "$HERE/engine_worker.py" > "$SIM/out/engine.log" 2>&1 &
ENGINE=$!
export ENGINE_PID=$ENGINE
cd "$SIM/code"
"$SIM/hvenv/bin/python" "$HERE/protocol_server.py" &
SERVER=$!
trap 'kill $ENGINE $SERVER 2>/dev/null' TERM INT
wait -n "$ENGINE" "$SERVER" || true
echo "[serve] engine or protocol server exited; stopping the model" >&2
tail -n 30 "$SIM/out/engine.log" >&2 || true
kill "$ENGINE" "$SERVER" 2>/dev/null || true
exit 1
