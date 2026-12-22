#!/usr/bin/env bash
# Server-side, idempotent: system packages, service user, data dirs, Python 3.12 venv synced to uv.lock,
# CV assets, the service user's SSH key for Lium pods, systemd units, logrotate, `livecam-status`.
# Called by deploy/install.sh; can be re-run by hand as root: bash /opt/livecam-validator/deploy/bootstrap.sh
#   --links-only   only (re)create data links and units (after a code-only sync)
# LIVECAM_MODE=follower installs the CPU-only follower (auditor) instead: core package, no GPU/CV/API deps,
# units livecam-follow.{service,timer} (docs/validators/follower.md). LIVECAM_MODE=signer is the same CPU-only
# install with the units livecam-signer.{service,timer} and signer.env (docs/validators/chain-loop.md).
set -euo pipefail
APP=${LIVECAM_APP:-/opt/livecam-validator}
MODE=${LIVECAM_MODE:-full}
EXTRAS=${LIVECAM_EXTRAS:-metrics,obs}
DATA=/var/lib/livecam-validator
LOGS=/var/log/livecam-validator
SVC=livecam
export UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_CACHE_DIR=/var/cache/uv UV_LINK_MODE=copy
LINKS_ONLY=0
[ "${1:-}" = "--links-only" ] && LINKS_ONLY=1

log() { echo "[bootstrap $(date +%H:%M:%S)] $*"; }

# every env file next to the code (.env, signer.env, ...) is for the service user only
lock_env_files() {
  find "$APP" -maxdepth 1 -type f \( -name '.env' -o -name '*.env' \) -exec chown "$SVC:$SVC" {} + -exec chmod 600 {} +
}
# the code and the venv belong to root and are readable by the service user; env files and wallets are never opened up
open_code() {
  local keep=( -name '.env*' -o -name '*.env' -o -path "$APP/wallets" )
  find "$APP" \( "${keep[@]}" \) -prune -o ! -user root ! -user "$SVC" -exec chown -h root:root {} + 2>/dev/null || true
  find "$APP" \( "${keep[@]}" \) -prune -o ! -type l -exec chmod a+rX {} + 2>/dev/null || true
}

if [ "$MODE" = follower ] || [ "$MODE" = signer ]; then
  # CPU-only: verify published bundles, recompute, set weights. No keys but the hotkey / ops key.
  UNIT=livecam-follow UNITS="$APP/deploy/systemd" ENV_NAME=.env
  [ "$MODE" = signer ] && UNIT=livecam-signer UNITS="$APP/deploy/signer" ENV_NAME=signer.env
  chmod 755 "$APP"
  id "$SVC" >/dev/null 2>&1 || useradd --system --home-dir "$DATA" --create-home --shell /usr/sbin/nologin "$SVC"
  install -d -o "$SVC" -g "$SVC" -m 750 "$DATA" "$DATA/follower" "$DATA/signer"
  install -d -o "$SVC" -g "$SVC" -m 700 "$DATA/.bittensor" "$DATA/.bittensor/wallets"  # hotkey files go here
  install -d -o root -g root -m 755 "$LOGS"  # systemd opens the append: logs as root; logrotate runs as root
  lock_env_files
  if [ "$LINKS_ONLY" = 0 ]; then
    log "apt + uv + Python 3.12 venv (core package only)"
    export DEBIAN_FRONTEND=noninteractive
    dpkg -s ca-certificates curl >/dev/null 2>&1 || { apt-get update -qq && apt-get install -y -qq ca-certificates curl >/dev/null; }
    command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin UV_NO_MODIFY_PATH=1 sh >/dev/null
    install -d -m 755 "$UV_PYTHON_INSTALL_DIR" "$UV_CACHE_DIR"
    [ -x "$APP/.venv/bin/python" ] || uv venv -q --python 3.12 "$APP/.venv"
    if [ -f "$APP/uv.lock" ]; then
      (cd "$APP" && UV_PROJECT_ENVIRONMENT="$APP/.venv" uv sync -q --frozen --no-dev)
    else
      uv pip install -q --python "$APP/.venv/bin/python" -e "$APP"
    fi
    chmod -R a+rX "$UV_PYTHON_INSTALL_DIR"
    open_code
  fi
  install -m 644 "$UNITS/$UNIT.service" "$UNITS/$UNIT.timer" /etc/systemd/system/
  install -m 644 "$APP/deploy/logrotate/livecam-validator" /etc/logrotate.d/livecam-validator
  install -m 755 "$APP/deploy/bin/livecam-run" /usr/local/bin/livecam-run
  systemctl daemon-reload
  sudo -u "$SVC" -H bash -c "cd $APP && .venv/bin/livecam validator manifest --check" >/dev/null && log "manifest check ok"
  # The follower timer starts once, with the first env file (dry run by default); later installs respect an operator
  # who switched it off. The signer timer is never started by the installer.
  if [ ! -f "$APP/$ENV_NAME" ]; then
    log "no $APP/$ENV_NAME yet: pass it with --env"
  elif [ "$MODE" = follower ] && [ ! -e "$DATA/follower/.timer-installed" ]; then
    systemctl enable --now livecam-follow.timer >/dev/null
    touch "$DATA/follower/.timer-installed"
    log "livecam-follow.timer enabled"
  elif ! systemctl is-enabled "$UNIT.timer" >/dev/null 2>&1; then
    log "$UNIT.timer is off: try one pass (systemctl start $UNIT.service), then systemctl enable --now $UNIT.timer"
  fi
  log "$MODE done (dry run until LIVECAM_$([ "$MODE" = signer ] && echo SIGN || echo FOLLOW)_EXECUTE=1 in $APP/$ENV_NAME)"
  exit 0
fi

chmod 755 "$APP"
id "$SVC" >/dev/null 2>&1 || useradd --system --home-dir "$DATA" --create-home --shell /usr/sbin/nologin "$SVC"
install -d -o "$SVC" -g "$SVC" -m 750 "$DATA" "$DATA/runs" "$DATA/judge-cache" "$DATA/assets" "$DATA/plans" "$DATA/.cache"
install -d -o root -g root -m 755 "$LOGS"  # systemd opens the append: logs as root; logrotate runs as root
[ -f "$APP/deploy/internal/sim-slot.sh" ] && . "$APP/deploy/internal/sim-slot.sh" links
# data lives in $DATA so `rsync --delete` of a new release never touches it; only commands run by hand without
# LIVECAM_STATE_DIR write next to the code (.livecam/, data/). Everything else in the code tree stays root-owned.
install -d -o "$SVC" -g "$SVC" -m 750 "$APP/.livecam" "$APP/data"
lock_env_files

install_units() {
  if [ -n "${LIVECAM_NO_UNITS:-}" ]; then log "second slot $APP: units not installed"; return; fi
  install -m 644 "$APP"/deploy/systemd/*.service "$APP"/deploy/systemd/*.timer /etc/systemd/system/
  install -m 644 "$APP/deploy/logrotate/livecam-validator" /etc/logrotate.d/livecam-validator
  install -m 755 "$APP"/deploy/bin/* /usr/local/bin/
  systemctl daemon-reload
  systemctl enable --now livecam-guard.timer >/dev/null
}

if [ "$LINKS_ONLY" = 1 ]; then
  install_units
  log "links and units refreshed"
  exit 0
fi

log "apt packages"
export DEBIAN_FRONTEND=noninteractive
need=()
for p in ffmpeg rsync jq curl ca-certificates libgl1 libegl1 libgles2 libglib2.0-0t64 sysstat; do
  dpkg -s "$p" >/dev/null 2>&1 || need+=("$p")
done
if [ ${#need[@]} -gt 0 ]; then
  apt-get update -qq
  apt-get install -y -qq "${need[@]}" >/dev/null || apt-get install -y -qq ffmpeg rsync jq curl ca-certificates libgl1 libegl1 >/dev/null
fi

log "uv + Python 3.12 venv"
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin UV_NO_MODIFY_PATH=1 sh >/dev/null
fi
install -d -m 755 "$UV_PYTHON_INSTALL_DIR" "$UV_CACHE_DIR"
[ -x "$APP/.venv/bin/python" ] || uv venv -q --python 3.12 "$APP/.venv"
PY="$APP/.venv/bin/python"
# The pinned stack: exactly uv.lock (the same versions as the Docker image and every other validator; CPU-only
# torch/torchvision from the PyTorch CPU index on Linux, pyiqa for TOPIQ / MUSIQ). The lock keeps one OpenCV build;
# the reinstall below repairs a venv made from an older lock, whose other OpenCV wheels shared the same cv2/ folder.
XARGS=()
for x in $(echo "$EXTRAS,iqa" | tr ',' '\n' | sort -u); do XARGS+=(--extra "$x"); done
(cd "$APP" && UV_PROJECT_ENVIRONMENT="$APP/.venv" uv sync -q --frozen --no-dev --python 3.12 "${XARGS[@]}")
uv pip uninstall -q --python "$PY" opencv-python opencv-python-headless opencv-contrib-python 2>/dev/null || true
uv pip install -q --python "$PY" --no-deps --reinstall "opencv-contrib-python-headless==5.1.0.95"
chmod -R a+rX "$UV_PYTHON_INSTALL_DIR"
open_code

log "CV assets"
sudo -u "$SVC" -H bash "$APP/scripts/fetch-cv-assets.sh" >/dev/null
[ -f "$APP/deploy/internal/sim-slot.sh" ] && . "$APP/deploy/internal/sim-slot.sh" assets

log "pyiqa weights warm-up (as $SVC)"
sudo -u "$SVC" -H bash -c "cd $APP && $PY - <<'EOF'
import pyiqa, torch
torch.set_num_threads(2)
for m in ('topiq_nr', 'musiq'):
    pyiqa.create_metric(m, device='cpu')
print('pyiqa ok')
EOF" | tail -1

log "SSH key of the service user (registered on every Lium pod it rents)"
if [ ! -f "$DATA/.ssh/id_ed25519" ]; then
  install -d -o "$SVC" -g "$SVC" -m 700 "$DATA/.ssh"
  sudo -u "$SVC" ssh-keygen -q -t ed25519 -N '' -C "livecam-validator@$(hostname)" -f "$DATA/.ssh/id_ed25519"
fi

install_units
log "self-check"
sudo -u "$SVC" -H bash -c "cd $APP && $PY -c 'import cv2, mediapipe, pyiqa, torch, boto3; print(\"imports ok\", cv2.__version__, torch.__version__)'"
lock_env_files
if [ -x "$APP/scripts/fetch-cv-assets.sh" ] || [ -f "$APP/scripts/fetch-cv-assets.sh" ]; then
  sudo -u "$SVC" -H bash -c "cd $APP && bash scripts/fetch-cv-assets.sh" | tail -2   # pinned assets of livecam.metrics
fi
# the installed scoring stack and the CV asset hashes against the manifest (prints the drift, never fails the deploy)
sudo -u "$SVC" -H bash -c "cd $APP && .venv/bin/livecam validator manifest --check --stack" > "$LOGS/stack-check.json" 2>&1 \
  && log "stack check ok" || { log "STACK DRIFT (scores may differ from other validators):"; grep -A20 stack_check "$LOGS/stack-check.json" | head -20; }
log "done"
