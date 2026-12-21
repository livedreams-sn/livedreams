#!/usr/bin/env bash
# Server-side, idempotent: system packages, service user, data dirs, Python 3.12 venv synced to uv.lock,
# CV assets, the service user's SSH key for Lium pods, systemd units, logrotate, `livecam-status`.
# Called by deploy/install.sh; can be re-run by hand as root: bash /opt/livecam-validator/deploy/bootstrap.sh
#   --links-only   only (re)create data links and units (after a code-only sync)
# LIVECAM_MODE=follower installs the CPU-only follower (auditor) instead: core package, no GPU/CV/API deps,
# units livecam-follow.{service,timer} (docs/validators/follower.md).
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

if [ "$MODE" = follower ]; then
  # CPU-only auditor: verify the primary's published bundle, recompute, set own weights. No keys but the hotkey.
  chmod 755 "$APP"
  id "$SVC" >/dev/null 2>&1 || useradd --system --home-dir "$DATA" --create-home --shell /usr/sbin/nologin "$SVC"
  install -d -o "$SVC" -g "$SVC" -m 750 "$DATA" "$DATA/follower"
  install -d -o root -g root -m 755 "$LOGS"  # systemd opens the append: logs as root; logrotate runs as root
  [ -f "$APP/.env" ] && chown "$SVC:$SVC" "$APP/.env" && chmod 600 "$APP/.env"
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
    find "$APP" -path "$APP/.env*" -prune -o -exec chmod a+rX {} + 2>/dev/null || true
  fi
  install -m 644 "$APP/deploy/systemd/livecam-follow.service" "$APP/deploy/systemd/livecam-follow.timer" /etc/systemd/system/
  install -m 644 "$APP/deploy/logrotate/livecam-validator" /etc/logrotate.d/livecam-validator
  systemctl daemon-reload
  if [ -f "$APP/.env" ]; then systemctl enable --now livecam-follow.timer >/dev/null; log "livecam-follow.timer enabled"; fi
  sudo -u "$SVC" -H bash -c "cd $APP && .venv/bin/livecam validator manifest --check" >/dev/null && log "manifest check ok"
  log "follower done (dry run until LIVECAM_FOLLOW_EXECUTE=1 in $APP/.env)"
  exit 0
fi

chmod 755 "$APP"
id "$SVC" >/dev/null 2>&1 || useradd --system --home-dir "$DATA" --create-home --shell /usr/sbin/nologin "$SVC"
install -d -o "$SVC" -g "$SVC" -m 750 "$DATA" "$DATA/runs" "$DATA/judge-cache" "$DATA/assets" "$DATA/plans" "$DATA/.cache"
install -d -o root -g root -m 755 "$LOGS"  # systemd opens the append: logs as root; logrotate runs as root
# data lives outside the code tree so `rsync --delete` of a new release never touches it
if [ -d "$APP/sim" ]; then  # internal simulator checkout only (not in the public repository)
  for pair in "sim/runs:$DATA/runs" "sim/judge_bench/cache:$DATA/judge-cache" "sim/assets:$DATA/assets"; do
    link="$APP/${pair%%:*}"; target="${pair#*:}"
    if [ -e "$link" ] && [ ! -L "$link" ]; then rm -rf "$link"; fi
    ln -sfn "$target" "$link"
  done
fi
# the service writes small state files next to the code (sim/runs is a link); everything else stays root-owned.
# livecam's CLI defaults to cwd-relative .livecam/ (obs logs) and data/ (local store, indexer): make them writable.
install -d -o "$SVC" -g "$SVC" -m 750 "$APP/.livecam" "$APP/data"
[ -f "$APP/.env" ] && chown "$SVC:$SVC" "$APP/.env" && chmod 600 "$APP/.env"

install_units() {
  if [ -n "${LIVECAM_NO_UNITS:-}" ]; then log "second slot $APP: units not installed"; return; fi
  install -m 644 "$APP"/deploy/systemd/*.service "$APP"/deploy/systemd/*.timer /etc/systemd/system/
  install -m 644 "$APP/deploy/logrotate/livecam-validator" /etc/logrotate.d/livecam-validator
  for b in livecam-status livecam-run livecam-campaign; do
    [ -f "$APP/deploy/bin/$b" ] && install -m 755 "$APP/deploy/bin/$b" "/usr/local/bin/$b"
  done
  systemctl daemon-reload
  systemctl enable --now livecam-guard.timer >/dev/null
  [ -f "$APP/.env" ] && chown "$SVC:$SVC" "$APP/.env" && chmod 600 "$APP/.env"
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
# torch/torchvision from the PyTorch CPU index on Linux, pyiqa for TOPIQ / MUSIQ), then exactly one OpenCV build:
# pyiqa and mediapipe pull GUI/contrib wheels, cv2 needs the contrib headless one (FaceDetectorYN / FaceRecognizerSF).
XARGS=()
for x in $(echo "$EXTRAS,iqa" | tr ',' '\n' | sort -u); do XARGS+=(--extra "$x"); done
(cd "$APP" && UV_PROJECT_ENVIRONMENT="$APP/.venv" uv sync -q --frozen --no-dev --python 3.12 "${XARGS[@]}")
uv pip uninstall -q --python "$PY" opencv-python opencv-python-headless opencv-contrib-python 2>/dev/null || true
uv pip install -q --python "$PY" --no-deps --reinstall "opencv-contrib-python-headless==5.1.0.95"
chmod -R a+rX "$UV_PYTHON_INSTALL_DIR"
find "$APP" -path "$APP/.env*" -prune -o -exec chmod a+rX {} + 2>/dev/null || true

log "CV assets"
sudo -u "$SVC" -H bash "$APP/scripts/fetch-cv-assets.sh" >/dev/null
[ -f "$APP/sim/fetch_assets.sh" ] && sudo -u "$SVC" bash "$APP/sim/fetch_assets.sh" >/dev/null  # internal simulator tools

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
[ -f "$APP/.env" ] && chown "$SVC:$SVC" "$APP/.env" && chmod 600 "$APP/.env"
if [ -x "$APP/scripts/fetch-cv-assets.sh" ] || [ -f "$APP/scripts/fetch-cv-assets.sh" ]; then
  sudo -u "$SVC" -H bash -c "cd $APP && bash scripts/fetch-cv-assets.sh" | tail -2   # pinned assets of livecam.metrics
fi
# the installed scoring stack and the CV asset hashes against the manifest (prints the drift, never fails the deploy)
sudo -u "$SVC" -H bash -c "cd $APP && .venv/bin/livecam validator manifest --check --stack" > /tmp/livecam-stack-check.json 2>&1 \
  && log "stack check ok" || { log "STACK DRIFT (scores may differ from other validators):"; grep -A20 stack_check /tmp/livecam-stack-check.json | head -20; }
log "done"
