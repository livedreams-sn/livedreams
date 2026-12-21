#!/usr/bin/env bash
# Install or update a LiveCam validator on your server (Ubuntu 24.04+/26.04, root SSH by key). Run from the repo
# root. The host is yours: pass --host or set VPS_HOST (nothing is hard-coded). Secrets come from YOUR .env
# (templates: deploy/env/full.env.example, deploy/env/follower.env.example); docs: docs/validators/README.md.
#
#   deploy/install.sh --host 1.2.3.4 --env .env                    # full validator: code, .env, bootstrap, units
#   deploy/install.sh --host 1.2.3.4 --mode follower --env f.env   # follower (auditor): CPU-only, no API keys
#   deploy/install.sh --host 1.2.3.4                               # update code + deps (idempotent)
#   deploy/install.sh --host 1.2.3.4 --code-only                   # sync code only (no apt/pip)
#   deploy/install.sh --host 1.2.3.4 --ref origin/dev --app /opt/livecam-validator-dev --env .env
#                                           # second slot from a git ref (staging / A-B; no systemd units)
#
# Layout on the server (see docs/ops/validator-deploy.md):
#   /opt/livecam-validator            code (this repo, rsync'ed; .venv inside)
#   /opt/livecam-validator/.env       secrets, 600, owned by the service user `livecam` — never in git
#   /var/lib/livecam-validator        data: runs/, judge cache, CV assets, plans, the user's SSH key for Lium pods
#   /var/log/livecam-validator        logs (logrotate)
set -euo pipefail
HOST="${VPS_HOST:-}"
ENV_FILE=""
CODE_ONLY=0
MODE="${LIVECAM_MODE:-full}"
REF=""
APP=/opt/livecam-validator
while [ $# -gt 0 ]; do
  case "$1" in
    --env) ENV_FILE="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --code-only) CODE_ONLY=1; shift ;;
    --ref) REF="$2"; shift 2 ;;
    --app) APP="$2"; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    *) echo "unknown arg $1" >&2; exit 2 ;;
  esac
done
[ -n "$HOST" ] || { echo "no host: pass --host <ip> or set VPS_HOST" >&2; exit 2; }
case "$MODE" in full|follower) ;; *) echo "--mode must be full or follower" >&2; exit 2 ;; esac
cd "$(dirname "$0")/.."
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=15 "root@$HOST")

"${SSH[@]}" "mkdir -p $APP && (command -v rsync >/dev/null || (apt-get update -qq && apt-get install -y -qq rsync >/dev/null))"
if [ -n "$REF" ]; then
  # a git ref (e.g. the integrator's branch) into its own slot; this repo's deploy/ scripts are added on top
  STAGE=$(mktemp -d) && chmod 755 "$STAGE"  # mktemp is 700 and rsync -a would copy that onto $APP
  git archive "$REF" | tar -x -C "$STAGE"
  rm -rf "$STAGE/deploy" && cp -R deploy "$STAGE/deploy"
  rsync -az --delete --exclude-from deploy/rsync-exclude "$STAGE/" "root@$HOST:$APP/"
  rm -rf "$STAGE"
  git rev-parse "$REF" | "${SSH[@]}" "cat > $APP/REVISION"
  echo "ref $REF ($(git rev-parse --short "$REF")) synced to $HOST:$APP"
else
  # the working tree as it is: refuse uncommitted changes, REVISION would name a commit the slot does not run
  if ! git diff --quiet || ! git diff --cached --quiet; then
    echo "uncommitted changes: commit them or deploy a commit with --ref <commit>" >&2; exit 1
  fi
  rsync -az --delete --exclude-from deploy/rsync-exclude ./ "root@$HOST:$APP/"
  echo "code synced to $HOST:$APP ($(git rev-parse --short HEAD 2>/dev/null || echo nogit))"
  git rev-parse HEAD 2>/dev/null | "${SSH[@]}" "cat > $APP/REVISION" || true
fi

if [ -n "$ENV_FILE" ]; then
  # never echo the file; install it atomically with 600 permissions for the service user
  "${SSH[@]}" "umask 077 && cat > $APP/.env.new" < "$ENV_FILE"
  "${SSH[@]}" "id livecam >/dev/null 2>&1 || useradd --system --home-dir /var/lib/livecam-validator --create-home --shell /usr/sbin/nologin livecam; \
    install -m 600 -o livecam -g livecam $APP/.env.new $APP/.env && rm -f $APP/.env.new && echo '.env installed (600, livecam)'"
fi

BOOT="LIVECAM_APP=$APP LIVECAM_MODE=$MODE bash $APP/deploy/bootstrap.sh"
[ "$APP" != /opt/livecam-validator ] && BOOT="LIVECAM_NO_UNITS=1 LIVECAM_EXTRAS=metrics,obs,iqa $BOOT"
if [ "$CODE_ONLY" = 1 ]; then
  "${SSH[@]}" "$BOOT --links-only"
else
  "${SSH[@]}" "$BOOT"
fi
if [ "$MODE" = full ]; then
  "${SSH[@]}" "[ -x /usr/local/bin/livecam-status ] && /usr/local/bin/livecam-status --short || true"
else
  "${SSH[@]}" "cd $APP && sudo -u livecam -H $APP/.venv/bin/livecam validator manifest --check >/dev/null && echo 'follower ready'"
fi
