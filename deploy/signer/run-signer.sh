#!/usr/bin/env bash
# The signer pass: anchor the newest published window and set weights from its recomputation (Validate proxy).
# Runs on the signer host only (it holds the ops key; the evaluation server never does).
#   LIVECAM_SIGNER_ENV  env file (default: <repo>/signer.env): LIVECAM_NETWORK=finney, LIVECAM_PRIMARY_HOTKEY,
#                       BT_WALLET, BT_WALLET_HOTKEY, BT_WALLET_PATH, R2_* (public bucket), LIVECAM_SIGN_EXECUTE (0|1)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
ENV_FILE="${LIVECAM_SIGNER_ENV:-$ROOT/signer.env}"
[ -f "$ENV_FILE" ] || { echo "no signer env file $ENV_FILE" >&2; exit 2; }
set -a; . "$ENV_FILE"; set +a
cd "$ROOT"
exec "$ROOT/.venv/bin/livecam" validator sign --timeout 900
