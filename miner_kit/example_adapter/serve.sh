#!/usr/bin/env bash
# Runs as uid 10001 without network. Load and warm up the model, then bind $LIVECAM_SOCKET_PATH: the socket
# appearing means "ready for calls". Frame rings are in $LIVECAM_SHM_DIR. Both variables are set for you.
set -euo pipefail
cd "$SIM/code"
# Your own server goes here. The example serves the CPU reference avatar that ships with the public code.
exec "$SIM/hvenv/bin/python" -m miner_kit.reference_talking_face.server
