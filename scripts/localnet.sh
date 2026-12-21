#!/usr/bin/env bash
# Local subtensor chain in Docker (Colima on macOS).
# Usage: scripts/localnet.sh up [--slow] | down | logs | status
set -euo pipefail
IMAGE="${LOCALNET_IMAGE:-ghcr.io/raofoundation/subtensor-localnet:devnet}"
NAME=local_chain
cmd="${1:-up}"
# Docker Desktop's CLI, in case /usr/local/bin/docker is missing or stale.
export PATH="$PATH:/Applications/Docker.app/Contents/Resources/bin"

ensure_docker() {
  if ! docker info >/dev/null 2>&1; then
    if [[ -d /Applications/Docker.app ]]; then
      open -a Docker
      for _ in $(seq 1 60); do docker info >/dev/null 2>&1 && return; sleep 2; done
      echo "Docker Desktop did not start" >&2; exit 1
    fi
    command -v colima >/dev/null || { echo "no Docker: install Docker Desktop or brew install colima docker" >&2; exit 1; }
    colima start --cpu 4 --memory 8 --disk 40
  fi
}

case "$cmd" in
  up)
    ensure_docker
    docker pull "$IMAGE"
    docker rm -f "$NAME" >/dev/null 2>&1 || true
    fast=True; [[ "${2:-}" == "--slow" ]] && fast=False
    docker volume create subtensor-localnet-data >/dev/null
    docker run -d --name "$NAME" -p 9944:9944 -p 9945:9945 \
      -v subtensor-localnet-data:/tmp "$IMAGE" "$fast"
    echo "waiting for ws://127.0.0.1:9944 ..."
    for _ in $(seq 1 60); do
      if "$(dirname "$0")/../.venv/bin/btcli" query is-fast-blocks --network local >/dev/null 2>&1; then
        echo "localnet ready (fast blocks: $fast)"; exit 0; fi
      sleep 2
    done
    echo "localnet did not answer in 120s; see: docker logs $NAME" >&2; exit 1 ;;
  down) docker rm -f "$NAME"; docker volume rm subtensor-localnet-data >/dev/null 2>&1 || true ;;
  logs) docker logs -f "$NAME" ;;
  status) docker ps --filter name="$NAME"; "$(dirname "$0")/../.venv/bin/btcli" query is-fast-blocks --network local ;;
  *) echo "usage: $0 up [--slow] | down | logs | status" >&2; exit 2 ;;
esac
