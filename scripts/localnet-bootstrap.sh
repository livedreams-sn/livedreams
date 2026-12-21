#!/usr/bin/env bash
# Create dev wallets (./wallets, no passwords — localnet only), fund them from Alice,
# register + start a subnet, register validator and miner. Prints the metagraph.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BTCLI="$ROOT/.venv/bin/btcli"
export BT_WALLET_PATH="$ROOT/wallets"   # never ~/.bittensor for dev keys
export BT_NETWORK=local
# Public Substrate //Alice seed: funded only on localnet genesis.
ALICE_SEED=0xe5be9a5092b81bca64be81d212e7f2f9eba183bb7a90954f7b76361f6edb5c0a

[[ -d "$BT_WALLET_PATH/alice" ]] || "$BTCLI" wallet regen-coldkey -w alice --no-password --seed "$ALICE_SEED"
for w in owner validator miner miner2; do
  [[ -d "$BT_WALLET_PATH/$w" ]] || "$BTCLI" wallet create -w "$w" -H default --no-password
done
"$BTCLI" tx transfer --dest owner --amount-tao 5000 -w alice -y
for w in validator miner miner2; do "$BTCLI" tx transfer --dest "$w" --amount-tao 200 -w alice -y; done

before=$("$BTCLI" query subnets --json 2>/dev/null | python3 -c 'import json,sys;print(len(json.load(sys.stdin)))' || echo "?")
"$BTCLI" tx register-subnet -w owner -y
detected=$("$BTCLI" query subnets --json 2>/dev/null | python3 -c 'import json,sys; s=json.load(sys.stdin); print(max(x["netuid"] for x in s) if s else 2)' || echo "2")
NETUID="${NETUID:-$detected}"
echo "subnets before: $before; using netuid $NETUID (override with NETUID=...)"
"$BTCLI" tx start-call --netuid "$NETUID" -w owner -y || echo "start-call failed (may need to wait some blocks); retry: btcli tx start-call --netuid $NETUID -w owner -y"
# Subnet allows target_regs_per_interval (2) registrations per adjustment_interval (100 blocks ~ 25 s
# on fast blocks); retry when the pool rejects the extrinsic.
for w in validator miner miner2; do
  for try in 1 2 3 4 5; do
    "$BTCLI" tx burned-register --netuid "$NETUID" -w "$w" -y && break
    echo "register $w failed (try $try), waiting for the next registration interval..."; sleep 30
  done
done
"$BTCLI" query metagraph --netuid "$NETUID" --json | head -c 3000; echo
