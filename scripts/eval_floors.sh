#!/usr/bin/env bash
# Evaluate the trained PPO model on all 5 Kung Fu floors headlessly.
# Writes eval_ledger.json with per-floor score/kills/reward.
set -euo pipefail

cd "$(dirname "$0")/.."

export KFM_MODEL="${KFM_MODEL:-checkpoints_ppo/ppo_final.safetensors}"
export KFM_ROM="${KFM_ROM:-kungfu.nes}"
export KFM_EPISODES="${KFM_EPISODES:-3}"
export KFM_LEDGER="${KFM_LEDGER:-eval_ledger.json}"

echo "=== Kung Fu PPO floor evaluation ==="
echo "Model:   $KFM_MODEL"
echo "ROM:     $KFM_ROM"
echo "Episodes per floor: $KFM_EPISODES"
echo

cargo run --release --example eval_floors 2>&1 | tee /tmp/opencode/eval_floors_run.log

echo
echo "=== Ledger ($KFM_LEDGER) ==="
cat "$KFM_LEDGER"
