#!/usr/bin/env bash
# Gated curriculum (enforced in Rust train_ppo --curriculum): train on a
# floor, evaluate 20 stochastic episodes, and advance to the next floor
# only when >=80% of episodes reach it. No step limit per floor: each
# failed gate extends the stage by 1M steps and re-evaluates. After
# floor 5 is clean, training continues as a normal full-game run.
# Each run resumes from checkpoints_ppo/ppo_final.safetensors.
set -euo pipefail
cd "$(dirname "$0")/.."

START_FLOOR="${1:-4}"
CUR=$(python3 -c "import json;print(json.load(open('checkpoints_ppo/ppo_meta.json'))['total_steps'])")
echo "=== CURRICULUM start_floor=$START_FLOOR from step $CUR $(date) ==="
cargo run --release --quiet -- train \
    --resume checkpoints_ppo/ppo_final.safetensors \
    --curriculum --start-floor "$START_FLOOR" \
    --lr 0.0007 --rehearsal-per-floor-prob 0.2 \
    --timesteps $((CUR + 3000000))
echo "ALL STAGES DONE $(date)"
