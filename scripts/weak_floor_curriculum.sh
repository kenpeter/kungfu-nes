#!/usr/bin/env bash
# Weak-floor curriculum: strengthen the low-scoring scroll-left floors
# (2 and 4) by running PPO on each, then re-evaluate all floors.
#
# Usage: bash scripts/weak_floor_curriculum.sh
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL="checkpoints_ppo/ppo_final.safetensors"
CKPT_DIR="checkpoints_ppo"
EPISODES=5
STEPS_PER_FLOOR=1500000   # 1.5M steps per weak floor
LR=0.0003

echo "=== Weak-floor curriculum (floors 2 and 4) ==="
echo "Resume model: $MODEL"
echo "Steps per floor: $STEPS_PER_FLOOR"

cur_steps() {
    python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["total_steps"])' "$CKPT_DIR/ppo_meta.json"
}

# --- Train on floor 2 (scroll-left, weak) ---
echo
echo "=== Stage A: train floor 2 ==="
CUR=$(cur_steps)
TARGET=$((CUR + STEPS_PER_FLOOR))
echo "Resuming from step $CUR, training to $TARGET"
cargo run --release --quiet -- train \
    --resume "$MODEL" \
    --checkpoint-dir "$CKPT_DIR" \
    --start-floor 2 \
    --lr "$LR" \
    --timesteps "$TARGET" \
    --frame-skip 2

# --- Train on floor 4 (scroll-left, weakest) ---
echo
echo "=== Stage B: train floor 4 ==="
CUR=$(cur_steps)
TARGET=$((CUR + STEPS_PER_FLOOR))
echo "Resuming from step $CUR, training to $TARGET"
cargo run --release --quiet -- train \
    --resume "$CKPT_DIR/ppo_final.safetensors" \
    --checkpoint-dir "$CKPT_DIR" \
    --start-floor 4 \
    --lr "$LR" \
    --timesteps "$TARGET" \
    --frame-skip 2

# --- Re-evaluate all floors ---
echo
echo "=== Re-evaluating all floors after curriculum ==="
KFM_EPISODES="$EPISODES" bash scripts/eval_floors.sh

echo
echo "=== Weak-floor curriculum complete ==="
