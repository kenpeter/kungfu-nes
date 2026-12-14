#!/usr/bin/env bash
# Curriculum: clean each floor in turn, then a full-game run.
# Each stage resumes from the previous stage's ppo_final.safetensors;
# --timesteps is cumulative (restored step count comes from ppo_meta.json).
# Stage 1 assumes ppo_final.safetensors already holds the resume weights
# for the current meta step count (copy the latest ppo_step_*.safetensors
# over it first if training was interrupted).
set -euo pipefail
cd "$(dirname "$0")/.."

run_stage() {
    local floor="$1" timesteps="$2" lr="$3"
    echo "=== STAGE floor=$floor timesteps=$timesteps lr=$lr $(date) ==="
    cargo run --release --quiet -- train \
        --resume checkpoints_ppo/ppo_final.safetensors \
        --start-floor "$floor" --lr "$lr" --timesteps "$timesteps" \
        --rehearsal-per-floor-prob 0.2
}

# Resume point: 47,069,770 steps. Floor 2 gets 4M steps total (it is the
# first new floor to learn: low Tom Toms + grapplers); each later stage
# adds 2M steps (final full-game stage: 3M).
run_stage 2 51069770 0.0007
run_stage 3 53069770 0.0007
run_stage 4 55069770 0.0007
run_stage 5 57069770 0.0007
run_stage 0 60069770 0.0003
echo "ALL STAGES DONE $(date)"
