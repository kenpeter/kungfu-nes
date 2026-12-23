# Kung Fu NES RL — Monitoring & Floor-Evaluation Plan

## Status (Dec 19 2026)

### Training — complete
- PPO finished: `6000005 steps in 1737.1s` (`kungfu_ppo_train.log:94`)
- Best episode return: `488.56` (`checkpoints_ppo/ppo_meta.json`)
- Final model: `checkpoints_ppo/ppo_final.safetensors`
- DQN checkpoints removed (`checkpoints/`, `saved_checkpoints/` deleted)

### Root-cause bug (fixed in `src/env.rs`)
Movement-reward parity was inverted. `cur.floor` is the raw 0-based RAM byte (0=floor1…). Odd game floors scroll right, even scroll left — so byte parity is opposite to game-floor parity. The code chose the wrong scroll direction on every stage, penalizing correct movement and stranding the agent on stages 2/3.

Fix: byte even (game floor odd, scroll right) → `cur - start`; byte odd (game floor even, scroll left) → `start - cur`. Same inversion fixed in test code (lines 1623, 1687) and debug `dir` labels.

### Verification
- `cargo test --release` — 22/22 pass
- `cargo build --release` — clean
- Stage 3 (previously stuck) now completes: score 21620, kills 23

## Per-floor evaluation (trained PPO agent, greedy, 5 eps/floor, headless)
`scripts/eval_floors.sh` → `eval_ledger.json`

| Floor | avg_score | avg_kills | pass | Status |
|-------|-----------|-----------|------|--------|
| 1 | 23930 | 19 | 100% | ✅ |
| 2 | 4900 | 19 | 100% | ⚠️ low score (scroll-left) |
| 3 | 26360 | 22 | 100% | ✅ (was stuck pre-fix) |
| 4 | 4600 | 18 | 100% | ⚠️ weakest (scroll-left) |
| 5 | 24120 | 23 | 100% | ✅ |

**GOAL (all floors ≥80% pass): MET** — all floors at 100%.

**Remaining weakness:** even floors (2, 4) score ~5x lower than odd floors. Likely a leftward-movement bias from training mostly on floor 1 (scroll-right). Next step: curriculum training on floors 2 and 4.

## Monitoring agent ("hermes agent 2")
- `scripts/eval_floors.sh` — runs headless per-floor evaluation, writes `eval_ledger.json`
- `examples/eval_floors.rs` — Rust eval: loads `checkpoints_ppo/ppo_final.safetensors`, runs N greedy episodes per floor (1–5), logs score/kills/reward/pass-rate
- `eval_ledger.json` — ledger with per-floor results + GOAL MET/NOT MET summary
- Run anytime: `bash scripts/eval_floors.sh`

## Next code changes (subsequent to play results)
1. Curriculum training script `scripts/curriculum.sh` — run PPO with `--start-floor 2` and `--start-floor 4` to strengthen weak scroll-left floors, then re-eval.
2. Add `--eval-floors` post-checkpoint hook in `train_ppo` so each save triggers a headless floor sweep and appends to `eval_ledger.json`.
3. Re-run `eval_floors.sh` after curriculum training to confirm even-floor scores rise toward odd-floor levels.
