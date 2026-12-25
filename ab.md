# Kung Fu NES — ab.md (Architecture & Reference)

Project: `/home/kenpeter/work/kungfu-nes/`
ROM: `/home/kenpeter/work/kungfu-nes/kungfu.nes` (40KB)

---

## PPO Architecture (Default Algorithm)

The PPO agent uses an actor-critic architecture with 3-layer MLPs plus a 2-head attention block:

```
State [f32; 106]
    │
    ├──→ Actor (policy): fc1 → ReLU → fc2 → ReLU → fc3 → attention → logits(13 actions)
    │                                     (hidden_size=256 default)
    │
    └──→ Critic (value): fc1 → ReLU → fc2 → ReLU → fc3 → attention → value V(s) (1 scalar)
                                              (hidden_size=256 default)
```

**Actor network** (`src/ppo.rs`):
- 3 fully connected layers: STATE_DIM(106) → hidden(256) → hidden(256) → Action::COUNT(13)
- ReLU activation between layers
- 2-head scaled dot-product attention block inserted before output (zero-init output projection = identity at startup)
- Output: raw logits for all 13 actions

**Critic network** (`src/ppo.rs`):
- 3 fully connected layers: STATE_DIM(106) → hidden(256) → hidden(256) → 1
- ReLU activation between layers
- Same 2-head attention block before value output
- Output: state value V(s) (single scalar)

**PPO training** (`src/ppo.rs:train_ppo`):
- Clipped surrogate objective with clip_range=0.2
- Generalized Advantage Estimation (GAE) with gamma=0.99, lambda=0.95
- Multiple epochs (default 4) over minibatches (minibatch_size=256)
- Entropy bonus (ent_coef=0.01) and value loss (vf_coef=0.5)
- Max grad norm: 0.5
- LR: 3e-4, AdamW, linearly decayed to 10% by end of `--timesteps`
- Rollout length: 2048 steps per env
- Vector envs: 11 parallel worker threads (lockstep rounds)

---

## Overview

PPO reinforcement learning agent for Kung Fu Master (Spartan X) on NES.
- Language: Rust
- ML framework: candle (Hugging Face)
- Device: CUDA on Linux (GPU), CPU fallback (`--cpu`)
- Input: NES RAM directly (no screen capture)
- State: 106-dimensional feature vector (99 RAM-derived + enemy pose/lives/kill/score)
- Actions: 13 discrete actions
- Network: Actor-Critic PPO + 2-head attention

---

## RAM Map — State Features (STATE_DIM = 106)

`src/lib.rs`: `pub const STATE_DIM: usize = 106;`
`src/env.rs`: `RewardConfig` with reward shaping knobs.

### Scalar addresses

| Address | Name | Size | Description |
|---|---|---|---|
| `0x005C` | PLAYER_LIVES | 1 byte | Remaining lives (0-5, 3 at start) |
| `0x00D4` | PLAYER_X | 1 byte | Player horizontal position |
| `0x00D3` | BOSS_X | 1 byte | Boss horizontal position |
| `0x00B6` | PLAYER_Y | 1 byte | Player vertical position |
| `0x00B5` | BOSS_Y | 1 byte | Boss vertical position |
| `0x04A6` | PLAYER_HP | 1 byte | Player health (0-48, `0xFF` sentinel during death) |
| `0x036E` | PLAYER_POSE | 1 byte | Player pose/animation index |
| `0x036F` | PLAYER_STATE | 1 byte | Player direction + attack state |
| `0x0065` | PAGE | 1 byte | Screen/page number for horizontal scroll |
| `0x0062` | GAME_MODE | 1 byte | Game mode |
| `0x003A` | START_TIMER | 1 byte | Start timer |
| `0x00C5` | BOSS_FACING | 1 byte | Boss facing direction |
| `0x00BC` | BOSS_ATTACK | 1 byte | Boss attack state (cycles 0-9) |
| `0x00E4` | BOSS_ACTIVE | 1 byte | Boss active (0=inactive, 1=active, 0x7F=died) |
| `0x03B1` | KILL_COUNTER | 1 byte | Total enemies defeated (monotonic, wraps at 255) |
| `0x0373` | SHRUG_COUNTER | 1 byte | Enemies hugging player (0-4) |
| `0x04A5` | BOSS_HP | 1 byte | Boss health (0-48) |
| `0x005F` | FLOOR | 1 byte | Current stage/floor level |

### Array addresses

| Name | Slots | Addresses | Description |
|---|---|---|---|
| ENEMY_X | 4 | `0x00CE`–`0x00D1` | Enemy X positions |
| ENEMY_TYPE | 4 | `0x0087`–`0x008A` | Enemy type IDs (0-7 observed) |
| ENEMY_Y | 4 | `0x00B0`–`0x00B3` | Enemy Y positions |
| ENEMY_ATTACK | 4 | `0x00B7`–`0x00BA` | Enemy attack state |
| ENEMY_FACING | 4 | `0x00C0`–`0x00C3` | Enemy facing direction |
| ENEMY_POSE | 4 | `0x00DF`–`0x00E2` | Enemy animation state |
| ENEMY_ENERGY | 4 | `0x04A0`–`0x04A3` | Enemy energy per slot |
| KNIFE_X | 4 | `0x03D4`–`0x03D7` | Knife projectile X positions |
| KNIFE_Y | 4 | `0x03D0`–`0x03D3` | Knife projectile Y positions |
| KNIFE_STATE | 4 | `0x03EC`–`0x03EF` | Knife state (`0x00`=inactive, `0x11`=right, `0x01`=left) |
| KNIFE_THROW_SEQ | 4 | `0x03F0`–`0x03F3` | Knife throw sequence counter |
| SCORE_DIGITS | 6 | `0x0531`–`0x0536` | BCD-encoded score digits |
| TOP_SCORE_DIGITS | 6 | `0x0501`–`0x0506` | BCD-encoded top score digits |
| TIMER_DIGITS | 4 | `0x0390`–`0x0393` | BCD-encoded timer digits |

---

## State Space

| Property | Value |
|---|---|
| STATE_DIM | 106 |
| Type | `[f32; 106]` |
| Source | NES RAM (66 addresses, processed/normalized into features) |
| Includes | Player pos/HP/pose/state, enemy positions/types/energy/facing/pose/attack, knife positions/state/throw_seq, floor, boss HP/attack/active, kill counter, timer, score digits |

---

## Action Space — 13 Actions

| Index | Action | Joypad Mapping |
|---|---|---|
| 0 | Noop | (none) |
| 1 | Right | D-Pad Right |
| 2 | Left | D-Pad Left |
| 3 | Crouch | D-Pad Down |
| 4 | Jump | D-Pad Up |
| 5 | Right Punch | Right + Punch |
| 6 | Right Kick | Right + Kick |
| 7 | Left Punch | Left + Punch |
| 8 | Left Kick | Left + Kick |
| 9 | Crouch Punch | Down + Punch |
| 10 | Crouch Kick | Down + Kick |
| 11 | Jump Punch | Up + Punch |
| 12 | Jump Kick | Up + Kick |

**Manual controls:** Arrow keys to move, Z to punch, X to kick, S to start.

---

## Training Modes

### PPO Training (`train` / `ppo` / no subcommand — default)

```bash
cargo run --release -- train --rom kungfu.nes --timesteps 2000000 --num-envs 11
```

| Flag | Default | Description |
|---|---|---|
| `--rom` | `kungfu.nes` | Path to NES ROM |
| `--timesteps` | 60,000,000 | Total training timesteps |
| `--num-envs` | 11 | Parallel vector envs (worker threads) |
| `--frame-skip` | 2 | Frames between agent decisions |
| `--checkpoint-dir` | `checkpoints_ppo/` | Directory for saving checkpoints |
| `--resume` | (none) | Path to `.safetensors` model file to resume from |
| `--cpu` | false | Force CPU only |
| `--no-clock` | false | Disable emulator clock |
| `--real-time` | false | Run in real-time (audio sync) |
| `--start-floor` | 0 | Start on floor 1-5 (0 = normal floor-1 start) |
| `--lr` | 0.0003 | Base learning rate |
| `--random-start` | false | Randomly pick a start floor (1..=5); overrides `--start-floor` |
| `--floor-progression` | false | On episode death, advance floor: 1→2→3→4→5→0(full game) |

### Play PPO Model (`play-ppo`)

```bash
cargo run --release -- play-ppo --rom kungfu.nes --model checkpoints_ppo/ppo_best.safetensors
```

| Flag | Default | Description |
|---|---|---|
| `--model` | (required) | Path to `.safetensors` model file |
| `--episodes` | 5 | Number of episodes to play |
| `--frame-skip` | 2 | Frames between agent decisions |
| `--cpu` | false | Force CPU only |

### Manual Play (`manual`)

```bash
cargo run --release -- manual --rom kungfu.nes
```

Arrows: Move | Z: B (Punch) | X: A (Kick) | A: Select | S: Start | Space: Pause | Esc: Quit

### Random Baseline (`baseline`)

```bash
cargo run --release -- baseline --rom kungfu.nes
```

### RAM Explorer (`explore`)

```bash
cargo run --release -- explore --rom kungfu.nes
```

---

## Max Practical Workers

| Hardware | Recommended workers |
|---|---|
| 12 cores (this machine) | 11 (default) |
| General rule | CPU cores − 1 |

GPU does not increase the worker limit — emulator stepping is CPU-bound. The PPO model is small enough that GPU VRAM is not a bottleneck.

---

## Device Configuration

| Flag | Effect |
|---|---|
| (none) | CUDA on Linux, Metal on macOS, CPU fallback |
| `--cpu` | Force CPU only |

Your machine: RTX 4070 Ti, 12GB VRAM, power capped at 150W. CUDA available.

---

## Training Commands

```bash
cd /home/kenpeter/work/kungfu-nes

# Headless PPO training, GPU, 11 envs, 2M steps
cargo run --release -- train --rom kungfu.nes --timesteps 2000000 --num-envs 11

# Resume from a checkpoint file
cargo run --release -- train --rom kungfu.nes --timesteps 6000000 --num-envs 11 \
  --checkpoint-dir checkpoints_ppo \
  --resume checkpoints_ppo/ppo_step_4450567.safetensors

# Play with trained model (windowed)
cargo run --release -- play-ppo --rom kungfu.nes --model checkpoints_ppo/ppo_best.safetensors

# Manual play (keyboard)
cargo run --release -- manual --rom kungfu.nes

# Random baseline (10 episodes)
cargo run --release -- baseline --rom kungfu.nes
```

---

## Checkpoints (saved in `--checkpoint-dir`, default `checkpoints_ppo/`)

| File | Description |
|---|---|
| `ppo_final.safetensors` | Final model at end of training run |
| `ppo_best.safetensors` | Best model (highest episode return during training) |
| `ppo_step_XXXXXXX.safetensors` | Periodic checkpoint every N steps |
| `ppo_meta.json` | Training progress (episode, steps, best return) |

Resume: `--resume <path to .safetensors file>` (must be a file path, not a directory)

---

## Training Results — Completed Run

| Metric | Value |
|---|---|
| Algorithm | PPO |
| Total steps | 6,000,005 |
| Starting step | 4,450,567 |
| Steps added | ~1,550,000 |
| Runtime | 29 minutes (1,737s) |
| Best episode return | 427.5 |
| Total episodes | 4,773 |
| Final checkpoint | `checkpoints_ppo/ppo_final.safetensors` |
| Best checkpoint | `checkpoints_ppo/ppo_best.safetensors` |
| GPU | RTX 4070 Ti @ 150W power cap |
| Envs | 11 parallel |
| Frame skip | 2 |

---

## Source Files

| File | Purpose |
|---|---|
| `src/main.rs` | Entry point (train/play-ppo/manual/baseline/explore) |
| `src/lib.rs` | Crate root, `STATE_DIM = 106`, `Features = [f32; 106]` |
| `src/ppo.rs` | PPO agent, attention layer, training loop, PpoArgs/PlayPpoArgs |
| `src/env.rs` | NES emulator wrapper, RAM map constants, action enum, reward config |
| `src/audio.rs` | Audio output |
| `ab.md` | This architecture reference |
| `RAM_MAP.md` | Full RAM address documentation |

---

## Reward Shaping

Custom reward function: score points, damage enemies, complete floors, beat the boss. Full details in `src/env.rs` RewardConfig.

Key knobs:
- `boss_damage_multiplier: 6.0` (raised to encourage boss engagement over avoidance)
- `knife_dodge_bonus: 2.0` (encourages jumping over low knives)
- `death_penalty: -75.0`
- `time_penalty: -0.002` per frame
- `floor_completion_bonus: 20.0`

---

## Roadmap / Plan

### Status (Dec 25 2026)

**Training — in progress** (background PID, log `kungfu_ppo_fast_train.log`)
- Command: `train --rom kungfu.nes --timesteps 3000000 --frame-skip 4 --num-envs 12`
- Previous full run: 6M steps at frame_skip=2 took ~29 min (1737s). This run: 3M steps at frame_skip=4, expected ~7–10 min.
- Stale checkpoints `checkpoints_ppo/` and `checkpoints_jump/` were deleted before this run.

**Bug fix — verified**
- Movement-reward parity inverted in `src/env.rs` is FIXED.
  - RAM byte is 0-based (0=floor1 … 4=floor5); odd game floors scroll right, even scroll left → byte parity is opposite to game-floor parity.
  - `cur.floor.is_multiple_of(2)` → progress = `cur - start` (scroll right); otherwise `start - cur` (scroll left).
- 6 unit tests in `src/env.rs` (`movement_direction_tests`) prove per-floor direction; all pass.
- Lean proofs in `Proof.lean` (`movement_rule_consistent_on_all_floors`, `even_byte_rightward_positive`, `odd_byte_leftward_positive`, `byte_parity_opposite_game_floor`).
- Full test suite: **35/35 pass** (`cargo test --release`).

**Why the old model was bad**
- `ppo_best.safetensors`/`ppo_final.safetensors` were trained with the inverted reward, so the agent learned to move left on floor 1. The code is correct; those models are stale and were deleted.

---

### Checkpoint Management (NEW — 2 files only)

Replaced the old `ppo_step_XXXXXXX.safetensors` accumulation (hundreds of files) with a two-file rotation:

| File | Purpose |
|---|---|
| `ppo_latest.safetensors` | Latest model (saved every 100k steps) |
| `ppo_latest_prev.safetensors` | Copy of previous latest — resume backup |
| `ppo_best.safetensors` | Best model by episode return |
| `ppo_meta.json` | Steps, best return, episode count |

At each 100k-step save: copy `ppo_latest` → `ppo_latest_prev`, then save new `ppo_latest`. Old `ppo_step_*.safetensors` are auto-removed on training start.

Resume: `--resume checkpoints_ppo/ppo_latest.safetensors` (or `_prev` if latest is corrupted).

---

### Immediate Next Steps (in order)

1. **Wait for current training to finish** (PID running `kungfu_ppo_fast_train.log`). Do not interrupt.
2. **Evaluate**: `bash scripts/eval_floors.sh` → `eval_ledger.json`. Confirm all 5 floors ≥80% pass, target even-floor scores (2, 4) rising toward odd-floor levels.
3. **Visual check**: `play-ppo --rom kungfu.nes --model checkpoints_ppo/ppo_latest.safetensors --ui` — confirm agent moves right on floor 1 (scroll-right) and left on floor 2 (scroll-left).
4. **Curriculum** (if even floors still weak): `train --start-floor 2` then `--start-floor 4`, re-eval.

---

### Future Experiment: Neural Network of Transformers (NNT)

**Do NOT start while current training is running.** This is a new branch after the PPO baseline is verified.

**Why consider NNT:** The current agent feeds one 106-dim state into a single network ("one notebook"). NNT distributes computation across 64 cells, each with its own state vector, exchanging lightweight "sticky notes" via a static linear communication channel. Proven better on long-horizon sequence tasks (sorting, addition, reversal) with fewer parameters.

**What would change for Kung Fu:**
- `src/ppo.rs` `Actor`/`Critic` → new `src/ppo_nnt.rs` with `Cell` struct (own state, Transformer block), pass loop (P synchronous passes), communication channel (scaled copies + rank-1 maps), bottom-to-top grid read-out to 13 action logits.
- State features (106-dim) would be split/replicated across cell states; read-out head averages top-layer states to action logits.
- GPU-bound model fits in VRAM; CPU-bound emulator remains the throughput bottleneck regardless of architecture.

**Success criteria vs PPO baseline:** NNT must match or exceed PPO per-floor pass rate and score on all 5 floors, ideally with faster learning on scroll-left floors (2, 4) thanks to separate cell states holding floor-specific context.

**Files to create (future):** `src/ppo_nnt.rs`, `src/cell.rs`, `src/channel.rs`, `examples/nnt_play.rs`, tests in `tests/test_nnt.rs`, Lean proofs in `Proof.lean` for channel/read-out shape preservation.

---

### Source Files (current)

| File | Purpose |
|---|---|
| `src/main.rs` | Entry point (train/play-ppo/manual/baseline/explore) |
| `src/lib.rs` | Crate root, `STATE_DIM = 106`, `Features = [f32; 106]` |
| `src/ppo.rs` | PPO agent, attention layer, training loop, PpoArgs/PlayPpoArgs |
| `src/env.rs` | NES emulator wrapper, RAM map constants, action enum, reward config, movement-direction tests |
| `src/audio.rs` | Audio output |
| `ab.md` | This architecture reference |
| `RAM_MAP.md` | Full RAM address documentation |
| `Proof.lean` | Lean proofs: state dim, action count, GAE terminal, PPO finite stats, attention shape, movement direction |
| `tests/test_real_rom_training.rs` | Integration tests (7 tests vs real ROM) |
| `PLAN.md` | Per-floor eval ledger & monitoring plan |