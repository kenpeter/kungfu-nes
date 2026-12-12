# Kung Fu NES — ab.md (Architecture & Reference)

Project: `/home/kenpeter/work/kungfu-nes/`
ROM: `/home/kenpeter/work/kungfu-nes/kungfu.nes` (40KB)

---

## PPO Architecture

The PPO agent uses a simpler actor-critic architecture with 3-layer MLPs:

```
State [f32; 99]
    │
    ├──→ Actor (policy): fc1 → ReLU → fc2 → ReLU → fc3 → logits(13 actions)
    │                                     (hidden_size=256 default)
    │
    └──→ Critic (value): fc1 → ReLU → fc2 → ReLU → fc3 → value V(s) (1 scalar)
                                              (hidden_size=256 default)
```

**Actor network** (`src/ppo.rs:61-81`):
- 3 fully connected layers: STATE_DIM → hidden → hidden → Action::COUNT
- ReLU activation between layers
- Output: raw logits for all 13 actions

**Critic network** (`src/ppo.rs:84-104`):
- 3 fully connected layers: STATE_DIM → hidden → hidden → 1
- ReLU activation between layers
- Output: state value V(s) (single scalar)

**PPO training** (`src/ppo.rs:259-349`):
- Clipped surrogate objective with clip_range=0.2
- Generalized Advantage Estimation (GAE) with gamma=0.99, lambda=0.95
- Multiple epochs (default 4) over minibatches
- Entropy bonus (ent_coef=0.01) and value loss (vf_coef=0.5)

---

## Overview

DQN reinforcement learning agent for Kung Fu Master (Spartan X) on NES.
- Language: Rust
- ML framework: candle (Hugging Face)
- Device: CUDA on Linux (GPU), CPU fallback
- Input: NES RAM directly (no screen capture)
- State: 99-dimensional feature vector
- Actions: 13 discrete actions
- Network: Dueling DQN + Double DQN + experience replay

---

## RAM Map — 66 Addresses

### Scalar addresses (18)

| Address | Name | Size | Description |
|---|---|---|---|
| `0x005C` | PLAYER_LIVES | 1 byte | Remaining lives (0-5, 3 at start) |
| `0x00D4` | PLAYER_X | 1 byte | Player horizontal position (screen-space, 0-255) |
| `0x00D3` | BOSS_X | 1 byte | Boss horizontal position (screen-space, 0-255) |
| `0x00B6` | PLAYER_Y | 1 byte | Player vertical position (screen-space, 0-255) |
| `0x00B5` | BOSS_Y | 1 byte | Boss vertical position (screen-space, 0-255) |
| `0x04A6` | PLAYER_HP | 1 byte | Player health (0-48, `0xFF` sentinel during death) |
| `0x036E` | PLAYER_POSE | 1 byte | Player pose/animation index |
| `0x036F` | PLAYER_STATE | 1 byte | Player direction + attack state (low nibble: direction/stance, high nibble: attack type) |
| `0x0065` | PAGE | 1 byte | Screen/page number for horizontal scroll |
| `0x0062` | GAME_MODE | 1 byte | Game mode |
| `0x003A` | START_TIMER | 1 byte | Start timer |
| `0x00C5` | BOSS_FACING | 1 byte | Boss facing direction (0/non-zero) |
| `0x00BC` | BOSS_ATTACK | 1 byte | Boss attack state (cycles 0-9) |
| `0x00E4` | BOSS_ACTIVE | 1 byte | Boss active (0=inactive, 1=active, 0x7F=died) |
| `0x03B1` | KILL_COUNTER | 1 byte | Total enemies defeated (monotonic, wraps at 255) |
| `0x0373` | SHRUG_COUNTER | 1 byte | Enemies hugging player (0-4) |
| `0x04A5` | BOSS_HP | 1 byte | Boss health (0-48) |
| `0x005F` | FLOOR | 1 byte | Current stage/floor level |

### Array addresses (14 arrays = 48 individual bytes)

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
| SCORE_DIGITS | 6 | `0x0531`–`0x0536` | BCD-encoded score digits (low nibble 0-9) |
| TOP_SCORE_DIGITS | 6 | `0x0501`–`0x0506` | BCD-encoded top score digits |
| TIMER_DIGITS | 4 | `0x0390`–`0x0393` | BCD-encoded timer digits |

**Total: 66 unique RAM addresses** (18 scalar + 48 array bytes)

---

## State Space

| Property | Value |
|---|---|
| STATE_DIM | 99 |
| Type | `[f32; 99]` |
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

## Network Architecture

| Component | Detail |
|---|---|
| Framework | candle (Hugging Face ML for Rust) |
| Input | 99 features (f32) |
| Hidden 1 | Linear(99 → hidden_size) + ReLU |
| Hidden 2 | Linear(hidden_size → hidden_size) + ReLU |
| Dueling Value Stream | Linear → ReLU → Linear → 1 scalar |
| Dueling Advantage Stream | Linear → ReLU → Linear → 13 Q-values |
| Output | Q-values for 13 actions |
| Loss | Huber loss (smooth L1) |
| Optimizer | AdamW |
| Target update | Soft update (tau=0.005) |
| Gradient clipping | Yes (max_grad_norm) |

### PPO Architecture

The PPO agent uses a simpler actor-critic architecture with 3-layer MLPs:

```
State [f32; 99]
    │
    ├──→ Actor (policy): fc1 → ReLU → fc2 → ReLU → fc3 → logits(13 actions)
    │                                     (hidden_size=256 default)
    │
    └──→ Critic (value): fc1 → ReLU → fc2 → ReLU → fc3 → value V(s) (1 scalar)
                                              (hidden_size=256 default)
```

**Actor network** (`src/ppo.rs:61-81`):
- 3 fully connected layers: STATE_DIM → hidden → hidden → Action::COUNT
- ReLU activation between layers
- Output: raw logits for all 13 actions

**Critic network** (`src/ppo.rs:84-104`):
- 3 fully connected layers: STATE_DIM → hidden → hidden → 1
- ReLU activation between layers
- Output: state value V(s) (single scalar)

**PPO training** (`src/ppo.rs:259-349`):
- Clipped surrogate objective with clip_range=0.2
- Generalized Advantage Estimation (GAE) with gamma=0.99, lambda=0.95
- Multiple epochs (default 4) over minibatches
- Entropy bonus (ent_coef=0.01) and value loss (vf_coef=0.5)

---

## Training Modes

### Single Environment (`train`)
```
cargo run --release -- train --rom kungfu.nes --timesteps 2000000
```
- 1 NES emulator instance
- Headless by default (no `--render`)
- GPU (CUDA) by default on Linux

### Parallel Environment (`train-parallel`)
```
cargo run --release -- train-parallel --rom kungfu.nes --timesteps 2000000 --workers 8
```
- Multiple NES emulator instances on separate CPU threads
- Default workers: `available_parallelism() - 1` (min 2)
- On 12-core machine: default 11 workers
- Shared model weights via `Arc<RwLock<WeightSnapshot>>`
- Central replay buffer, workers push transitions
- GPU for model inference/training, CPU for emulator stepping

### Max practical workers
| Hardware | Recommended workers |
|---|---|
| 12 cores (this machine) | 8-11 |
| General rule | CPU cores − 1 |

GPU does not increase the worker limit — emulator stepping is CPU-bound. The DQN model is small enough that GPU VRAM is not a bottleneck.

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

# Headless training, single env, GPU
cargo run --release -- train --rom kungfu.nes --timesteps 2000000

# Headless training, parallel, 8 workers, GPU
cargo run --release -- train-parallel --rom kungfu.nes --timesteps 2000000 --workers 8

# Training with render window
cargo run --release -- train --render --rom kungfu.nes --timesteps 2000000

# CPU-only training
cargo run --release -- train --cpu --rom kungfu.nes --timesteps 2000000

# Play with trained model
cargo run --release -- play --rom kungfu.nes --model checkpoints/best.safetensors

# Manual play (keyboard)
cargo run --release -- manual --rom kungfu.nes
```

---

## Checkpoints (saved in `--checkpoint-dir`, default `checkpoints/`)

| File | Description |
|---|---|
| `best.safetensors` | Best model (100-episode avg reward during training) |
| `eval_best.safetensors` | Best model (periodic greedy eval) |
| `model.safetensors` | Current online network |
| `target.safetensors` | Target network |
| `optimizer.json` | Optimizer hyperparameters (for resume) |
| `replay.bin` | Experience replay buffer |
| `meta.json` | Training progress (episode, epsilon, steps) |

Resume: `--resume <directory>`

---

## Reward Shaping

Custom reward function: score points, damage enemies, complete floors, beat the boss. Full details in `src/env.rs` RewardConfig.

---

## Source Files

| File | Purpose |
|---|---|
| `src/main.rs` | Entry point (train/play/manual/baseline/explore/train-parallel) |
| `src/lib.rs` | Crate root, `STATE_DIM = 99`, `Features = [f32; 99]` |
| `src/dqn.rs` | DQN agent, dueling network, replay buffer, Double DQN training step |
| `src/env.rs` | NES emulator wrapper, RAM map constants, action enum, reward config |
| `src/eval.rs` | Evaluation loop |
| `src/train_parallel.rs` | Multi-worker parallel training |
| `src/audio.rs` | Audio output |
| `RAM_MAP.md` | Full RAM address documentation |

---

## Key Implementation Details

- **Double DQN:** Online net selects action, target net evaluates Q-value (reduces overestimation bias)
- **Experience replay:** `VecDeque` buffer, random sampling for training batches
- **Train frequency:** `train_step()` only runs every `train_freq` steps, after `learn_start` transitions in buffer
- **Target network:** Soft update with tau=0.005
- **Epsilon-greedy:** Exploration rate decays over training
- **Frame skip:** Configurable (default 4 frames between agent decisions)
- **Checkpointing:** Full state including optimizer, replay buffer, and metadata for resume