use anyhow::Result;
use candle_core::backprop::GradStore;
use candle_core::{D, Device, DType, Tensor, Var};
use candle_nn::ops::{log_softmax, softmax};
use candle_nn::{AdamW, Linear, Module, Optimizer, ParamsAdamW, VarBuilder, VarMap};
use clap::Parser;
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::Instant;

use crate::env::{Action, EnvConfig, NesEnv, RewardConfig};
use crate::{Features, STATE_DIM};

// =============================================================================
// PPO — the default training algorithm (see `Commands::Train`/`Commands::Ppo`
// and the no-subcommand default in main.rs). DQN remains available explicitly
// via `train-dqn` / `train-parallel`.
// =============================================================================

#[derive(Debug, Clone)]
pub struct PpoConfig {
    pub hidden_size: usize,
    pub gamma: f64,
    pub gae_lambda: f64,
    pub clip_range: f64,
    pub vf_coef: f64,
    pub ent_coef: f64,
    pub max_grad_norm: f64,
    pub lr: f64,
    pub weight_decay: f64,
    pub epochs: usize,
    pub minibatch_size: usize,
    pub rollout_len: usize,
    pub total_timesteps: u64,
}

impl Default for PpoConfig {
    fn default() -> Self {
        Self {
            hidden_size: 256,
            gamma: 0.99,
            gae_lambda: 0.95,
            clip_range: 0.2,
            vf_coef: 0.5,
            ent_coef: 0.01,
            max_grad_norm: 0.5,
            lr: 3e-4,
            weight_decay: 1e-5,
            epochs: 4,
            minibatch_size: 256,
            rollout_len: 2048,
            total_timesteps: 2_000_000,
        }
    }
}

/// Number of attention heads used by both the actor and the critic.
pub const NUM_ATTENTION_HEADS: usize = 2;

/// Multi-head scaled dot-product attention over a flat activation vector.
///
/// Input/output are 2D, `[batch, hidden]`: Q/K/V are projected and reshaped
/// to `[batch, num_heads, head_dim]`, treating each head's subspace as a
/// token, so with 2 heads the attention matrix is `[batch, 2, 2]` and heads
/// mix each other's features. A residual connection (`x + attn(x)`) plus a
/// zero-initialized output projection make the block an exact identity at
/// initialization, so it can be inserted into a checkpoint trained without
/// attention without disturbing the existing policy.
pub struct AttentionLayer {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    out_proj: Linear,
    num_heads: usize,
    head_dim: usize,
    scale: f64,
}

impl AttentionLayer {
    pub fn new(vs: VarBuilder, hidden_size: usize, num_heads: usize) -> Result<Self> {
        anyhow::ensure!(num_heads > 0, "num_heads must be > 0");
        anyhow::ensure!(
            hidden_size % num_heads == 0,
            "hidden_size ({hidden_size}) must be divisible by num_heads ({num_heads})"
        );
        let head_dim = hidden_size / num_heads;
        let scale = (head_dim as f64).sqrt();
        // Zero-init the output projection: the block starts as the identity
        // (residual passthrough) and the attention branch grows from there.
        let out_vs = vs.pp("out");
        let out_weight = out_vs.get_with_hints(
            (hidden_size, hidden_size),
            "weight",
            candle_nn::Init::Const(0.0),
        )?;
        let out_bias = out_vs.get_with_hints(
            hidden_size,
            "bias",
            candle_nn::Init::Const(0.0),
        )?;
        Ok(Self {
            q_proj: candle_nn::linear(hidden_size, hidden_size, vs.pp("q"))?,
            k_proj: candle_nn::linear(hidden_size, hidden_size, vs.pp("k"))?,
            v_proj: candle_nn::linear(hidden_size, hidden_size, vs.pp("v"))?,
            out_proj: Linear::new(out_weight, Some(out_bias)),
            num_heads,
            head_dim,
            scale,
        })
    }

    /// Forward pass: `[batch, hidden] -> [batch, num_heads, head_dim]` per
    /// head, `softmax(QK^T / sqrt(d_k)) V`, concat heads, output projection,
    /// plus the residual `x`.
    pub fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let batch = x.dims()[0];
        let to_heads = |t: Tensor| t.reshape((batch, self.num_heads, self.head_dim));
        let q = to_heads(self.q_proj.forward(x)?)?;
        let k = to_heads(self.k_proj.forward(x)?)?;
        let v = to_heads(self.v_proj.forward(x)?)?;

        let attn_scores = (q.matmul(&k.transpose(1, 2)?)? / self.scale)?;
        let attn_weights = softmax(&attn_scores, D::Minus1)?;
        let out = attn_weights.matmul(&v)?.reshape((batch, self.num_heads * self.head_dim))?;

        let out = self.out_proj.forward(&out)?;
        x.broadcast_add(&out)
    }
}

impl Default for AttentionLayer {
    fn default() -> Self {
        // Will need vs to initialize properly; use with caution
        panic!("AttentionLayer must be constructed via new(), not Default")
    }
}

/// Actor: state -> action logits.
pub struct Actor {
    fc1: Linear,
    attention: AttentionLayer,
    fc2: Linear,
    fc3: Linear,
}

impl Actor {
    pub fn new(vs: VarBuilder, hidden: usize, num_heads: usize) -> Result<Self> {
        Ok(Self {
            fc1: candle_nn::linear(STATE_DIM, hidden, vs.pp("actor_fc1"))?,
            attention: AttentionLayer::new(vs.pp("attention"), hidden, num_heads)?,
            fc2: candle_nn::linear(hidden, hidden, vs.pp("actor_fc2"))?,
            fc3: candle_nn::linear(hidden, Action::COUNT, vs.pp("actor_fc3"))?,
        })
    }

    /// Forward pass with attention
    /// Flow: state -> f1 -> ReLU -> attention -> f2 -> ReLU -> f3 -> logits
    pub fn logits(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let h = self.fc1.forward(x)?.relu()?;
        let h = self.attention.forward(&h)?;
        let h = self.fc2.forward(&h)?.relu()?;
        self.fc3.forward(&h)
    }
}

/// Critic: state -> state value, shape (batch,).
pub struct Critic {
    fc1: Linear,
    attention: AttentionLayer,
    fc2: Linear,
    fc3: Linear,
}

impl Critic {
    pub fn new(vs: VarBuilder, hidden: usize, num_heads: usize) -> Result<Self> {
        Ok(Self {
            fc1: candle_nn::linear(STATE_DIM, hidden, vs.pp("critic_fc1"))?,
            attention: AttentionLayer::new(vs.pp("critic_attention"), hidden, num_heads)?,
            fc2: candle_nn::linear(hidden, hidden, vs.pp("critic_fc2"))?,
            fc3: candle_nn::linear(hidden, 1, vs.pp("critic_fc3"))?,
        })
    }

    pub fn value(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let h = self.fc1.forward(x)?.relu()?;
        let h = self.attention.forward(&h)?;
        let h = self.fc2.forward(&h)?.relu()?;
        self.fc3.forward(&h)?.squeeze(D::Minus1)
    }
}

#[derive(Debug, Clone, Default)]
pub struct PpoUpdateStats {
    pub policy_loss: f32,
    pub value_loss: f32,
    pub entropy: f32,
    pub approx_kl: f32,
}

pub struct PpoAgent {
    varmap: VarMap,
    actor: Actor,
    critic: Critic,
    optimizer: AdamW,
    device: Device,
    config: PpoConfig,
    rng: SmallRng,
}

fn clip_grad_norm(grads: &mut GradStore, vars: &[Var], max_norm: f64) -> Result<()> {
    if max_norm <= 0.0 {
        return Ok(());
    }
    let mut total_sq = 0.0f64;
    for var in vars {
        if let Some(g) = grads.get(var.as_tensor()) {
            total_sq += g.sqr()?.sum_all()?.to_scalar::<f32>()? as f64;
        }
    }
    let norm = total_sq.sqrt();
    if norm > max_norm {
        let coef = max_norm / (norm + 1e-6);
        for var in vars {
            if let Some(g) = grads.get(var.as_tensor()) {
                grads.insert(var.as_tensor(), g.affine(coef, 0.0)?);
            }
        }
    }
    Ok(())
}

impl PpoAgent {
    pub fn new(device: &Device, config: PpoConfig) -> Result<Self> {
        let varmap = VarMap::new();
        let actor_vb = VarBuilder::from_varmap(&varmap, DType::F32, device);
        let critic_vb = VarBuilder::from_varmap(&varmap, DType::F32, device);
        let actor = Actor::new(actor_vb, config.hidden_size, NUM_ATTENTION_HEADS)?;
        let critic = Critic::new(critic_vb, config.hidden_size, NUM_ATTENTION_HEADS)?;
        let optimizer = AdamW::new(
            varmap.all_vars(),
            ParamsAdamW {
                lr: config.lr,
                weight_decay: config.weight_decay,
                ..Default::default()
            },
        )?;
        Ok(Self {
            varmap,
            actor,
            critic,
            optimizer,
            device: device.clone(),
            config,
            rng: SmallRng::from_os_rng(),
        })
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        self.varmap.save(path)?;
        eprintln!("💾 PPO model saved to {}", path.display());
        Ok(())
    }

    /// Load weights from a checkpoint, tolerating variables that are absent
    /// from the file (e.g. the attention layers, which did not exist in
    /// checkpoints saved before they were added). Absent variables keep
    /// their fresh initialization; present variables must match shape.
    pub fn load(&mut self, path: &Path) -> Result<()> {
        let tensors = candle_core::safetensors::load(path, &self.device)?;
        let (mut loaded, mut fresh) = (0usize, Vec::new());
        {
            let mut data = self.varmap.data().lock().unwrap();
            for (name, var) in data.iter_mut() {
                match tensors.get(name) {
                    Some(t) => {
                        var.set(t)?;
                        loaded += 1;
                    }
                    None => fresh.push(name.clone()),
                }
            }
        }
        if fresh.is_empty() {
            eprintln!("📂 PPO model loaded from {}", path.display());
        } else {
            eprintln!(
                "📂 PPO model loaded from {} ({loaded} vars; {} kept at fresh init: {})",
                path.display(),
                fresh.len(),
                fresh.join(", ")
            );
        }
        Ok(())
    }

    pub fn value(&self, state: &Features) -> Result<f32> {
        let s = Tensor::from_slice(state, (1, STATE_DIM), &self.device)?;
        Ok(self.critic.value(&s)?.squeeze(0)?.to_scalar::<f32>()?)
    }

    /// Sample (or greedily pick) an action; returns (action, log_prob, value).
    pub fn act(&mut self, state: &Features, deterministic: bool) -> Result<(usize, f32, f32)> {
        let s = Tensor::from_slice(state, (1, STATE_DIM), &self.device)?;
        let logits = self.actor.logits(&s)?;
        let probs = softmax(&logits, D::Minus1)?.squeeze(0)?.to_vec1::<f32>()?;
        let value = self.critic.value(&s)?.squeeze(0)?.to_scalar::<f32>()?;

        let action = if deterministic {
            probs
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                .unwrap_or(0)
        } else {
            let mut r = self.rng.random::<f32>();
            let mut chosen = Action::COUNT - 1;
            for (i, p) in probs.iter().enumerate() {
                r -= p;
                if r <= 0.0 {
                    chosen = i;
                    break;
                }
            }
            chosen
        };
        let log_prob = probs[action].max(1e-8).ln();
        Ok((action, log_prob, value))
    }

    /// Batched `act` for vectorized envs: one forward pass for all envs,
    /// then sample per row. Returns (action, log_prob, value) per state.
    pub fn act_batch(
        &mut self,
        states: &[Features],
        deterministic: bool,
    ) -> Result<Vec<(usize, f32, f32)>> {
        let n = states.len();
        let flat: Vec<f32> = states.iter().flat_map(|s| s.iter().copied()).collect();
        let s = Tensor::from_vec(flat, (n, STATE_DIM), &self.device)?;
        let logits = self.actor.logits(&s)?;
        let probs = softmax(&logits, D::Minus1)?.to_vec2::<f32>()?;
        let values = self.critic.value(&s)?.to_vec1::<f32>()?;
        let mut out = Vec::with_capacity(n);
        for (row, value) in probs.iter().zip(values.iter()) {
            let action = if deterministic {
                row.iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(i, _)| i)
                    .unwrap_or(0)
            } else {
                let mut r = self.rng.random::<f32>();
                let mut chosen = Action::COUNT - 1;
                for (i, p) in row.iter().enumerate() {
                    r -= p;
                    if r <= 0.0 {
                        chosen = i;
                        break;
                    }
                }
                chosen
            };
            let log_prob = row[action].max(1e-8).ln();
            out.push((action, log_prob, *value));
        }
        Ok(out)
    }

    /// One PPO update over a collected rollout. Advantages are normalized here.
    pub fn update(
        &mut self,
        states: &Tensor,
        actions: &Tensor,
        old_log_probs: &Tensor,
        advantages_in: &Tensor,
        returns: &Tensor,
    ) -> Result<PpoUpdateStats> {
        use rand::seq::SliceRandom;

        let n = states.dims()[0];
        let adv_vec = advantages_in.to_vec1::<f32>()?;
        let mean = adv_vec.iter().sum::<f32>() / adv_vec.len() as f32;
        let std = (adv_vec.iter().map(|a| (a - mean).powi(2)).sum::<f32>()
            / adv_vec.len() as f32)
            .sqrt()
            .max(1e-8);
        let norm_adv: Vec<f32> = adv_vec.iter().map(|a| (a - mean) / std).collect();
        let advantages = Tensor::from_vec(norm_adv, (n,), &self.device)?;

        let vars = self.varmap.all_vars();
        let mut stats = PpoUpdateStats::default();
        let mut n_mb = 0f32;
        let mut indices: Vec<usize> = (0..n).collect();

        for _epoch in 0..self.config.epochs {
            indices.shuffle(&mut self.rng);
            for chunk in indices.chunks(self.config.minibatch_size) {
                let idx = Tensor::from_vec(
                    chunk.iter().map(|&i| i as u32).collect::<Vec<u32>>(),
                    (chunk.len(),),
                    &self.device,
                )?;
                let s = states.index_select(&idx, 0)?;
                let a = actions.index_select(&idx, 0)?;
                let old_lp = old_log_probs.index_select(&idx, 0)?;
                let adv = advantages.index_select(&idx, 0)?;
                let ret = returns.index_select(&idx, 0)?;

                let logits = self.actor.logits(&s)?;
                let log_probs = log_softmax(&logits, D::Minus1)?;
                let new_lp = log_probs.gather(&a.unsqueeze(1)?, 1)?.squeeze(1)?;
                let log_ratio = new_lp.broadcast_sub(&old_lp)?;
                let ratio = log_ratio.exp()?;

                let surr1 = ratio.mul(&adv)?;
                let surr2 = ratio
                    .clamp(1.0 - self.config.clip_range, 1.0 + self.config.clip_range)?
                    .mul(&adv)?;
                let pg_loss = surr1.minimum(&surr2)?.affine(-1.0, 0.0)?.mean_all()?;

                let values = self.critic.value(&s)?;
                let v_loss = values.sub(&ret)?.sqr()?.mean_all()?;

                let probs = softmax(&logits, D::Minus1)?;
                let entropy = probs
                    .mul(&log_probs)?
                    .sum(D::Minus1)?
                    .affine(-1.0, 0.0)?
                    .mean_all()?;

                // approx KL = mean((ratio - 1) - log_ratio)
                let approx_kl = ratio
                    .affine(1.0, -1.0)?
                    .broadcast_sub(&log_ratio)?
                    .mean_all()?;

                let loss = pg_loss
                    .add(&v_loss.affine(self.config.vf_coef, 0.0)?)?
                    .sub(&entropy.affine(self.config.ent_coef, 0.0)?)?;

                let mut grads = loss.backward()?;
                clip_grad_norm(&mut grads, &vars, self.config.max_grad_norm)?;
                self.optimizer.step(&grads)?;

                stats.policy_loss += pg_loss.to_scalar::<f32>()?;
                stats.value_loss += v_loss.to_scalar::<f32>()?;
                stats.entropy += entropy.to_scalar::<f32>()?;
                stats.approx_kl += approx_kl.to_scalar::<f32>()?;
                n_mb += 1.0;
            }
        }

        if n_mb > 0.0 {
            stats.policy_loss /= n_mb;
            stats.value_loss /= n_mb;
            stats.entropy /= n_mb;
            stats.approx_kl /= n_mb;
        }
        Ok(stats)
    }
}

/// Generalized advantage estimation. `values[t]` is V(s_t); `last_value`
/// bootstraps a rollout that ends mid-episode (ignored when the last step
/// is terminal). Returns `(advantages, returns)` with `returns = adv + values`.
pub fn compute_gae(
    rewards: &[f32],
    values: &[f32],
    dones: &[bool],
    last_value: f32,
    gamma: f64,
    lambda: f64,
) -> (Vec<f32>, Vec<f32>) {
    let n = rewards.len();
    debug_assert_eq!(values.len(), n);
    debug_assert_eq!(dones.len(), n);
    let mut advantages = vec![0.0f32; n];
    let mut gae = 0.0f32;
    for t in (0..n).rev() {
        let nonterminal = if dones[t] { 0.0 } else { 1.0 };
        let next_value = if t + 1 < n { values[t + 1] } else { last_value };
        let delta = rewards[t] + (gamma as f32) * next_value * nonterminal - values[t];
        gae = delta + (gamma * lambda) as f32 * nonterminal * gae;
        advantages[t] = gae;
    }
    let returns: Vec<f32> = advantages
        .iter()
        .zip(values)
        .map(|(a, v)| a + v)
        .collect();
    (advantages, returns)
}

fn select_device(cpu: bool) -> Device {
    if cpu {
        return Device::Cpu;
    }
    #[cfg(target_os = "macos")]
    {
        Device::new_metal(0).unwrap_or(Device::Cpu)
    }
    #[cfg(not(target_os = "macos"))]
    {
        Device::new_cuda(0).unwrap_or(Device::Cpu)
    }
}

// =============================================================================
// CLI args (defined here, like TrainParallelArgs, so `train`, `ppo` and the
// bare default invocation all construct the same PPO configuration).
// =============================================================================

#[derive(Parser, Debug, Clone)]
pub struct PpoArgs {
    #[arg(long, default_value = "kungfu.nes")]
    pub rom: PathBuf,
    #[arg(long, default_value = "60000000")]
    pub timesteps: u64,
    #[arg(long, default_value = "2")]
    pub frame_skip: u32,
    /// Parallel vector envs (worker threads, lockstep rounds).
    #[arg(long, default_value = "11")]
    pub num_envs: usize,
    #[arg(long, default_value = "checkpoints_ppo")]
    pub checkpoint_dir: PathBuf,
    #[arg(long)]
    pub resume: Option<PathBuf>,
    #[arg(long, default_value_t = false)]
    pub cpu: bool,
    #[arg(long, default_value_t = false)]
    pub no_clock: bool,
    #[arg(long, default_value_t = false)]
    pub real_time: bool,
    /// Start every episode on this game floor (1..=5; 0 = normal floor-1 start).
    #[arg(long, default_value_t = 0)]
    pub start_floor: u8,
    /// Base learning rate, linearly decayed to 10% by `--timesteps`.
    /// Raise this for curriculum stages on a new floor (the decay factor
    /// at a resumed step count can otherwise collapse the effective rate).
    #[arg(long, default_value = "0.0003")]
    pub lr: f64,
    /// Anti-forgetting rehearsal rate per earlier floor: total rehearsal
    /// share = min(50%, this × (start_floor − 1)), split uniformly among
    /// earlier floors. 0.0 = off. Ignored for start floors 0 and 1.
    #[arg(long, default_value = "0.0")]
    pub rehearsal_per_floor_prob: f64,
    /// Gated curriculum: train on `--start-floor`, and advance to the next
    /// floor only after ≥80% of eval episodes reach it (no step limit per
    /// floor; retries add 1M steps). After floor 5, train the full game.
    #[arg(long, default_value_t = false)]
    pub curriculum: bool,
}

impl Default for PpoArgs {
    fn default() -> Self {
        Self {
            rom: PathBuf::from("kungfu.nes"),
            timesteps: 60_000_000,
            frame_skip: 2,
            num_envs: 11,
            checkpoint_dir: PathBuf::from("checkpoints_ppo"),
            resume: None,
            cpu: false,
            no_clock: false,
            real_time: false,
            start_floor: 0,
            lr: 3e-4,
            rehearsal_per_floor_prob: 0.0,
            curriculum: false,
        }
    }
}

#[derive(Parser, Debug, Clone)]
pub struct PlayPpoArgs {
    #[arg(long, default_value = "kungfu.nes")]
    pub rom: PathBuf,
    #[arg(long)]
    pub model: PathBuf,
    #[arg(long, default_value = "5")]
    pub episodes: usize,
    #[arg(long, default_value = "2")]
    pub frame_skip: u32,
    #[arg(long, default_value_t = false)]
    pub cpu: bool,
    /// Show a window and let the (stochastic) agent play on screen.
    /// Headless mode uses the greedy action instead.
    #[arg(long, default_value_t = false)]
    pub ui: bool,
    /// Sample actions from the policy instead of greedy argmax
    /// (matches training conditions; greedy collapses on this agent).
    #[arg(long, default_value_t = false)]
    pub stochastic: bool,
    /// Start every episode on this game floor (1..=5; 0 = normal floor-1 start).
    #[arg(long, default_value_t = 0)]
    pub start_floor: u8,
}

// =============================================================================
// Training / playing
// =============================================================================

// =============================================================================
// Vectorized (parallel) env workers for PPO training
// =============================================================================

enum VecCmd {
    /// Reset the worker's env onto the given game floor (0 = normal start).
    Reset(u8),
    Step(Action),
}

/// Curriculum gate: a floor counts as clean when at least this fraction
/// of evaluation episodes reach the next floor.
const CLEAN_THRESHOLD: f64 = 0.80;
const EVAL_EPISODES: usize = 20;
const STAGE_RETRY_STEPS: u64 = 1_000_000;

/// First training chunk for a curriculum stage on `floor` (0 = full game).
fn stage_initial_steps(floor: u8) -> u64 {
    match floor {
        2 => 4_000_000,
        0 => 3_000_000,
        _ => 2_000_000,
    }
}

fn is_clean(rate: f64) -> bool {
    rate >= CLEAN_THRESHOLD
}

/// Play `episodes` stochastic episodes starting on `floor` and return the
/// fraction that reached a later floor (floor byte changed from its start
/// value; for floor 5 that includes wrapping to the full-game loop).
fn eval_clean_rate(
    agent: &mut PpoAgent,
    rom: &Path,
    floor: u8,
    episodes: usize,
    frame_skip: u32,
) -> Result<f64> {
    let cfg = EnvConfig {
        frame_skip,
        sticky_action_prob: 0.0,
        start_floor: floor,
        ..Default::default()
    };
    let mut env = NesEnv::new(rom.to_path_buf(), true, cfg, RewardConfig::default())?;
    let mut clean = 0usize;
    for _ in 0..episodes {
        let mut state = env.reset()?;
        let start_byte = env.prev_state.floor;
        let mut reached_next = false;
        for _ in 0..40_000 {
            let (idx, _, _) = agent.act(&state, false)?;
            let r = env.step(Action::from_index(idx))?;
            state = r.state;
            if r.playing && env.prev_state.floor != start_byte {
                reached_next = true;
            }
            if r.done {
                break;
            }
        }
        if reached_next {
            clean += 1;
        }
    }
    Ok(clean as f64 / episodes.max(1) as f64)
}

/// Pick the floor for an episode reset (anti-forgetting rehearsal).
/// `per_floor_prob` is the rehearsal share *per earlier floor*: total
/// rehearsal probability grows with the number of earlier floors
/// (`per_floor_prob × (primary - 1)`), capped at 50% so the stage's new
/// floor always keeps at least half of episodes. Rehearsal episodes choose
/// uniformly among earlier floors `1..primary`. Primary ≤ 1 (floor 1 or
/// full-game stage) always returns itself.
fn pick_reset_floor(rng: &mut SmallRng, primary: u8, per_floor_prob: f64) -> u8 {
    if primary <= 1 || per_floor_prob <= 0.0 {
        return primary;
    }
    let total_rehearsal = (per_floor_prob * (primary - 1) as f64).min(0.5);
    if rng.random::<f64>() < total_rehearsal {
        rng.random_range(1..primary)
    } else {
        primary
    }
}

enum VecOut {
    Reset(Features),
    Step(crate::env::StepResult),
}

/// One worker thread owns one `NesEnv` (as in `train_parallel`). Commands are
/// lockstep rounds from the main thread, so rollouts stay strictly on-policy.
fn vec_worker(
    rx: mpsc::Receiver<VecCmd>,
    tx: mpsc::Sender<VecOut>,
    rom: PathBuf,
    env_config: EnvConfig,
    no_clock: bool,
) {
    let mut env = match NesEnv::new(rom, true, env_config, RewardConfig::default()) {
        Ok(env) => env,
        Err(e) => {
            eprintln!("[vec-env] failed to create env: {e:#}");
            return;
        }
    };
    env.set_clock_enabled(!no_clock);
    while let Ok(cmd) = rx.recv() {
        let out = match cmd {
            VecCmd::Reset(floor) => {
                env.env_config.start_floor = floor;
                match env.reset() {
                    Ok(f) => VecOut::Reset(f),
                    Err(e) => {
                        eprintln!("[vec-env] reset failed: {e:#}");
                        return;
                    }
                }
            }
            VecCmd::Step(action) => {
                // Absorb non-playing (state-machine) steps inside the worker so
                // the main thread only ever sees stored, playing transitions.
                loop {
                    match env.step(action) {
                        Ok(r) if r.playing => break VecOut::Step(r),
                        Ok(r) if r.game_over => {
                            if let Err(e) = env.reset() {
                                eprintln!("[vec-env] reset after game over failed: {e:#}");
                                return;
                            }
                            let _ = r;
                        }
                        Ok(_) => continue,
                        Err(e) => {
                            eprintln!("[vec-env] step failed: {e:#}");
                            return;
                        }
                    }
                }
            }
        };
        if tx.send(out).is_err() {
            break;
        }
    }
}

fn save_meta(dir: &Path, total_steps: u64, best_ep_return: f64, episode: u64) -> Result<()> {
    let meta = serde_json::json!({
        "total_steps": total_steps,
        "best_ep_return": best_ep_return,
        "episode": episode,
    });
    std::fs::write(
        dir.join("ppo_meta.json"),
        serde_json::to_string_pretty(&meta)?,
    )?;
    Ok(())
}

/// Per-floor training ledger (`curriculum_log.json` in the checkpoint dir):
/// cumulative steps spent on each floor across all runs recording here,
/// keyed by game floor ("0" = full-game start). The caller maintains the
/// cumulative counts (seeded from this file via `load_floor_steps`) because
/// rehearsal resets mix floors within a run. Updated at stage start, every
/// checkpoint save, and stage end.
fn log_curriculum_progress(
    dir: &Path,
    floor: u8,
    steps_on_floor: u64,
    total_steps: u64,
    episode: u64,
    avg100: Option<f64>,
    status: &str,
) -> Result<()> {
    let path = dir.join("curriculum_log.json");
    let mut root: serde_json::Value = std::fs::read_to_string(&path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .filter(|v: &serde_json::Value| v["floors"].is_object())
        .unwrap_or_else(|| serde_json::json!({ "floors": {} }));
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let key = floor.to_string();
    let floors = root["floors"].as_object_mut().expect("checked above");
    let entry = floors.entry(key).or_insert_with(|| {
        serde_json::json!({
            "floor": floor,
            "first_step": total_steps,
            "avg100_latest": null,
        })
    });
    let first_step = entry["first_step"].as_u64().unwrap_or(total_steps);
    let avg100_latest = avg100
        .or_else(|| entry["avg100_latest"].as_f64())
        .map(serde_json::Value::from);
    *entry = serde_json::json!({
        "floor": floor,
        "first_step": first_step,
        "last_step": total_steps,
        "steps_on_floor": steps_on_floor,
        "episode_latest": episode,
        "avg100_latest": avg100_latest,
        "status": status,
        "updated_at_unix": now,
    });
    std::fs::write(&path, serde_json::to_string_pretty(&root)?)?;
    Ok(())
}

/// Seed per-floor cumulative step counts from an existing ledger, if any.
fn load_floor_steps(dir: &Path) -> HashMap<u8, u64> {
    let mut out = HashMap::new();
    if let Some(v) = std::fs::read_to_string(dir.join("curriculum_log.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
    {
        if let Some(floors) = v["floors"].as_object() {
            for (k, entry) in floors {
                if let (Ok(floor), Some(steps)) = (
                    k.parse::<u8>(),
                    entry["steps_on_floor"].as_u64(),
                ) {
                    out.insert(floor, steps);
                }
            }
        }
    }
    out
}

fn load_meta(path: &Path) -> Option<(u64, f64, u64)> {
    let data = std::fs::read_to_string(path).ok()?;
    let v: serde_json::Value = serde_json::from_str(&data).ok()?;
    Some((
        v.get("total_steps")?.as_u64()?,
        // -inf (no episode finished yet) serializes as JSON null.
        v.get("best_ep_return")
            .and_then(|x| x.as_f64())
            .unwrap_or(f64::NEG_INFINITY),
        v.get("episode")?.as_u64().unwrap_or(0),
    ))
}

pub fn train_ppo(args: &PpoArgs) -> Result<()> {
    eprintln!("═══════════════════════════════════════════════════════════");
    eprintln!("  PPO TRAINING (default) — Kung Fu Master PPO Agent");
    eprintln!("═══════════════════════════════════════════════════════════");

    let device = select_device(args.cpu);
    eprintln!("Device: {:?}", device);
    let num_envs = args.num_envs.max(1);
    eprintln!("Vector envs: {num_envs} (parallel worker threads)");
    if args.start_floor > 0 {
        eprintln!("Start floor: game floor {} (every episode begins there)", args.start_floor);
    }

    let config = PpoConfig {
        total_timesteps: args.timesteps,
        lr: args.lr,
        ..Default::default()
    };
    let mut agent = PpoAgent::new(&device, config.clone())?;

    std::fs::create_dir_all(&args.checkpoint_dir)?;
    let mut total_steps: u64 = 0;
    let mut best_ep_return = f64::NEG_INFINITY;
    let mut episode: u64 = 0;
    if let Some(resume) = &args.resume {
        agent.load(resume)?;
        // Resume step count from the meta sidecar next to the checkpoint (or
        // in --checkpoint-dir) so training continues toward --timesteps.
        // Note: Adam moments are not saved; the optimizer restarts fresh.
        let meta_path = resume
            .parent()
            .map(|p| p.join("ppo_meta.json"))
            .filter(|p| p.exists())
            .unwrap_or_else(|| args.checkpoint_dir.join("ppo_meta.json"));
        if let Some((ts, best, ep)) = load_meta(&meta_path) {
            total_steps = ts;
            best_ep_return = best;
            episode = ep;
            eprintln!(
                "[resume] restored {} steps (episode {}, best {:.1}) from {}",
                total_steps,
                episode,
                best_ep_return,
                meta_path.display()
            );
        } else {
            eprintln!("[resume] no ppo_meta.json found; step counter restarts at 0");
        }
    }

    // Curriculum state: current gated floor (0 = full game) and targets.
    let mut current_floor = args.start_floor;
    let mut effective_target = args.timesteps;
    let mut stage_target = if args.curriculum && current_floor >= 1 {
        total_steps + stage_initial_steps(current_floor)
    } else {
        effective_target
    };
    if args.curriculum {
        eprintln!(
            "Curriculum: gated floors from {} (clean >= {:.0}% of {} eval episodes, no step limit per floor)",
            current_floor,
            CLEAN_THRESHOLD * 100.0,
            EVAL_EPISODES
        );
    }

    // Spawn vector-env workers and reset them all.
    anyhow::ensure!(args.start_floor <= 5, "--start-floor must be 0..=5");
    anyhow::ensure!(
        (0.0..=1.0).contains(&args.rehearsal_per_floor_prob),
        "--rehearsal-per-floor-prob must be 0.0..=1.0"
    );
    let env_config = EnvConfig {
        frame_skip: args.frame_skip,
        start_floor: args.start_floor,
        ..Default::default()
    };
    let mut cmd_txs: Vec<mpsc::Sender<VecCmd>> = Vec::with_capacity(num_envs);
    let mut out_rxs: Vec<mpsc::Receiver<VecOut>> = Vec::with_capacity(num_envs);
    let mut handles = Vec::with_capacity(num_envs);
    for _ in 0..num_envs {
        let (cmd_tx, cmd_rx) = mpsc::channel::<VecCmd>();
        let (out_tx, out_rx) = mpsc::channel::<VecOut>();
        let rom = args.rom.clone();
        let cfg = EnvConfig {
            frame_skip: args.frame_skip,
            sticky_action_prob: env_config.sticky_action_prob,
            reset_state_machine_max_frames: env_config.reset_state_machine_max_frames,
            step_state_machine_max_frames: env_config.step_state_machine_max_frames,
            auto_walk_target_x: env_config.auto_walk_target_x,
            auto_walk_timeout_frames: env_config.auto_walk_timeout_frames,
            random_noop_range: env_config.random_noop_range.clone(),
            start_floor: env_config.start_floor,
        };
        let no_clock = args.no_clock;
        handles.push(std::thread::spawn(move || {
            vec_worker(cmd_rx, out_tx, rom, cfg, no_clock)
        }));
        cmd_txs.push(cmd_tx);
        out_rxs.push(out_rx);
    }
    // Rehearsal resets: each worker's current episode floor, and the
    // cumulative per-floor step counts for the ledger (seeded from disk).
    let mut reset_rng = SmallRng::from_os_rng();
    let mut floor_steps = load_floor_steps(&args.checkpoint_dir);
    floor_steps.entry(current_floor).or_insert(0);
    let mut worker_floor: Vec<u8> = (0..num_envs)
        .map(|_| pick_reset_floor(&mut reset_rng, current_floor, args.rehearsal_per_floor_prob))
        .collect();

    let mut states: Vec<Features> = Vec::with_capacity(num_envs);
    for i in 0..num_envs {
        cmd_txs[i].send(VecCmd::Reset(worker_floor[i]))?;
        match out_rxs[i].recv()? {
            VecOut::Reset(f) => states.push(f),
            VecOut::Step(_) => anyhow::bail!("vec-env {i} replied Step to Reset"),
        }
    }

    let mut ep_return = vec![0.0f64; num_envs];
    let mut ep_len = vec![0u64; num_envs];
    let mut recent: VecDeque<f64> = VecDeque::with_capacity(100);
    let mut last_save: u64 = total_steps;
    let t_start = Instant::now();

    // Apply the decayed LR for the resumed step count immediately, so the
    // first rollout already trains at this stage's effective rate (instead
    // of one rollout at the undecayed base rate).
    let progress0 = (total_steps as f64 / args.timesteps.max(1) as f64).min(1.0);
    agent.optimizer.set_learning_rate(config.lr * (1.0 - 0.9 * progress0));
    let mut last_avg100 = 0.0f64;
    log_curriculum_progress(
        &args.checkpoint_dir,
        current_floor,
        floor_steps[&current_floor],
        total_steps,
        episode,
        None,
        "training",
    )?;

    while total_steps < effective_target || (args.curriculum && (1..=5).contains(&current_floor)) {
        let remaining = effective_target.saturating_sub(total_steps) as usize;
        let rollout_target = if remaining == 0 {
            config.rollout_len * num_envs
        } else {
            (config.rollout_len * num_envs).min(remaining)
        };
        // Per-env buffers (GAE must never cross env boundaries).
        let mut buf_states: Vec<Vec<Features>> = vec![Vec::new(); num_envs];
        let mut buf_actions: Vec<Vec<i64>> = vec![Vec::new(); num_envs];
        let mut buf_log_probs: Vec<Vec<f32>> = vec![Vec::new(); num_envs];
        let mut buf_values: Vec<Vec<f32>> = vec![Vec::new(); num_envs];
        let mut buf_rewards: Vec<Vec<f32>> = vec![Vec::new(); num_envs];
        let mut buf_dones: Vec<Vec<bool>> = vec![Vec::new(); num_envs];
        let mut stored: usize = 0;

        while stored < rollout_target {
            let acts = agent.act_batch(&states, false)?;
            for i in 0..num_envs {
                cmd_txs[i].send(VecCmd::Step(Action::from_index(acts[i].0)))?;
            }
            for i in 0..num_envs {
                let result = match out_rxs[i].recv()? {
                    VecOut::Step(r) => r,
                    VecOut::Reset(_) => anyhow::bail!("vec-env {i} replied Reset to Step"),
                };
                let (_, log_prob, value) = acts[i];
                buf_states[i].push(states[i]);
                buf_actions[i].push(acts[i].0 as i64);
                buf_log_probs[i].push(log_prob);
                buf_values[i].push(value);
                buf_rewards[i].push(result.reward);
                ep_return[i] += result.reward as f64;
                ep_len[i] += 1;
                total_steps += 1;
                stored += 1;

                let done = result.done || ep_len[i] >= 10_000;
                buf_dones[i].push(done);
                if done {
                    episode += 1;
                    recent.push_back(ep_return[i]);
                    if recent.len() > 100 {
                        recent.pop_front();
                    }
                    if ep_return[i] > best_ep_return {
                        best_ep_return = ep_return[i];
                        agent.save(&args.checkpoint_dir.join("ppo_best.safetensors"))?;
                    }
                    *floor_steps.entry(worker_floor[i]).or_insert(0) += ep_len[i];
                    ep_return[i] = 0.0;
                    ep_len[i] = 0;
                    worker_floor[i] =
                        pick_reset_floor(&mut reset_rng, current_floor, args.rehearsal_per_floor_prob);
                    cmd_txs[i].send(VecCmd::Reset(worker_floor[i]))?;
                    match out_rxs[i].recv()? {
                        VecOut::Reset(f) => states[i] = f,
                        VecOut::Step(_) => anyhow::bail!("vec-env {i} replied Step to Reset"),
                    }
                } else {
                    states[i] = result.state;
                }
            }
        }

        // Per-env GAE, then concatenate env-major for the update.
        let mut all_states: Vec<Features> = Vec::with_capacity(stored);
        let mut all_actions: Vec<i64> = Vec::with_capacity(stored);
        let mut all_log_probs: Vec<f32> = Vec::with_capacity(stored);
        let mut all_advantages: Vec<f32> = Vec::with_capacity(stored);
        let mut all_returns: Vec<f32> = Vec::with_capacity(stored);
        for i in 0..num_envs {
            if buf_rewards[i].is_empty() {
                continue;
            }
            let last_value = if *buf_dones[i].last().unwrap_or(&false) {
                0.0
            } else {
                agent.value(&states[i])?
            };
            let (adv, ret) = compute_gae(
                &buf_rewards[i],
                &buf_values[i],
                &buf_dones[i],
                last_value,
                config.gamma,
                config.gae_lambda,
            );
            all_states.extend(buf_states[i].iter().copied());
            all_actions.extend(buf_actions[i].iter().copied());
            all_log_probs.extend(buf_log_probs[i].iter().copied());
            all_advantages.extend(adv);
            all_returns.extend(ret);
        }

        let n = all_states.len();
        let mut states_flat = Vec::with_capacity(n * STATE_DIM);
        for s in &all_states {
            states_flat.extend_from_slice(s);
        }
        let states_t = Tensor::from_vec(states_flat, (n, STATE_DIM), &device)?;
        let actions_t = Tensor::from_vec(all_actions, (n,), &device)?;
        let old_lp_t = Tensor::from_vec(all_log_probs, (n,), &device)?;
        let adv_t = Tensor::from_vec(all_advantages, (n,), &device)?;
        let ret_t = Tensor::from_vec(all_returns, (n,), &device)?;

        let stats = agent.update(&states_t, &actions_t, &old_lp_t, &adv_t, &ret_t)?;

        // Linear LR decay to 10% of the initial rate.
        let progress = (total_steps as f64 / args.timesteps.max(1) as f64).min(1.0);
        agent
            .optimizer
            .set_learning_rate(config.lr * (1.0 - 0.9 * progress));

        // Curriculum gate: at the stage target, evaluate the current
        // floor. Advance only when clean; otherwise extend by 1M steps
        // and repeat — no step limit per floor.
        if args.curriculum && (1..=5).contains(&current_floor) && total_steps >= stage_target {
            let rate = eval_clean_rate(
                &mut agent,
                &args.rom,
                current_floor,
                EVAL_EPISODES,
                args.frame_skip,
            )?;
            eprintln!(
                "GATE floor {} clean_rate={:.2} (need >= {:.2})",
                current_floor, rate, CLEAN_THRESHOLD
            );
            if is_clean(rate) {
                log_curriculum_progress(
                    &args.checkpoint_dir,
                    current_floor,
                    floor_steps[&current_floor],
                    total_steps,
                    episode,
                    None,
                    "complete",
                )?;
                if current_floor == 5 {
                    current_floor = 0;
                    floor_steps.entry(0).or_insert(0);
                    effective_target = total_steps + stage_initial_steps(0);
                    eprintln!("floor 5 CLEAN — advancing to full game (target {effective_target})");
                } else {
                    let done_floor = current_floor;
                    current_floor += 1;
                    floor_steps.entry(current_floor).or_insert(0);
                    stage_target = total_steps + stage_initial_steps(current_floor);
                    eprintln!(
                        "floor {} CLEAN — advancing to floor {} (stage target {stage_target})",
                        done_floor, current_floor
                    );
                }
            } else {
                stage_target += STAGE_RETRY_STEPS;
                eprintln!(
                    "floor {} not clean — stage extended to {stage_target} (no step limit)",
                    current_floor
                );
            }
        }

        let avg_ret = if recent.is_empty() {
            0.0
        } else {
            recent.iter().sum::<f64>() / recent.len() as f64
        };
        last_avg100 = avg_ret;

        if total_steps.saturating_sub(last_save) >= 100_000 {
            agent.save(
                &args
                    .checkpoint_dir
                    .join(format!("ppo_step_{total_steps}.safetensors")),
            )?;
            save_meta(&args.checkpoint_dir, total_steps, best_ep_return, episode)?;
            for (f, steps) in &floor_steps {
                log_curriculum_progress(
                    &args.checkpoint_dir,
                    *f,
                    *steps,
                    total_steps,
                    episode,
                    (*f == current_floor).then_some(avg_ret),
                    "training",
                )?;
            }
            last_save = total_steps;
        }
        let fps = total_steps as f64 / t_start.elapsed().as_secs_f64();
        eprintln!(
            "Steps {total_steps:>8} | Ep {episode} | Avg100 {avg_ret:>8.1} | BestEp {best_ep_return:>8.1} | \
             PgLoss {:.4} | VLoss {:.4} | Ent {:.3} | KL {:.4} | FPS {:.0}",
            stats.policy_loss, stats.value_loss, stats.entropy, stats.approx_kl, fps
        );
    }

    agent.save(&args.checkpoint_dir.join("ppo_final.safetensors"))?;
    save_meta(&args.checkpoint_dir, total_steps, best_ep_return, episode)?;
    for (f, steps) in &floor_steps {
        log_curriculum_progress(
            &args.checkpoint_dir,
            *f,
            *steps,
            total_steps,
            episode,
            (*f == current_floor).then_some(last_avg100),
            if *f == current_floor { "complete" } else { "training" },
        )?;
    }
    eprintln!(
        "\n✅ PPO training complete. {total_steps} steps in {:.1}s",
        t_start.elapsed().as_secs_f64()
    );

    // Dropping the senders ends the worker loops.
    drop(cmd_txs);
    drop(out_rxs);
    for h in handles {
        let _ = h.join();
    }
    Ok(())
}

pub fn play_ppo(args: &PlayPpoArgs) -> Result<()> {
    eprintln!("═══════════════════════════════════════════════════════════");
    eprintln!("  PLAYING (PPO) — Kung Fu Master PPO Agent");
    eprintln!("═══════════════════════════════════════════════════════════");

    let device = select_device(args.cpu);
    let mut agent = PpoAgent::new(&device, PpoConfig::default())?;
    agent.load(&args.model)?;

    anyhow::ensure!(args.start_floor <= 5, "--start-floor must be 0..=5");
    let env_config = EnvConfig {
        frame_skip: args.frame_skip,
        sticky_action_prob: 0.0,
        start_floor: args.start_floor,
        ..Default::default()
    };
    let mut env = NesEnv::new(args.rom.clone(), !args.ui, env_config, RewardConfig::default())?;
    if args.ui {
        env.set_real_time(true);
    }
    let mut window = if args.ui {
        let mut w = minifb::Window::new(
            "Kung Fu — PPO agent playing",
            256,
            240,
            minifb::WindowOptions {
                resize: true,
                scale: minifb::Scale::X2,
                ..Default::default()
            },
        )?;
        w.set_target_fps(60);
        Some(w)
    } else {
        None
    };
    let mut buf = vec![0u32; 256 * 240];
    let mut closed = false;

    for ep in 0..args.episodes.max(1) {
        let mut state = env.reset()?;
        let mut total_reward = 0.0f64;
        let mut steps = 0u64;
        let mut ep_score = 0u32;
        let mut prev_score = env.prev_state.score;
        let mut ep_kills = 0u32;
        let mut prev_kills = env.prev_state.kill_count;

        loop {
            // UI/stochastic mode samples from the policy (greedy argmax
            // collapses on this agent); plain headless eval keeps greedy.
            let (action, _, _) = agent.act(&state, !(args.ui || args.stochastic))?;
            let result = env.step(Action::from_index(action))?;
            if result.playing {
                total_reward += result.reward as f64;
                steps += 1;
                let kill_delta = result.kills.wrapping_sub(prev_kills);
                if (1..10).contains(&kill_delta) {
                    ep_kills += kill_delta as u32;
                }
                prev_kills = result.kills;
                ep_score += result.score.saturating_sub(prev_score);
                prev_score = result.score;
            }
            state = result.state;
            if let Some(w) = window.as_mut() {
                if !w.is_open() {
                    closed = true;
                    break;
                }
                let fb = env.frame_buffer().to_vec();
                for (dst, src) in buf.iter_mut().zip(fb.chunks_exact(4)) {
                    *dst = ((src[0] as u32) << 16) | ((src[1] as u32) << 8) | (src[2] as u32);
                }
                if w.update_with_buffer(&buf, 256, 240).is_err() {
                    closed = true;
                    break;
                }
            }
            if result.done || steps > 10_000 {
                break;
            }
        }
        eprintln!(
            "Episode {}: reward={total_reward:.1}, steps={steps}, score={ep_score}, kills={ep_kills}",
            ep + 1
        );
        if closed {
            break;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gae_terminal_episode() {
        // gamma=lambda=1, zero values: advantages count remaining rewards.
        let (adv, ret) = compute_gae(
            &[1.0, 1.0, 1.0],
            &[0.0, 0.0, 0.0],
            &[false, false, true],
            99.0, // ignored: last step is terminal
            1.0,
            1.0,
        );
        assert_eq!(adv, vec![3.0, 2.0, 1.0]);
        assert_eq!(ret, adv);
    }

    #[test]
    fn gae_terminal_ignores_bootstrap() {
        let (adv, _) = compute_gae(&[1.0], &[5.0], &[true], 99.0, 0.99, 0.95);
        assert!((adv[0] + 4.0).abs() < 1e-6, "adv={}", adv[0]);
    }

    #[test]
    fn gae_returns_are_advantages_plus_values() {
        let rewards = [0.5, -1.0, 2.0, 0.0];
        let values = [1.0, 2.0, 3.0, 4.0];
        let dones = [false, false, false, false];
        let (adv, ret) = compute_gae(&rewards, &values, &dones, 4.0, 0.99, 0.95);
        for i in 0..4 {
            assert!((ret[i] - values[i] - adv[i]).abs() < 1e-6);
            assert!(adv[i].is_finite());
        }
    }

    #[test]
    fn agent_act_returns_valid_action() {
        let device = Device::Cpu;
        let mut agent = PpoAgent::new(&device, PpoConfig::default()).unwrap();
        let state: Features = [0.0; STATE_DIM];
        let (action, log_prob, value) = agent.act(&state, false).unwrap();
        assert!(action < Action::COUNT);
        assert!(log_prob <= 0.0 && log_prob.is_finite());
        assert!(value.is_finite());
        let (greedy, _, _) = agent.act(&state, true).unwrap();
        assert!(greedy < Action::COUNT);
    }

    #[test]
    fn attention_two_heads_preserves_shape_and_is_finite() {
        assert_eq!(NUM_ATTENTION_HEADS, 2);
        let device = Device::Cpu;
        let varmap = VarMap::new();
        let vs = VarBuilder::from_varmap(&varmap, DType::F32, &device);
        let attn = AttentionLayer::new(vs, 256, NUM_ATTENTION_HEADS).unwrap();
        let x = Tensor::randn(0f32, 1f32, (4, 256), &device).unwrap();
        let out = attn.forward(&x).unwrap();
        assert_eq!(out.dims(), &[4, 256]);
        // Zero-init output projection => identity at initialization.
        let diff = (out.clone() - &x).unwrap().sqr().unwrap().sum_all().unwrap().to_scalar::<f32>().unwrap();
        assert!(diff < 1e-10, "fresh attention layer should be identity, diff={diff}");
        assert!(out.flatten_all().unwrap().to_vec1::<f32>().unwrap().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn attention_rejects_hidden_not_divisible_by_heads() {
        let device = Device::Cpu;
        let varmap = VarMap::new();
        let vs = VarBuilder::from_varmap(&varmap, DType::F32, &device);
        assert!(AttentionLayer::new(vs, 255, NUM_ATTENTION_HEADS).is_err());
    }

    #[test]
    fn load_tolerates_checkpoint_without_attention_weights() {
        // Simulate a pre-attention checkpoint: save a fresh agent, strip every
        // attention tensor, and check the partial file still loads and acts.
        let device = Device::Cpu;
        let agent = PpoAgent::new(&device, PpoConfig::default()).unwrap();
        let dir = std::env::temp_dir();
        let full = dir.join(format!("ppo_test_full_{}.safetensors", std::process::id()));
        let partial = dir.join(format!("ppo_test_partial_{}.safetensors", std::process::id()));
        agent.save(&full).unwrap();

        let tensors = candle_core::safetensors::load(&full, &device).unwrap();
        assert!(tensors.keys().any(|k| k.contains("attention")));
        let stripped: std::collections::HashMap<String, Tensor> = tensors
            .into_iter()
            .filter(|(k, _)| !k.contains("attention"))
            .collect();
        candle_core::safetensors::save(&stripped, &partial).unwrap();

        let mut fresh = PpoAgent::new(&device, PpoConfig::default()).unwrap();
        fresh.load(&partial).unwrap();
        let state: Features = [0.0; STATE_DIM];
        let (action, _, value) = fresh.act(&state, true).unwrap();
        assert!(action < Action::COUNT);
        assert!(value.is_finite());

        let _ = std::fs::remove_file(&full);
        let _ = std::fs::remove_file(&partial);
    }

    #[test]
    fn start_floor_cli_parses_for_train_and_play() {
        let train = PpoArgs::try_parse_from(["kungfu-rl", "--start-floor", "4"]).unwrap();
        assert_eq!(train.start_floor, 4);
        let train = PpoArgs::try_parse_from(["kungfu-rl", "--lr", "0.0007"]).unwrap();
        assert_eq!(train.lr, 7e-4);
        let train = PpoArgs::try_parse_from(["kungfu-rl", "--curriculum"]).unwrap();
        assert!(train.curriculum);
        let play = PlayPpoArgs::try_parse_from([
            "kungfu-rl",
            "--model",
            "m.safetensors",
            "--start-floor",
            "2",
        ])
        .unwrap();
        assert_eq!(play.start_floor, 2);
        assert_eq!(PlayPpoArgs::try_parse_from(["kungfu-rl", "--model", "m.safetensors"]).unwrap().start_floor, 0);
    }

    #[test]
    fn curriculum_log_tracks_steps_per_floor() {
        let dir = std::env::temp_dir().join(format!("ppo_curriculum_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        // Floor 2: two updates within one stage.
        log_curriculum_progress(&dir, 2, 0, 1000, 10, Some(-20.0), "training").unwrap();
        log_curriculum_progress(&dir, 2, 750, 1750, 25, Some(-12.0), "training").unwrap();
        // Floor 3: a separate record starting at its own first step.
        log_curriculum_progress(&dir, 3, 0, 2000, 30, Some(5.0), "complete").unwrap();

        let text = std::fs::read_to_string(dir.join("curriculum_log.json")).unwrap();
        let v: serde_json::Value = serde_json::from_str(&text).unwrap();
        let f2 = &v["floors"]["2"];
        assert_eq!(f2["first_step"], 1000);
        assert_eq!(f2["last_step"], 1750);
        assert_eq!(f2["steps_on_floor"], 750);
        assert_eq!(f2["avg100_latest"], -12.0);
        assert_eq!(f2["status"], "training");
        let f3 = &v["floors"]["3"];
        assert_eq!(f3["first_step"], 2000);
        assert_eq!(f3["steps_on_floor"], 0);
        assert_eq!(f3["status"], "complete");

        // Seeding from disk returns the cumulative counts.
        let seeded = load_floor_steps(&dir);
        assert_eq!(seeded[&2], 750);
        assert_eq!(seeded[&3], 0);

        // A corrupt ledger is discarded and recreated, not fatal.
        std::fs::write(dir.join("curriculum_log.json"), "not json").unwrap();
        log_curriculum_progress(&dir, 2, 5, 3000, 40, None, "training").unwrap();
        let text = std::fs::read_to_string(dir.join("curriculum_log.json")).unwrap();
        let v: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(v["floors"]["2"]["steps_on_floor"], 5);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ppo_update_and_act_batch_on_synthetic_rollout() {
        let device = Device::Cpu;
        let mut agent = PpoAgent::new(&device, PpoConfig::default()).unwrap();

        let states: Vec<Features> = (0..16)
            .map(|i| {
                let mut s = [0.0f32; STATE_DIM];
                s[0] = i as f32 / 16.0;
                s
            })
            .collect();
        let batch = agent.act_batch(&states, false).unwrap();
        assert_eq!(batch.len(), 16);
        assert!(batch.iter().all(|(a, lp, v)| *a < Action::COUNT && *lp <= 0.0 && lp.is_finite() && v.is_finite()));
        let greedy = agent.act_batch(&states, true).unwrap();
        assert!(greedy.iter().all(|(a, _, _)| *a < Action::COUNT));
        assert!(agent.value(&states[0]).unwrap().is_finite());

        // One PPO update over the synthetic rollout exercises the full
        // loss/clip/optimizer path.
        let flat: Vec<f32> = states.iter().flat_map(|s| s.iter().copied()).collect();
        let states_t = Tensor::from_vec(flat, (16, STATE_DIM), &device).unwrap();
        let actions_t = Tensor::from_vec(batch.iter().map(|b| b.0 as i64).collect::<Vec<_>>(), (16,), &device).unwrap();
        let old_lp_t = Tensor::from_vec(batch.iter().map(|b| b.1).collect::<Vec<_>>(), (16,), &device).unwrap();
        let adv: Vec<f32> = (0..16).map(|i| if i % 2 == 0 { 0.1 } else { -0.1 }).collect();
        let adv_t = Tensor::from_vec(adv.clone(), (16,), &device).unwrap();
        let rets: Vec<f32> = batch.iter().zip(&adv).map(|(b, a)| b.2 + a).collect();
        let ret_t = Tensor::from_vec(rets, (16,), &device).unwrap();

        let stats = agent.update(&states_t, &actions_t, &old_lp_t, &adv_t, &ret_t).unwrap();
        assert!(stats.entropy > 0.0 && stats.entropy.is_finite());
        assert!(stats.policy_loss.is_finite() && stats.value_loss.is_finite() && stats.approx_kl.is_finite());
    }

    #[test]
    fn train_ppo_rejects_invalid_floor_and_rehearsal_per_floor_prob() {
        let dir = std::env::temp_dir().join(format!("ppo_invalid_test_{}", std::process::id()));
        let mut args = PpoArgs::default();
        args.cpu = true;
        args.checkpoint_dir = dir.clone();
        args.start_floor = 6;
        assert!(train_ppo(&args).is_err());

        let mut args = PpoArgs::default();
        args.cpu = true;
        args.checkpoint_dir = dir.clone();
        args.rehearsal_per_floor_prob = 1.5;
        assert!(train_ppo(&args).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn train_ppo_tiny_run_exercises_workers_rehearsal_and_ledger() {
        // End-to-end on the real ROM: 2 workers, floor-2 stage with 50%
        // rehearsal resets, tiny step budget. Exercises worker threads,
        // mixed-floor resets, act_batch, GAE, update, and ledger writes.
        let dir = std::env::temp_dir().join(format!("ppo_tiny_test_{}", std::process::id()));
        let args = PpoArgs {
            rom: PathBuf::from("kungfu.nes"),
            timesteps: 12_000,
            frame_skip: 2,
            num_envs: 2,
            checkpoint_dir: dir.clone(),
            resume: None,
            cpu: true,
            no_clock: false,
            real_time: false,
            start_floor: 2,
            lr: 3e-4,
            rehearsal_per_floor_prob: 0.5,
            curriculum: false,
        };
        train_ppo(&args).unwrap();

        assert!(dir.join("ppo_final.safetensors").exists());
        assert!(dir.join("ppo_meta.json").exists());
        let text = std::fs::read_to_string(dir.join("curriculum_log.json")).unwrap();
        let v: serde_json::Value = serde_json::from_str(&text).unwrap();
        let total_on_floors: u64 = v["floors"]
            .as_object()
            .unwrap()
            .values()
            .filter_map(|e| e["steps_on_floor"].as_u64())
            .sum();
        assert!(total_on_floors > 0, "ledger must record mixed-floor steps: {text}");
        assert_eq!(v["floors"]["2"]["status"], "complete");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rehearsal_pick_stays_on_primary_or_earlier_floors() {
        let mut rng = SmallRng::from_seed([7; 32]);
        // Off: always the primary floor.
        for _ in 0..200 {
            assert_eq!(pick_reset_floor(&mut rng, 2, 0.0), 2);
        }
        // Per-floor rate 1.0 on floor 5: total rehearsal caps at 50%, so
        // roughly half the picks are the primary floor, half earlier floors.
        let mut primary = 0;
        for _ in 0..1000 {
            let f = pick_reset_floor(&mut rng, 5, 1.0);
            assert!((1..=5).contains(&f), "picked {f}");
            if f == 5 {
                primary += 1;
            }
        }
        assert!((400..600).contains(&primary), "primary count {primary}");
        // Floor 1 / full-game stages have nothing earlier to rehearse.
        for _ in 0..50 {
            assert_eq!(pick_reset_floor(&mut rng, 1, 1.0), 1);
            assert_eq!(pick_reset_floor(&mut rng, 0, 1.0), 0);
        }
        // Dynamic growth at per-floor 0.2: floor 2 (one earlier floor)
        // rehearses 20% → ~80% primary; floor 5 caps total rehearsal at
        // 50% → ~50% primary.
        let mut p2 = 0;
        for _ in 0..1000 {
            if pick_reset_floor(&mut rng, 2, 0.2) == 2 {
                p2 += 1;
            }
        }
        assert!((700..900).contains(&p2), "floor2 primary count {p2}");
        let mut p5 = 0;
        for _ in 0..1000 {
            if pick_reset_floor(&mut rng, 5, 0.2) == 5 {
                p5 += 1;
            }
        }
        assert!((400..600).contains(&p5), "floor5 primary count {p5}");
    }

    /// Every stage's episode split at the curriculum's per-floor rate 0.2:
    /// rehearsal total grows 20% → 40% → 50% (cap) as earlier floors
    /// accumulate, split evenly among them; the new floor keeps ≥50%.
    #[test]
    fn rehearsal_portions_by_stage() {
        // (primary, expected % per floor 1..=primary): rehearsal floors
        // first (uniform), primary last.
        let cases: &[(u8, &[f64])] = &[
            (2, &[20.0, 80.0]),
            (3, &[20.0, 20.0, 60.0]),
            (4, &[16.7, 16.7, 16.7, 50.0]),
            (5, &[12.5, 12.5, 12.5, 12.5, 50.0]),
        ];
        for &(primary, expected) in cases {
            let mut rng = SmallRng::from_seed([11; 32]);
            let draws = 20_000;
            let mut counts = vec![0u64; primary as usize];
            for _ in 0..draws {
                counts[(pick_reset_floor(&mut rng, primary, 0.2) - 1) as usize] += 1;
            }
            for (i, &want) in expected.iter().enumerate() {
                let got = counts[i] as f64 / draws as f64 * 100.0;
                assert!(
                    (got - want).abs() <= 2.0,
                    "stage floor {primary}: floor {} share {got:.1}% != expected {want}%",
                    i + 1
                );
            }
        }
    }

    #[test]
    fn curriculum_gate_threshold_and_stage_budgets() {
        assert!(is_clean(0.80));
        assert!(is_clean(1.0));
        assert!(!is_clean(0.799));
        assert!(!is_clean(0.0));
        assert_eq!(stage_initial_steps(2), 4_000_000);
        assert_eq!(stage_initial_steps(3), 2_000_000);
        assert_eq!(stage_initial_steps(5), 2_000_000);
        assert_eq!(stage_initial_steps(0), 3_000_000);
    }

    #[test]
    fn eval_clean_rate_returns_a_fraction() {
        // Real-ROM smoke test of the gate evaluator on EVERY gated floor:
        // episodes run, reset onto that floor, and the reached-next-floor
        // accounting produces a valid fraction (count/episodes). An
        // untrained agent is expected to be well below the 80% gate on
        // each floor — the gate must hold it there.
        let device = Device::Cpu;
        let mut agent = PpoAgent::new(&device, PpoConfig::default()).unwrap();
        for floor in 2..=5u8 {
            let episodes = 2;
            let rate = eval_clean_rate(
                &mut agent,
                &PathBuf::from("kungfu.nes"),
                floor,
                episodes,
                2,
            )
            .unwrap();
            assert!((0.0..=1.0).contains(&rate), "floor {floor} rate {rate}");
            assert!(
                ((rate * episodes as f64) - (rate * episodes as f64).round()).abs() < 1e-6,
                "floor {floor} rate {rate} is not a count/{episodes} fraction"
            );
            // Untrained: at most 1 of 2 episodes can clean a floor it has
            // never trained on, so the 80% gate must hold on every floor.
            assert!(rate <= 0.5, "floor {floor}: untrained rate {rate}");
        }
    }

    #[test]
    fn ppo_args_default_is_ppo_on_kungfu() {
        let args = PpoArgs::default();
        assert_eq!(args.rom, PathBuf::from("kungfu.nes"));
        assert_eq!(args.frame_skip, 2);
        assert_eq!(args.num_envs, 11);
        assert_eq!(args.timesteps, 60_000_000);
        assert_eq!(args.checkpoint_dir, PathBuf::from("checkpoints_ppo"));
        assert_eq!(args.start_floor, 0); // 0 = normal floor-1 start
        assert_eq!(args.lr, 3e-4);
        assert_eq!(args.rehearsal_per_floor_prob, 0.0);
        assert!(!args.curriculum);
    }
}
