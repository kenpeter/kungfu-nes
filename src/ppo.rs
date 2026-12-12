use anyhow::Result;
use candle_core::backprop::GradStore;
use candle_core::{D, Device, DType, Tensor, Var};
use candle_nn::ops::{log_softmax, softmax};
use candle_nn::{AdamW, Linear, Module, Optimizer, ParamsAdamW, VarBuilder, VarMap};
use clap::Parser;
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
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

/// Actor: state -> action logits.
pub struct Actor {
    fc1: Linear,
    fc2: Linear,
    fc3: Linear,
}

impl Actor {
    pub fn new(vs: VarBuilder, hidden: usize) -> Result<Self> {
        Ok(Self {
            fc1: candle_nn::linear(STATE_DIM, hidden, vs.pp("actor_fc1"))?,
            fc2: candle_nn::linear(hidden, hidden, vs.pp("actor_fc2"))?,
            fc3: candle_nn::linear(hidden, Action::COUNT, vs.pp("actor_fc3"))?,
        })
    }

    pub fn logits(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let h = self.fc1.forward(x)?.relu()?;
        let h = self.fc2.forward(&h)?.relu()?;
        self.fc3.forward(&h)
    }
}

/// Critic: state -> state value, shape (batch,).
pub struct Critic {
    fc1: Linear,
    fc2: Linear,
    fc3: Linear,
}

impl Critic {
    pub fn new(vs: VarBuilder, hidden: usize) -> Result<Self> {
        Ok(Self {
            fc1: candle_nn::linear(STATE_DIM, hidden, vs.pp("critic_fc1"))?,
            fc2: candle_nn::linear(hidden, hidden, vs.pp("critic_fc2"))?,
            fc3: candle_nn::linear(hidden, 1, vs.pp("critic_fc3"))?,
        })
    }

    pub fn value(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let h = self.fc1.forward(x)?.relu()?;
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
        let actor = Actor::new(actor_vb, config.hidden_size)?;
        let critic = Critic::new(critic_vb, config.hidden_size)?;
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

    pub fn load(&mut self, path: &Path) -> Result<()> {
        self.varmap.load(path)?;
        eprintln!("📂 PPO model loaded from {}", path.display());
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
    #[arg(long, default_value = "2000000")]
    pub timesteps: u64,
    #[arg(long, default_value = "2")]
    pub frame_skip: u32,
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
}

impl Default for PpoArgs {
    fn default() -> Self {
        Self {
            rom: PathBuf::from("kungfu.nes"),
            timesteps: 2_000_000,
            frame_skip: 2,
            checkpoint_dir: PathBuf::from("checkpoints_ppo"),
            resume: None,
            cpu: false,
            no_clock: false,
            real_time: false,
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
}

// =============================================================================
// Training / playing
// =============================================================================

pub fn train_ppo(args: &PpoArgs) -> Result<()> {
    eprintln!("═══════════════════════════════════════════════════════════");
    eprintln!("  PPO TRAINING (default) — Kung Fu Master PPO Agent");
    eprintln!("═══════════════════════════════════════════════════════════");

    let device = select_device(args.cpu);
    eprintln!("Device: {:?}", device);

    let config = PpoConfig {
        total_timesteps: args.timesteps,
        ..Default::default()
    };
    let mut agent = PpoAgent::new(&device, config.clone())?;
    if let Some(resume) = &args.resume {
        agent.load(resume)?;
    }

    let env_config = EnvConfig {
        frame_skip: args.frame_skip,
        ..Default::default()
    };
    let mut env = NesEnv::new(args.rom.clone(), true, env_config, RewardConfig::default())?;
    env.set_clock_enabled(!args.no_clock);
    env.set_real_time(args.real_time);

    std::fs::create_dir_all(&args.checkpoint_dir)?;

    let mut state = env.reset()?;
    let mut total_steps: u64 = 0;
    let mut episode: u64 = 0;
    let mut ep_return = 0.0f64;
    let mut ep_len: u64 = 0;
    let mut best_ep_return = f64::NEG_INFINITY;
    let mut recent: VecDeque<f64> = VecDeque::with_capacity(100);
    let mut last_save: u64 = 0;
    let t_start = Instant::now();

    while total_steps < args.timesteps {
        let target = config
            .rollout_len
            .min((args.timesteps - total_steps) as usize);
        let mut states: Vec<Features> = Vec::with_capacity(target);
        let mut actions: Vec<i64> = Vec::with_capacity(target);
        let mut log_probs: Vec<f32> = Vec::with_capacity(target);
        let mut values: Vec<f32> = Vec::with_capacity(target);
        let mut rewards: Vec<f32> = Vec::with_capacity(target);
        let mut dones: Vec<bool> = Vec::with_capacity(target);

        while states.len() < target {
            let (action, log_prob, value) = agent.act(&state, false)?;
            let result = env.step(Action::from_index(action))?;
            if !result.playing {
                // State-machine transition step (e.g. after game over): not
                // stored, matching the DQN loop's `if result.playing` guard.
                state = if result.game_over {
                    env.reset()?
                } else {
                    result.state
                };
                continue;
            }

            states.push(state);
            actions.push(action as i64);
            log_probs.push(log_prob);
            values.push(value);
            rewards.push(result.reward);
            ep_return += result.reward as f64;
            ep_len += 1;
            total_steps += 1;
            state = result.state;

            let done = result.done || ep_len >= 10_000;
            dones.push(done);
            if done {
                episode += 1;
                recent.push_back(ep_return);
                if recent.len() > 100 {
                    recent.pop_front();
                }
                if ep_return > best_ep_return {
                    best_ep_return = ep_return;
                    agent.save(&args.checkpoint_dir.join("ppo_best.safetensors"))?;
                }
                ep_return = 0.0;
                ep_len = 0;
                if result.game_over || result.done {
                    state = env.reset()?;
                }
            }
        }

        let last_value = if *dones.last().unwrap_or(&false) {
            0.0
        } else {
            agent.value(&state)?
        };
        let (advantages, returns) = compute_gae(
            &rewards,
            &values,
            &dones,
            last_value,
            config.gamma,
            config.gae_lambda,
        );

        let n = states.len();
        let mut states_flat = Vec::with_capacity(n * STATE_DIM);
        for s in &states {
            states_flat.extend_from_slice(s);
        }
        let states_t = Tensor::from_vec(states_flat, (n, STATE_DIM), &device)?;
        let actions_t = Tensor::from_vec(actions, (n,), &device)?;
        let old_lp_t = Tensor::from_vec(log_probs, (n,), &device)?;
        let adv_t = Tensor::from_vec(advantages, (n,), &device)?;
        let ret_t = Tensor::from_vec(returns, (n,), &device)?;

        let stats = agent.update(&states_t, &actions_t, &old_lp_t, &adv_t, &ret_t)?;

        // Linear LR decay to 10% of the initial rate.
        let progress = total_steps as f64 / args.timesteps.max(1) as f64;
        agent
            .optimizer
            .set_learning_rate(config.lr * (1.0 - 0.9 * progress));

        if total_steps - last_save >= 100_000 {
            agent.save(
                &args
                    .checkpoint_dir
                    .join(format!("ppo_step_{total_steps}.safetensors")),
            )?;
            last_save = total_steps;
        }

        let avg_ret = if recent.is_empty() {
            0.0
        } else {
            recent.iter().sum::<f64>() / recent.len() as f64
        };
        let fps = total_steps as f64 / t_start.elapsed().as_secs_f64();
        eprintln!(
            "Steps {total_steps:>8} | Ep {episode} | Avg100 {avg_ret:>8.1} | BestEp {best_ep_return:>8.1} | \
             PgLoss {:.4} | VLoss {:.4} | Ent {:.3} | KL {:.4} | FPS {:.0}",
            stats.policy_loss, stats.value_loss, stats.entropy, stats.approx_kl, fps
        );
    }

    agent.save(&args.checkpoint_dir.join("ppo_final.safetensors"))?;
    eprintln!(
        "\n✅ PPO training complete. {total_steps} steps in {:.1}s",
        t_start.elapsed().as_secs_f64()
    );
    Ok(())
}

pub fn play_ppo(args: &PlayPpoArgs) -> Result<()> {
    eprintln!("═══════════════════════════════════════════════════════════");
    eprintln!("  PLAYING (PPO) — Kung Fu Master PPO Agent");
    eprintln!("═══════════════════════════════════════════════════════════");

    let device = select_device(args.cpu);
    let mut agent = PpoAgent::new(&device, PpoConfig::default())?;
    agent.load(&args.model)?;

    let env_config = EnvConfig {
        frame_skip: args.frame_skip,
        sticky_action_prob: 0.0,
        ..Default::default()
    };
    let mut env = NesEnv::new(args.rom.clone(), true, env_config, RewardConfig::default())?;

    for ep in 0..args.episodes.max(1) {
        let mut state = env.reset()?;
        let mut total_reward = 0.0f64;
        let mut steps = 0u64;
        let mut ep_score = 0u32;
        let mut prev_score = env.prev_state.score;
        let mut ep_kills = 0u32;
        let mut prev_kills = env.prev_state.kill_count;

        loop {
            let (action, _, _) = agent.act(&state, true)?;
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
            if result.done || steps > 10_000 {
                break;
            }
        }
        eprintln!(
            "Episode {}: reward={total_reward:.1}, steps={steps}, score={ep_score}, kills={ep_kills}",
            ep + 1
        );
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
    fn ppo_args_default_is_ppo_on_kungfu() {
        let args = PpoArgs::default();
        assert_eq!(args.rom, PathBuf::from("kungfu.nes"));
        assert_eq!(args.frame_skip, 2);
        assert_eq!(args.checkpoint_dir, PathBuf::from("checkpoints_ppo"));
    }
}
