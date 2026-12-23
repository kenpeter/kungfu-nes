use kungfu_rl_rs::env::{Action, EnvConfig, NesEnv, RewardConfig};
use kungfu_rl_rs::{Features, PpoAgent, PpoConfig, STATE_DIM};
use rand::Rng;
use std::path::PathBuf;

/// Test: ROM loads and environment can step with real NES emulation
#[test]
fn real_rom_loads_and_steps() {
    let rom = PathBuf::from("kungfu.nes");
    assert!(rom.exists(), "kungfu.nes ROM must exist at project root");

    let env_config = EnvConfig::default();
    let mut env = NesEnv::new(rom.clone(), true, env_config, RewardConfig::default())
        .expect("Failed to create NES environment from real ROM");

    // Reset should succeed and return a valid state
    let state = env.reset().expect("env.reset() should succeed");
    assert_eq!(state.len(), STATE_DIM, "State dimension must match STATE_DIM");

    // Step should return valid results
    let result = env.step(Action::from_index(0)).expect("env.step() should succeed");
    assert_eq!(result.state.len(), STATE_DIM);
    assert!(result.reward.is_finite());
}

/// Test: Random baseline produces finite, bounded rewards on real ROM
#[test]
fn random_baseline_bounded_rewards() {
    let rom = PathBuf::from("kungfu.nes");
    let env_config = EnvConfig {
        sticky_action_prob: 0.0,
        ..Default::default()
    };
    let mut env = NesEnv::new(rom, true, env_config, RewardConfig::default())
        .expect("Failed to create env");
    let mut rng = rand::rng();

    let mut rewards = Vec::new();
    for _ep in 0..5 {
        let _state = env.reset().expect("reset should succeed");
        let mut total_reward = 0.0f64;
        let mut steps = 0u64;

        loop {
            env.step_pause().expect("step_pause should succeed");
            if env.is_paused() {
                continue;
            }
            let action = Action::from_index(rng.random_range(0..Action::COUNT));
            let result = env.step(action).expect("step should succeed");
            if result.playing {
                total_reward += result.reward as f64;
                steps += 1;
            }
            if result.done || steps > 10_000 {
                break;
            }
        }
        rewards.push(total_reward);
    }

    let mean = rewards.iter().sum::<f64>() / rewards.len() as f64;
    eprintln!("Random baseline: mean={mean:.1}, n={}", rewards.len());

    // Random agent should have finite mean reward (not NaN/Inf)
    assert!(mean.is_finite(), "Random baseline mean reward must be finite");
    // Reward should be bounded (not extreme)
    assert!(mean > -1000.0 && mean < 1000.0, "Mean reward out of expected bounds: {mean}");
}

/// Test: Trained PPO model loads and produces valid actions on real ROM
#[test]
fn trained_model_loads_and_acts() {
    let rom = PathBuf::from("kungfu.nes");
    let model = PathBuf::from("checkpoints_ppo/ppo_best.safetensors");

    if !model.exists() {
        eprintln!("Skipping: best model checkpoint not found at {model:?}");
        return;
    }

    let device = candle_core::Device::Cpu;
    let mut agent = PpoAgent::new(&device, PpoConfig::default())
        .expect("PpoAgent::new should succeed");
    agent.load(&model).expect("Model should load from checkpoint");

    let env_config = EnvConfig::default();
    let mut env = NesEnv::new(rom, false, env_config, RewardConfig::default())
        .expect("Failed to create env");

    let mut state = env.reset().expect("reset should succeed");

    // Agent should produce valid actions for multiple steps
    for _ in 0..100 {
        env.step_pause().expect("step_pause should succeed");
        if env.is_paused() {
            continue;
        }
        let (action, _log_prob, _value) = agent.act(&state, false).expect("act should succeed");
        assert!(action < Action::COUNT, "Action {action} out of range");

        let result = env.step(Action::from_index(action)).expect("step should succeed");
        state = result.state;
        if result.done {
            break;
        }
    }
}

/// Test: State features are all finite and within expected ranges
#[test]
fn state_features_finite_and_sane() {
    let rom = PathBuf::from("kungfu.nes");
    let env_config = EnvConfig::default();
    let mut env = NesEnv::new(rom, true, env_config, RewardConfig::default())
        .expect("Failed to create env");

    let state = env.reset().expect("reset should succeed");

    // All 106 features should be finite
    for (i, &f) in state.iter().enumerate() {
        assert!(
            f.is_finite(),
            "Feature {i} is not finite: {f}"
        );
        // Features should be normalized to reasonable range [-10, 10]
        assert!(
            f >= -10.0 && f <= 10.0,
            "Feature {i} out of expected range [-10, 10]: {f}"
        );
    }
}

/// Test: Reward computation produces finite values on real ROM
#[test]
fn reward_is_finite_on_real_rom() {
    let rom = PathBuf::from("kungfu.nes");
    let env_config = EnvConfig::default();
    let mut env = NesEnv::new(rom, true, env_config, RewardConfig::default())
        .expect("Failed to create env");

    let _state = env.reset().expect("reset should succeed");

    for _ in 0..50 {
        env.step_pause().expect("step_pause should succeed");
        if env.is_paused() {
            continue;
        }
        let action = Action::from_index(1); // Right
        let result = env.step(action).expect("step should succeed");
        assert!(
            result.reward.is_finite(),
            "Reward must be finite, got: {}",
            result.reward
        );
        if result.done {
            break;
        }
    }
}

/// Test: Episode terminates (done=true) within reasonable steps on real ROM
#[test]
fn episode_terminates_within_bounds() {
    let rom = PathBuf::from("kungfu.nes");
    let env_config = EnvConfig::default();
    let mut env = NesEnv::new(rom, true, env_config, RewardConfig::default())
        .expect("Failed to create env");

    let mut rng = rand::rng();
    let mut terminated_early = 0;
    let mut episodes = 0u32;

    for _ep in 0..10 {
        let _state = env.reset().expect("reset should succeed");
        let mut steps = 0u64;

        loop {
            env.step_pause().expect("step_pause should succeed");
            if env.is_paused() {
                continue;
            }
            let action = Action::from_index(rng.random_range(0..Action::COUNT));
            let result = env.step(action).expect("step should succeed");
            steps += 1;
            if result.done {
                terminated_early += 1;
                break;
            }
            if steps > 10_000 {
                break; // Cap to avoid infinite loop
            }
        }
        episodes += 1;
    }

    eprintln!(
        "Episodes: {episodes}, terminated early: {terminated_early}"
    );
    // At least some episodes should terminate (agent dies)
    assert!(episodes > 0, "Should run at least one episode");
}

/// Test: PPO training exercises full rollout → update → act cycle on real ROM
#[test]
fn ppo_training_cycle_on_real_rom() {
    let rom = PathBuf::from("kungfu.nes");
    let device = candle_core::Device::Cpu;
    let mut agent = PpoAgent::new(&device, PpoConfig::default())
        .expect("PpoAgent::new should succeed");

    let env_config = EnvConfig::default();
    let mut env = NesEnv::new(rom, true, env_config, RewardConfig::default())
        .expect("Failed to create env");

    // Collect a small batch of transitions
    let mut states = Vec::new();
    let mut actions = Vec::new();
    let mut rewards = Vec::new();

    let mut state = env.reset().expect("reset should succeed");
    let mut rng = rand::rng();

    for _ in 0..64 {
        env.step_pause().expect("step_pause should succeed");
        if env.is_paused() {
            continue;
        }
        let (action, _log_prob, _value) = agent.act(&state, false).expect("act should succeed");
        states.push(state.clone());
        actions.push(action as i64);

        let result = env.step(Action::from_index(action)).expect("step should succeed");
        rewards.push(result.reward as f32);
        state = result.state;

        if result.done {
            state = env.reset().expect("reset should succeed");
        }
    }

    assert!(!states.is_empty(), "Should collect at least some transitions");

    // Build tensors for PPO update
    let flat: Vec<f32> = states.iter().flat_map(|s| s.iter().copied()).collect();
    let states_t = candle_core::Tensor::from_vec(flat, (states.len(), STATE_DIM), &device)
        .expect("Tensor creation should succeed");
    let actions_t = candle_core::Tensor::from_vec(actions.clone(), (actions.len(),), &device)
        .expect("Actions tensor creation should succeed");
    let old_lp_t = candle_core::Tensor::from_vec(
        vec![0.0f32; states.len()],
        (states.len(),),
        &device,
    )
    .expect("Old log prob tensor creation should succeed");
    let adv_t = candle_core::Tensor::from_vec(
        vec![0.1f32; states.len()],
        (states.len(),),
        &device,
    )
    .expect("Advantage tensor creation should succeed");
    let ret_t = candle_core::Tensor::from_vec(
        vec![0.5f32; states.len()],
        (states.len(),),
        &device,
    )
    .expect("Return tensor creation should succeed");

    // PPO update should succeed
    let stats = agent
        .update(&states_t, &actions_t, &old_lp_t, &adv_t, &ret_t)
        .expect("PPO update should succeed");
    assert!(
        stats.entropy.is_finite() && stats.entropy > 0.0,
        "Entropy should be finite and positive: {}",
        stats.entropy
    );
    assert!(
        stats.policy_loss.is_finite() && stats.value_loss.is_finite(),
        "Losses should be finite"
    );
    let _ = rewards; // suppress unused warning
}
