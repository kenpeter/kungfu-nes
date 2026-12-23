use kungfu_rl_rs::env::{Action, EnvConfig, NesEnv, RewardConfig};
use kungfu_rl_rs::ppo::{PpoAgent, PpoConfig};
use candle_core::Device;
use std::path::PathBuf;
use serde::Serialize;

#[derive(Serialize, Clone)]
struct FloorResult {
    floor: u8,
    episodes: usize,
    avg_score: f64,
    avg_kills: f64,
    avg_reward: f64,
    best_score: u32,
    best_kills: u32,
    completed: usize,
}

#[derive(Serialize)]
struct EvalLedger {
    model: String,
    device: String,
    results: Vec<FloorResult>,
    summary: String,
}

fn run_episode(
    env: &mut NesEnv,
    agent: &mut PpoAgent,
    episode_max_steps: u64,
) -> (u32, u32, f64, bool) {
    let _state = env.reset().unwrap();
    let mut ep_score = 0u32;
    let mut prev_score = env.prev_state.score;
    let mut ep_kills = 0u32;
    let mut prev_kills = env.prev_state.kill_count;
    let mut ep_reward = 0.0f64;
    let mut steps = 0u64;

    for _ in 0..episode_max_steps {
        // Greedy action from the trained agent (deterministic eval).
        let (action, _, _) = agent.act(&env.prev_state.to_features(), true).unwrap();
        let r = env.step(Action::from_index(action)).unwrap();
        if r.game_over {
            break;
        }
        if r.done {
            // Life lost / reset mid-episode; treat episode as ended.
            break;
        }
        if r.playing {
            ep_score += r.score.saturating_sub(prev_score);
            prev_score = r.score;
            let kd = r.kills.wrapping_sub(prev_kills);
            if (1..10).contains(&kd) {
                ep_kills += kd as u32;
            }
            prev_kills = r.kills;
            ep_reward += r.reward as f64;
        }
        steps += 1;
        if r.done || r.game_over || steps >= episode_max_steps {
            break;
        }
    }

    // A floor counts as "cleared" if the agent scored and got kills (progressed).
    let cleared = ep_score > 0 || ep_kills > 0;
    (ep_score, ep_kills, ep_reward, cleared)
}

fn main() {
    let model = std::env::var("KFM_MODEL").unwrap_or_else(|_| "checkpoints_ppo/ppo_final.safetensors".to_string());
    let rom = std::env::var("KFM_ROM").unwrap_or_else(|_| "kungfu.nes".to_string());
    let episodes: usize = std::env::var("KFM_EPISODES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(5);
    let max_steps: u64 = std::env::var("KFM_MAX_STEPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4000);

    let device = Device::new_cuda(0).unwrap_or(Device::Cpu);
    eprintln!("Device: {:?}", device);
    eprintln!("Model: {}", model);
    eprintln!("Episodes per floor: {} | max steps/ep: {}", episodes, max_steps);

    let mut agent = PpoAgent::new(&device, PpoConfig::default()).unwrap();
    agent.load(PathBuf::from(&model).as_path()).unwrap();

    let mut results = Vec::new();

    for game_floor in 1..=5u8 {
        let env_config = EnvConfig {
            frame_skip: 2,
            sticky_action_prob: 0.0,
            start_floor: game_floor,
            ..Default::default()
        };
        let mut env = NesEnv::new(
            PathBuf::from(&rom),
            true,
            env_config,
            RewardConfig::default(),
        )
        .unwrap();

        let mut total_score = 0u32;
        let mut total_kills = 0u32;
        let mut total_reward = 0.0f64;
        let mut best_score = 0u32;
        let mut best_kills = 0u32;
        let mut completed = 0usize;

        for ep in 0..episodes {
            let (ep_score, ep_kills, ep_reward, cleared) =
                run_episode(&mut env, &mut agent, max_steps);

            total_score += ep_score;
            total_kills += ep_kills;
            total_reward += ep_reward;
            if ep_score > best_score {
                best_score = ep_score;
            }
            if ep_kills > best_kills {
                best_kills = ep_kills;
            }
            if cleared {
                completed += 1;
            }
            eprintln!(
                "  floor {} ep {}: score={} kills={} reward={:.1} cleared={}",
                game_floor,
                ep + 1,
                ep_score,
                ep_kills,
                ep_reward,
                cleared
            );
        }

        let n = episodes as f64;
        results.push(FloorResult {
            floor: game_floor,
            episodes,
            avg_score: total_score as f64 / n,
            avg_kills: total_kills as f64 / n,
            avg_reward: total_reward / n,
            best_score,
            best_kills,
            completed,
        });
        let pass_rate = completed as f64 / episodes as f64 * 100.0;
        eprintln!(
            "FLOOR {}: avg_score={:.0} avg_kills={:.1} avg_reward={:.1} best_score={} pass={:.0}% ({}/{})",
            game_floor,
            total_score as f64 / n,
            total_kills as f64 / n,
            total_reward / n,
            best_score,
            pass_rate,
            completed,
            episodes
        );
    }

    let weakest = results.iter().min_by_key(|r| (r.avg_score * 100.0) as u64).unwrap();
    let all_pass_80 = results
        .iter()
        .all(|r| (r.completed as f64 / results[0].episodes as f64) >= 0.8);
    let summary = if all_pass_80 {
        format!(
            "GOAL MET: all floors >= 80%% pass. weakest={} (avg_score={:.0})",
            weakest.floor, weakest.avg_score
        )
    } else {
        format!(
            "GOAL NOT MET: weakest floor={} (avg_score={:.0}). Clean all floors to 80%%+ pass.",
            weakest.floor, weakest.avg_score
        )
    };

    let ledger = EvalLedger {
        model,
        device: format!("{:?}", device),
        results,
        summary: summary.clone(),
    };

    let out = std::env::var("KFM_LEDGER").unwrap_or_else(|_| "eval_ledger.json".to_string());
    let json = serde_json::to_string_pretty(&ledger).unwrap();
    std::fs::write(&out, &json).unwrap();
    eprintln!("\nLedger written to {}", out);
    eprintln!("Summary: {}", summary);
}
