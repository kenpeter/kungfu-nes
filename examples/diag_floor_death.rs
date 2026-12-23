use kungfu_rl_rs::env::{Action, EnvConfig, NesEnv, RewardConfig};
use kungfu_rl_rs::ppo::{PpoAgent, PpoConfig};
use candle_core::Device;
use std::path::PathBuf;

fn main() {
    let floor: u8 = std::env::var("KFM_FLOOR")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2);
    let model = std::env::var("KFM_MODEL").unwrap_or_else(|_| "checkpoints_ppo/ppo_final.safetensors".to_string());
    let max_steps: u64 = std::env::var("KFM_MAX_STEPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3000);

    let device = Device::new_cuda(0).unwrap_or(Device::Cpu);
    eprintln!("=== Floor-{} death diagnostic ===", floor);
    eprintln!("Model: {}", model);
    eprintln!("Device: {:?}", device);
    eprintln!("Max steps: {}", max_steps);

    let mut agent = PpoAgent::new(&device, PpoConfig::default()).unwrap();
    agent.load(PathBuf::from(&model).as_path()).unwrap();

    let env_config = EnvConfig {
        frame_skip: 2,
        sticky_action_prob: 0.0,
        start_floor: floor,
        ..Default::default()
    };
    let mut env = NesEnv::new(
        PathBuf::from("kungfu.nes"),
        true,
        env_config,
        RewardConfig::default(),
    )
    .unwrap();

    let mut state = env.reset().unwrap();
    eprintln!(
        "Start: floor={} score={} lives={} hp={} x=0x{:02X} page={} boss_active={} boss_hp={}",
        env.prev_state.floor,
        env.prev_state.score,
        env.prev_state.player_lives,
        env.prev_state.player_hp,
        env.prev_state.player_x,
        env.prev_state.page,
        env.prev_state.boss_active,
        env.prev_state.boss_hp
    );

    let mut steps = 0u64;
    let mut total_reward = 0.0f64;
    let mut prev_score = env.prev_state.score;
    let mut prev_kills = env.prev_state.kill_count;

    for _ in 0..max_steps {
        let (action, _, _) = agent.act(&state, true).unwrap();
        let r = env.step(Action::from_index(action)).unwrap();
        steps += 1;
        total_reward += r.reward as f64;

        if r.playing {
            let sd = r.score.saturating_sub(prev_score);
            let kd = r.kills.wrapping_sub(prev_kills);
            prev_score = r.score;
            prev_kills = r.kills;
            if sd > 0 || kd > 0 {
                eprintln!(
                    "  step={} score={} kills={} x=0x{:02X} page={} floor={} boss_hp={} lives={} hp={} reward={:.1}",
                    steps, r.score, r.kills, env.prev_state.player_x, env.prev_state.page,
                    env.prev_state.floor, env.prev_state.boss_hp, env.prev_state.player_lives,
                    env.prev_state.player_hp, r.reward
                );
            }
        }

        if r.life_lost {
            eprintln!("\n=== DEATH at step {} ===", steps);
            eprintln!("  score={} kills={} total_reward={:.1}", r.score, r.kills, total_reward);
            eprintln!(
                "  floor={} x=0x{:02X} page={} y=0x{:02X} boss_x=0x{:02X} boss_y=0x{:02X} boss_hp={} boss_active={}",
                env.prev_state.floor, env.prev_state.player_x, env.prev_state.page,
                env.prev_state.player_y, env.prev_state.boss_x, env.prev_state.boss_y,
                env.prev_state.boss_hp, env.prev_state.boss_active
            );
            eprintln!(
                "  lives={} hp={} player_state=0x{:02X} player_pose=0x{:02X} timer={} shrug={}",
                env.prev_state.player_lives, env.prev_state.player_hp,
                env.prev_state.player_state, env.prev_state.player_pose,
                env.prev_state.timer, env.prev_state.shrug_counter
            );
            eprintln!("  Enemy slots:");
            for i in 0..4 {
                if env.prev_state.enemy_active[i] {
                    eprintln!(
                        "    [{}] type={} x=0x{:02X} y=0x{:02X} energy={} attack={} pose=0x{:02X} facing={}",
                        i,
                        kungfu_rl_rs::env::ram::enemy_type_name(env.prev_state.enemy_type[i]),
                        env.prev_state.enemy_x[i],
                        env.prev_state.enemy_y[i],
                        env.prev_state.enemy_energy[i],
                        env.prev_state.enemy_attack[i],
                        env.prev_state.enemy_pose[i],
                        env.prev_state.enemy_facing[i]
                    );
                }
            }
            eprintln!(
                "  Knife slots: active={:?} x={:?} y={:?}",
                env.prev_state.knife_active,
                env.prev_state.knife_x,
                env.prev_state.knife_y
            );
            break;
        }

        if r.game_over {
            eprintln!("\n=== GAME OVER at step {} ===", steps);
            break;
        }

        if r.done {
            // life lost handled above; reset for next sub-episode
            let _ = env.reset().unwrap();
            state = env.prev_state.to_features_with_prev(None);
            prev_score = env.prev_state.score;
            prev_kills = env.prev_state.kill_count;
            continue;
        }

        state = r.state;
        if steps % 200 == 0 && r.playing {
            eprintln!(
                "  step={} still alive score={} kills={} x=0x{:02X} floor={}",
                steps, r.score, r.kills, env.prev_state.player_x, env.prev_state.floor
            );
        }
    }

    eprintln!("\nDone. steps={} total_reward={:.1}", steps, total_reward);
}
