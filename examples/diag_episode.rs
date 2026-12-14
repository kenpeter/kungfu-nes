//! Episode diagnostic with per-floor summaries: steps, global-x range,
//! action histogram, and reward breakdown per floor. With --episodes N it
//! plays N episodes from --start-floor and prints an EVAL clean-rate line
//! (fraction of episodes that reached a later floor).
//! Usage: cargo run --release --example diag_episode -- <model> [stochastic] [start_floor] [--episodes N]

use anyhow::Result;
use kungfu_rl_rs::env::{ram, Action, EnvConfig, NesEnv, RewardConfig};
use kungfu_rl_rs::{PpoAgent, PpoConfig};
use std::collections::HashMap;
use std::path::PathBuf;

fn sdx(a: u8, b: u8) -> i32 {
    let mut d = a as i32 - b as i32;
    if d > 128 { d -= 256; } else if d < -128 { d += 256; }
    d
}

/// Heuristic bot copied from examples/scan_enemies.rs: walk the parity
/// progress direction, approach and attack the nearest enemy, crouch-kick Tom Toms/boss.
fn bot(env: &NesEnv, step: u64) -> Action {
    let s = &env.prev_state;
    let progress = if s.floor.is_multiple_of(2) { Action::Left } else { Action::Right };
    let facing_right = s.player_state & 1 == 1;
    let toward = |dx: i32| if dx > 0 { Action::Right } else { Action::Left };
    let facing_toward = |dx: i32| (dx > 0) == facing_right;
    if s.boss_active != 0 && s.boss_active != 0x7F {
        let dx = sdx(s.boss_x, s.player_x);
        if dx.abs() > 10 && !facing_toward(dx) { return toward(dx); }
        if dx.abs() <= 30 { return Action::CrouchKick; }
        return toward(dx);
    }
    let mut best: Option<(i32, usize)> = None;
    for i in 0..4 {
        if s.enemy_active[i] {
            let dx = sdx(s.enemy_x[i], s.player_x);
            if best.is_none() || dx.abs() < best.unwrap().0.abs() { best = Some((dx, i)); }
        }
    }
    if let Some((dx, i)) = best {
        if dx.abs() > 22 { return toward(dx); }
        if dx.abs() > 9 && !facing_toward(dx) { return toward(dx); }
        if s.enemy_type[i] == 1 { return Action::CrouchKick; }
        if dx > 0 {
            if step % 3 == 0 { Action::RightKick } else { Action::RightPunch }
        } else if step % 3 == 0 { Action::LeftKick } else { Action::LeftPunch }
    } else {
        progress
    }
}

fn main() -> Result<()> {
    unsafe { std::env::set_var("KFM_DEBUG_REWARD", "1") };
    let mut args = std::env::args().skip(1);
    let model = PathBuf::from(args.next().expect("usage: diag_episode <model> [greedy|stochastic|left|noop|bot] [start_floor]"));
    let mut policy = "greedy".to_string();
    let mut start_floor = 0u8;
    let mut episodes: u64 = 1;
    let argv: Vec<String> = args.collect();
    let mut i = 0;
    while i < argv.len() {
        match argv[i].as_str() {
            "stochastic" | "left" | "right" | "noop" | "bot" => policy = argv[i].clone(),
            "--episodes" => {
                i += 1;
                episodes = argv.get(i).and_then(|s| s.parse().ok()).unwrap_or(1);
            }
            _ => {
                if let Ok(n) = argv[i].parse::<u8>() {
                    start_floor = n;
                }
            }
        }
        i += 1;
    }
    let traversal = matches!(policy.as_str(), "left" | "noop" | "bot");
    eprintln!("policy={policy} start_floor={start_floor}");

    let device = candle_core::Device::new_cuda(0).unwrap_or(candle_core::Device::Cpu);
    let mut agent = PpoAgent::new(&device, PpoConfig::default())?;
    agent.load(&model)?;

    let env_config = EnvConfig {
        frame_skip: 2,
        sticky_action_prob: 0.0,
        start_floor,
        ..Default::default()
    };
    let mut env = NesEnv::new(PathBuf::from("kungfu.nes"), true, env_config, RewardConfig::default())?;

    let mut actions: HashMap<String, u64> = HashMap::new();
    let mut clean = 0u64;
    for _ep in 0..episodes {
        env.clear_reward_breakdown();
        let mut state = env.reset()?;
        let start_byte = env.prev_state.floor;
        let mut cur_floor = start_byte;
        let mut steps = 0u64;
        let mut floor_steps = 0u64;
        let mut gx_min = i32::MAX;
        let mut gx_max = i32::MIN;
        actions.clear();
        let mut reached_next = false;

    let summarize = |floor: u8, steps: u64, gx_min: i32, gx_max: i32,
                     actions: &HashMap<String, u64>, env: &NesEnv| {
        let b = env.reward_breakdown();
        let mut top: Vec<(&String, &u64)> = actions.iter().collect();
        top.sort_by_key(|(_, c)| std::cmp::Reverse(**c));
        let top3: Vec<String> = top.iter().take(3).map(|(a, c)| format!("{a}x{c}")).collect();
        eprintln!(
            "FLOOR {floor}: steps={steps} global_x=[{gx_min}..{gx_max}] spread={} | \
             reward energy={:.1} score={:.1} move={:.1} hp={:.1} time={:.1} dodge={:.1} | top actions: {}",
            gx_max - gx_min, b.energy, b.score, b.movement, b.hp, b.time, b.dodge,
            top3.join(", ")
        );
    };

    loop {
        let action = match policy.as_str() {
            "left" => Action::Left,
            "right" => Action::Right,
            "noop" => Action::Noop,
            "bot" => bot(&env, steps),
            _ => {
                let (idx, _, _) = agent.act(&state, policy != "stochastic")?;
                Action::from_index(idx)
            }
        };
        *actions.entry(format!("{action:?}")).or_insert(0) += 1;
        let result = env.step(action)?;
        state = result.state;
        if !result.playing {
            if result.done {
                if traversal && steps < 60_000 {
                    state = env.reset()?;
                    continue;
                }
                break;
            }
            continue;
        }
        steps += 1;
        floor_steps += 1;
        let gx = env.prev_state.global_x();
        gx_min = gx_min.min(gx);
        gx_max = gx_max.max(gx);

        let f = env.prev_state.floor;
        if f != cur_floor {
            if cur_floor == start_byte {
                reached_next = true;
            }
            let s = &env.prev_state;
            eprintln!(
                "TRANSITION {cur_floor}->{f} at step {steps}: page={} px={} py={} pose={} state={} hp={} lives={} gx={} score={} kills={}",
                s.page, s.player_x, s.player_y, s.player_pose, s.player_state, s.player_hp, s.player_lives, gx, s.score, s.kill_count
            );
            summarize(cur_floor, floor_steps, gx_min, gx_max, &actions, &env);
            env.clear_reward_breakdown();
            cur_floor = f;
            floor_steps = 0;
            gx_min = i32::MAX;
            gx_max = i32::MIN;
            actions.clear();
        } else if f >= 1 && steps % 50 == 0 {
            let s = &env.prev_state;
            let enemies: Vec<String> = (0..4)
                .filter(|&i| s.enemy_active[i])
                .map(|i| format!("{}@x{}p{}", ram::enemy_type_name(s.enemy_type[i]), s.enemy_x[i], s.enemy_pose[i]))
                .collect();
            eprintln!(
                "  step {steps} floor={f} gx={gx} page={} px={} py={} pose={} hp={} score={} kills={} | act={action:?} | enemies: {}",
                s.page, s.player_x, s.player_y, s.player_pose, s.player_hp, s.score, s.kill_count,
                if enemies.is_empty() { "-".into() } else { enemies.join(", ") }
            );
        }
        if steps > 60_000 || (!traversal && steps > 20_000) {
            break;
        }
        if result.done {
            if traversal {
                state = env.reset()?;
            } else {
                break;
            }
        }
    }
        summarize(cur_floor, floor_steps, gx_min, gx_max, &actions, &env);
        eprintln!("episode end: steps={steps} floor={} score={} kills={}", env.prev_state.floor, env.prev_state.score, env.prev_state.kill_count);
        if reached_next {
            clean += 1;
        }
    }
    eprintln!(
        "EVAL episodes={} clean={} clean_rate={:.2}",
        episodes,
        clean,
        clean as f64 / episodes.max(1) as f64
    );
    Ok(())
}
