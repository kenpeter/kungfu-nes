use anyhow::Result;
use clap::{Parser, Subcommand};
use kungfu_rl_rs::audio::AudioOutput;
use kungfu_rl_rs::env::{Action, EnvConfig, NesEnv, RewardConfig, ram};
use kungfu_rl_rs::ppo::{PlayPpoArgs, PpoArgs, play_ppo, train_ppo};
use rand::Rng;
use std::path::PathBuf;
use std::time::Instant;

fn blit_rgba_to_u32(fb: &[u8], out: &mut [u32]) {
    for (dst, src) in out.iter_mut().zip(fb.chunks_exact(4)) {
        *dst = ((src[0] as u32) << 16) | ((src[1] as u32) << 8) | (src[2] as u32);
    }
}

fn update_pause_from_window(env: &mut NesEnv, window: &minifb::Window) {
    if window.is_key_pressed(minifb::Key::Space, minifb::KeyRepeat::No) {
        env.toggle_pause();
    }
}

// =============================================================================
// Training
// =============================================================================


// =============================================================================
// Play / Evaluate
fn play(args: &PlayArgs) -> Result<()> {
    eprintln!("═══════════════════════════════════════════════════════════");
    eprintln!("  PLAYING — Kung Fu Master PPO Agent");
    eprintln!("═══════════════════════════════════════════════════════════");

    let device = if args.cpu {
        candle_core::Device::Cpu
    } else {
        #[cfg(target_os = "macos")]
        {
            candle_core::Device::new_metal(0).unwrap_or(candle_core::Device::Cpu)
        }
        #[cfg(target_os = "windows")]
        {
            candle_core::Device::new_cuda(0).unwrap_or(candle_core::Device::Cpu)
        }
        #[cfg(target_os = "linux")]
        {
            candle_core::Device::new_cuda(0).unwrap_or(candle_core::Device::Cpu)
        }
    };
    eprintln!("Device: {:?}", device);

    let env_config = EnvConfig {
        frame_skip: args.frame_skip,
        sticky_action_prob: args.sticky_action_prob,
        ..Default::default()
    };
    let mut env = NesEnv::new(args.rom.clone(), false, env_config, RewardConfig::default())?;
    env.set_clock_enabled(!args.no_clock);
    env.set_real_time(args.real_time || true);  // audio enabled by default
    let _ = env.reset()?;
    env.press_start(60)?;

    let mut agent = kungfu_rl_rs::PpoAgent::new(&device, kungfu_rl_rs::PpoConfig::default())?;
    agent.load(&args.model)?;

    let mut window = minifb::Window::new(
        "Kung Fu Master — PPO Agent",
        256,
        240,
        minifb::WindowOptions {
            resize: true,
            scale: minifb::Scale::X2,
            ..Default::default()
        },
    )?;
    window.set_target_fps(60);

    let mut buf = vec![0u32; 256 * 240];

    for ep in 0..args.episodes {
        let mut state = env.reset()?;
        let mut total_reward = 0.0f64;
        let mut steps = 0u64;
        let mut ep_score = 0u32;
        let mut prev_score = env.prev_state.score;
        let mut ep_kills = 0u32;
        let mut prev_kills = env.prev_state.kill_count;

        loop {
            update_pause_from_window(&mut env, &window);
            env.step_pause()?;
            if env.is_paused() {
                continue;
            }
            let (action, _, _) = agent.act(&state, false)?;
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

            let fb = env.frame_buffer();
            blit_rgba_to_u32(fb, &mut buf);
            window.update_with_buffer(&buf, 256, 240)?;

            if result.done || steps > 20_000 {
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
// =============================================================================


// =============================================================================
// RAM Explorer
// =============================================================================

fn explore(args: &ExploreArgs) -> Result<()> {
    eprintln!("═══════════════════════════════════════════════════════════");
    eprintln!("  RAM EXPLORER — Kung Fu (NES via tetanes-core)");
    eprintln!("═══════════════════════════════════════════════════════════");
    eprintln!("Watch RAM values change as the game runs.");
    eprintln!("Press Start via keyboard if tetanes supports it,");
    eprintln!("or modify this to inject Start presses automatically.");
    eprintln!("═══════════════════════════════════════════════════════════");

    let env_config = EnvConfig {
        frame_skip: 1,
        sticky_action_prob: 0.0,
        ..Default::default()
    };
    let mut env = NesEnv::new(args.rom.clone(), false, env_config, RewardConfig::default())?;
    env.set_clock_enabled(!args.no_clock);
    env.set_real_time(args.real_time);

    let mut window = minifb::Window::new(
        "Kung Fu — RAM Explorer",
        256,
        240,
        minifb::WindowOptions {
            resize: true,
            scale: minifb::Scale::X2,
            ..Default::default()
        },
    )?;
    window.set_target_fps(60);

    let watched: Vec<(&str, u16)> = vec![
        ("Game Mode", ram::GAME_MODE),
        ("Player X", ram::PLAYER_X),
        ("Player Y", ram::PLAYER_Y),
        ("Player HP", ram::PLAYER_HP),
        ("Player Lives", ram::PLAYER_LIVES),
        ("Player Pose", ram::PLAYER_POSE),
        ("Player State", ram::PLAYER_STATE),
        ("Kill Count", ram::KILL_COUNTER),
        ("Enemy0 X", ram::ENEMY_X[0]),
        ("Enemy0 Type", ram::ENEMY_TYPE[0]),
        ("Boss HP", ram::BOSS_HP.unwrap_or(0x0000)),
        ("Floor", ram::FLOOR),
    ];

    let mut prev_vals: Vec<u8> = watched.iter().map(|_| 0).collect();
    let mut frame = 0u64;
    let mut buf = vec![0u32; 256 * 240];

    env.press_start(120)?;

    while window.is_open() {
        update_pause_from_window(&mut env, &window);
        if env.is_paused() {
            env.step_pause()?;
            continue;
        }
        let mut btn_state = tetanes_core::input::JoypadBtnState::empty();
        if window.is_key_down(minifb::Key::Left) {
            btn_state.set(tetanes_core::input::JoypadBtnState::LEFT, true);
        }
        if window.is_key_down(minifb::Key::Right) {
            btn_state.set(tetanes_core::input::JoypadBtnState::RIGHT, true);
        }
        if window.is_key_down(minifb::Key::Up) {
            btn_state.set(tetanes_core::input::JoypadBtnState::UP, true);
        }
        if window.is_key_down(minifb::Key::Down) {
            btn_state.set(tetanes_core::input::JoypadBtnState::DOWN, true);
        }
        if window.is_key_down(minifb::Key::Z) {
            btn_state.set(tetanes_core::input::JoypadBtnState::B, true);
        }
        if window.is_key_down(minifb::Key::X) {
            btn_state.set(tetanes_core::input::JoypadBtnState::A, true);
        }
        if window.is_key_down(minifb::Key::A) {
            btn_state.set(tetanes_core::input::JoypadBtnState::SELECT, true);
        }
        if window.is_key_down(minifb::Key::S) {
            btn_state.set(tetanes_core::input::JoypadBtnState::START, true);
        }

        env.set_input_state(btn_state);
        env.clock_frame()?;
        frame += 1;

        let fb = env.frame_buffer();
        blit_rgba_to_u32(fb, &mut buf);
        window.update_with_buffer(&buf, 256, 240)?;

        if frame.is_multiple_of(30) {
            println!("\r\n--- Frame {frame} ---");
            println!("\r  Score: {}", env.read_score());
            println!("\r  Timer: {}", env.read_timer());
            println!("\r  Kill Count: {}", env.peek(ram::KILL_COUNTER));
            for (i, (name, addr)) in watched.iter().enumerate() {
                let val = env.peek(*addr);
                let changed = if val != prev_vals[i] {
                    " ← CHANGED"
                } else {
                    ""
                };
                println!("\r  {name:<14} [0x{addr:04X}] = {val:3} (0x{val:02X}){changed}");
                prev_vals[i] = val;
            }

            for i in 0..4 {
                let pose = env.peek(ram::ENEMY_POSE[i]);
                if pose != 0 && pose != 0x7F {
                    let etype = env.peek(ram::ENEMY_TYPE[i]);
                    let ex = env.peek(ram::ENEMY_X[i]);
                    let ey = env.peek(ram::ENEMY_Y[i]);
                    let ef = env.peek(ram::ENEMY_FACING[i]);
                    let tname = ram::enemy_type_name(etype);
                    let facing = if ef == 0 { "L" } else { "R" };
                    println!("\r  Enemy[{i}]: {tname:>9} @ ({ex},{ey}) facing={facing}");
                }
            }
        }
    }

    Ok(())
}

// =============================================================================
// Random Baseline
// =============================================================================

fn baseline(args: &BaselineArgs) -> Result<()> {
    eprintln!("Running random agent baseline...");

    let env_config = EnvConfig {
        sticky_action_prob: 0.0,
        ..Default::default()
    };
    let mut env = NesEnv::new(args.rom.clone(), true, env_config, RewardConfig::default())?;
    env.set_clock_enabled(!args.no_clock);
    env.set_real_time(args.real_time);
    let mut rng = rand::rng();
    let mut rewards = Vec::new();

    for ep in 0..10 {
        let _state = env.reset()?;
        let mut total_reward = 0.0;
        let mut steps = 0u64;
        let mut ep_score = 0u32;
        let mut prev_score = env.prev_state.score;
        let mut ep_kills = 0u32;
        let mut prev_kill_count = env.prev_state.kill_count;

        loop {
            env.step_pause()?;
            if env.is_paused() {
                continue;
            }
            let action = Action::from_index(rng.random_range(0..Action::COUNT));
            let result = env.step(action)?;
            if result.playing {
                total_reward += result.reward as f64;
                steps += 1;

                let kill_delta = result.kills.wrapping_sub(prev_kill_count);
                if kill_delta > 0 && kill_delta < 10 {
                    ep_kills += kill_delta as u32;
                }
                prev_kill_count = result.kills;

                let score_delta = result.score.saturating_sub(prev_score);
                ep_score += score_delta;
                prev_score = result.score;
            }

            if result.done || steps > 10_000 {
                break;
            }
        }

        eprintln!(
            "Random ep {}: reward={total_reward:.1}, steps={steps}, score={ep_score}, top={}, kills={ep_kills}",
            ep + 1,
            env.prev_state.top_score,
        );
        rewards.push(total_reward);
    }

    let mean = rewards.iter().sum::<f64>() / rewards.len() as f64;
    let max = rewards.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    eprintln!("\nBaseline: mean={mean:.1}, max={max:.1}");
    Ok(())
}

// =============================================================================
// Manual Play (Keyboard)
// =============================================================================

fn manual(args: &ManualArgs) -> Result<()> {
    eprintln!("═══════════════════════════════════════════════════════════");
    eprintln!("  MANUAL — Kung Fu Master (Keyboard)");
    eprintln!("═══════════════════════════════════════════════════════════");
    eprintln!("Arrows: Move | Z: B (Punch) | X: A (Kick) | A: Select | S: Start");
    eprintln!("Space: Pause | Esc: Quit");

    let env_config = EnvConfig {
        frame_skip: 1,
        sticky_action_prob: 0.0,
        ..Default::default()
    };
    let mut env = NesEnv::new(args.rom.clone(), false, env_config, RewardConfig::default())?;
    env.set_clock_enabled(!args.no_clock);
    env.set_real_time(args.real_time);
    let _ = env.reset()?;
    env.press_start(60)?;

    let mut window = minifb::Window::new(
        "Kung Fu Master — Manual",
        256,
        240,
        minifb::WindowOptions {
            resize: true,
            scale: minifb::Scale::X2,
            ..Default::default()
        },
    )?;
    window.set_target_fps(60);

    let mut buf = vec![0u32; 256 * 240];

    while window.is_open() {
        update_pause_from_window(&mut env, &window);
        if window.is_key_pressed(minifb::Key::Escape, minifb::KeyRepeat::No) {
            break;
        }
        if window.is_key_pressed(minifb::Key::Space, minifb::KeyRepeat::No) {
            env.toggle_pause();
        }

        let mut btn_state = tetanes_core::input::JoypadBtnState::empty();
        if window.is_key_down(minifb::Key::Left) {
            btn_state.set(tetanes_core::input::JoypadBtnState::LEFT, true);
        }
        if window.is_key_down(minifb::Key::Right) {
            btn_state.set(tetanes_core::input::JoypadBtnState::RIGHT, true);
        }
        if window.is_key_down(minifb::Key::Up) {
            btn_state.set(tetanes_core::input::JoypadBtnState::UP, true);
        }
        if window.is_key_down(minifb::Key::Down) {
            btn_state.set(tetanes_core::input::JoypadBtnState::DOWN, true);
        }
        if window.is_key_down(minifb::Key::Z) {
            btn_state.set(tetanes_core::input::JoypadBtnState::B, true);
        }
        if window.is_key_down(minifb::Key::X) {
            btn_state.set(tetanes_core::input::JoypadBtnState::A, true);
        }
        if window.is_key_down(minifb::Key::A) {
            btn_state.set(tetanes_core::input::JoypadBtnState::SELECT, true);
        }
        if window.is_key_down(minifb::Key::S) {
            btn_state.set(tetanes_core::input::JoypadBtnState::START, true);
        }

        if !env.is_paused() {
            env.set_input_state(btn_state);
            env.clock_frame()?;
        } else {
            env.step_pause()?;
        }

        let fb = env.frame_buffer();
        blit_rgba_to_u32(fb, &mut buf);
        window.update_with_buffer(&buf, 256, 240)?;
    }

    Ok(())
}

// =============================================================================
// CLI
// =============================================================================

#[derive(Parser)]
#[command(
    name = "kungfu-rl",
    about = "Kung Fu Master NES — PPO RL Agent (default; DQN via train-dqn/train-parallel)"
)]
struct Cli {
    /// Defaults to PPO training when omitted.
    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    Explore(ExploreArgs),
    /// Train with PPO (default algorithm).
    Train(PpoArgs),
    /// Train with PPO (default algorithm, explicit form).
    #[command(name = "ppo", alias = "train-ppo")]
    Ppo(PpoArgs),
    /// Play a PPO model.
    #[command(name = "play-ppo")]
    PlayPpo(PlayPpoArgs),
    Manual(ManualArgs),
    Baseline(BaselineArgs),
}

#[derive(Parser)]
struct ExploreArgs {
    #[arg(long)]
    rom: PathBuf,
    #[arg(long, default_value_t = false)]
    no_clock: bool,
    #[arg(long, default_value_t = false)]
    real_time: bool,
}


#[derive(Parser)]
struct PlayArgs {
    #[arg(long)]
    rom: PathBuf,
    #[arg(long)]
    model: PathBuf,
    #[arg(long, default_value = "5")]
    episodes: usize,
    #[arg(long, default_value = "0.0")]
    epsilon: f64,
    #[arg(long, default_value_t = false)]
    dump_weights: bool,
    #[arg(long, default_value = "0")]
    q_log_interval: u64,
    #[arg(long, default_value = "2")]
    frame_skip: u32,
    #[arg(long, default_value = "0.25")]
    sticky_action_prob: f64,
    #[arg(long, default_value_t = false)]
    cpu: bool,
    #[arg(long, default_value_t = false)]
    no_clock: bool,
    #[arg(long, default_value_t = false)]
    real_time: bool,
    #[arg(long, default_value = "1.0")]
    volume: f32,
    #[arg(long, default_value_t = false)]
    no_audio: bool,
}

#[derive(Parser)]
struct ManualArgs {
    #[arg(long)]
    rom: PathBuf,
    #[arg(long, default_value_t = false)]
    no_clock: bool,
    #[arg(long, default_value_t = false)]
    real_time: bool,
}

#[derive(Parser)]
struct BaselineArgs {
    #[arg(long)]
    rom: PathBuf,
    #[arg(long, default_value_t = false)]
    no_clock: bool,
    #[arg(long, default_value_t = false)]
    real_time: bool,
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(std::env::var("RUST_LOG").unwrap_or_else(|_| "warn".to_string()))
        .init();

    let cli = Cli::parse();

    // PPO is the default network: `train`, `ppo`, and no subcommand all train PPO.
    match &cli.command {
        Some(Commands::Explore(args)) => explore(args),
        Some(Commands::Train(args)) | Some(Commands::Ppo(args)) => train_ppo(args),
        Some(Commands::PlayPpo(args)) => play_ppo(args),
        Some(Commands::Manual(args)) => manual(args),
        Some(Commands::Baseline(args)) => baseline(args),
        None => train_ppo(&PpoArgs::default()),
    }
}
