//! Record one greedy episode of a PPO checkpoint as PPM frames.
//! Usage: cargo run --release --example record_gameplay -- <model> <outdir> [every_n_steps] [start_floor]

use anyhow::Result;
use kungfu_rl_rs::env::{Action, EnvConfig, NesEnv, RewardConfig};
use kungfu_rl_rs::{PpoAgent, PpoConfig};
use std::io::Write;
use std::path::PathBuf;

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let model = PathBuf::from(args.next().expect("usage: record_gameplay <model> <outdir> [every]"));
    let outdir = PathBuf::from(args.next().expect("usage: record_gameplay <model> <outdir> [every]"));
    let every: u64 = args.next().and_then(|s| s.parse().ok()).unwrap_or(2);
    let start_floor: u8 = args.next().and_then(|s| s.parse().ok()).unwrap_or(0);
    std::fs::create_dir_all(&outdir)?;

    let device = candle_core::Device::new_cuda(0).unwrap_or(candle_core::Device::Cpu);
    let mut agent = PpoAgent::new(&device, PpoConfig::default())?;
    agent.load(&model)?;

    let env_config = EnvConfig {
        frame_skip: 2,
        sticky_action_prob: 0.0,
        start_floor,
        ..Default::default()
    };
    // headless=false: video must be enabled or frame_buffer() stays blank.
    let mut env = NesEnv::new(PathBuf::from("kungfu.nes"), false, env_config, RewardConfig::default())?;

    let mut state = env.reset()?;
    let mut total_reward = 0.0f64;
    let mut steps = 0u64;
    let mut frame_idx = 0u64;
    loop {
        let (action, _, _) = agent.act(&state, true)?;
        let result = env.step(Action::from_index(action))?;
        if result.playing {
            total_reward += result.reward as f64;
            steps += 1;
            if steps % every == 0 {
                let fb = env.frame_buffer();
                let path = outdir.join(format!("f{frame_idx:05}.ppm"));
                let mut f = std::fs::File::create(&path)?;
                f.write_all(b"P6\n256 240\n255\n")?;
                let mut rgb = Vec::with_capacity(256 * 240 * 3);
                for px in fb.chunks_exact(4) {
                    rgb.extend_from_slice(&px[..3]);
                }
                f.write_all(&rgb)?;
                frame_idx += 1;
            }
        }
        state = result.state;
        if result.done || steps > 10_000 {
            break;
        }
    }
    eprintln!("recorded {frame_idx} frames, reward={total_reward:.1}, steps={steps}");
    Ok(())
}
