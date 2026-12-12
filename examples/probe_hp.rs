use kungfu_rl_rs::{Action, EnvConfig, NesEnv, PpoAgent, RewardConfig};
use std::collections::BTreeSet;
use std::path::PathBuf;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let steps: u64 = args.windows(2).find(|w| w[0]=="--steps").and_then(|w| w[1].parse().ok()).unwrap_or(30000);
    let model = args.windows(2).find(|w| w[0]=="--model").map(|w| w[1].clone()).unwrap_or_else(|| "checkpoints_ppo/ppo_best.safetensors".into());
    let device = candle_core::Device::Cpu;
    let mut agent = PpoAgent::new(&device, Default::default())?;
    agent.load(&PathBuf::from(&model))?;
    let cfg = EnvConfig { frame_skip: 2, sticky_action_prob: 0.0, ..Default::default() };
    let mut env = NesEnv::new(PathBuf::from("kungfu.nes"), true, cfg, RewardConfig::default())?;
    let mut state = env.reset()?;
    let mut hp_seen = BTreeSet::new();
    let mut hp_drops = 0u64; let mut prev_hp: u8 = 48;
    let mut boss_frames = 0u64; let mut boss_hp_seen = BTreeSet::new();
    let mut boss_drops = 0u64; let mut prev_boss_hp: Option<u8> = None;
    let mut boss_actions = [0u64; 13];
    let mut boss_dx_sum: i64 = 0;
    let mut max_floor = 0u8; let mut lives_lost = 0u64; let mut prev_lives = env.prev_state.player_lives;
    for _ in 0..steps {
        let (a, _, _) = agent.act(&state, false)?;
        let r = env.step(Action::from_index(a))?;
        if !r.playing { state = if r.game_over { env.reset()? } else { r.state }; continue; }
        let s = &env.prev_state;
        if s.player_hp != 0xFF { hp_seen.insert(s.player_hp); if s.player_hp < prev_hp { hp_drops += 1; } prev_hp = s.player_hp; }
        if s.boss_active != 0 && s.boss_active != 0x7F {
            boss_actions[a] += 1;
            let mut dx = s.boss_x as i32 - s.player_x as i32;
            if dx > 128 { dx -= 256; } else if dx < -128 { dx += 256; }
            boss_dx_sum += dx.abs() as i64;
            boss_frames += 1; boss_hp_seen.insert(s.boss_hp);
            if let Some(p) = prev_boss_hp { if s.boss_hp < p { boss_drops += 1; } }
            prev_boss_hp = Some(s.boss_hp);
        } else { prev_boss_hp = None; }
        max_floor = max_floor.max(s.floor);
        if s.player_lives < prev_lives { lives_lost += 1; } prev_lives = s.player_lives;
        state = r.state;
        if r.done { state = env.reset()?; }
    }
    println!("player_hp values seen: {:?}", hp_seen.iter().collect::<Vec<_>>());
    println!("player_hp drop events: {hp_drops}, lives lost: {lives_lost}");
    println!("boss active frames: {boss_frames}, boss_hp values: {:?}, boss_hp drop events: {boss_drops}",
        boss_hp_seen.iter().collect::<Vec<_>>());
    println!("max floor byte reached: {max_floor}");
    let names = ["Noop","Right","Left","Crouch","Jump","RightPunch","RightKick","LeftPunch","LeftKick","CrouchPunch","CrouchKick","JumpPunch","JumpKick"];
    if boss_frames > 0 {
        println!("mean |boss dx| while active: {:.1}px", boss_dx_sum as f64 / boss_frames as f64);
        for (i, c) in boss_actions.iter().enumerate() { if *c > 0 { println!("  boss-active action {}: {}", names[i], c); } }
    }
    Ok(())
}
