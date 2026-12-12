use kungfu_rl_rs::{Action, EnvConfig, NesEnv, PpoAgent, RewardConfig};
use std::path::PathBuf;

fn sdx(a: u8, b: u8) -> i32 {
    let mut d = a as i32 - b as i32;
    if d > 128 { d -= 256; } else if d < -128 { d += 256; }
    d
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let steps: u64 = args.windows(2).find(|w| w[0] == "--steps").and_then(|w| w[1].parse().ok()).unwrap_or(40000);
    let model = args.windows(2).find(|w| w[0] == "--model").map(|w| w[1].clone())
        .unwrap_or_else(|| "checkpoints_ppo/ppo_best.safetensors".into());
    let device = candle_core::Device::Cpu;
    let mut agent = PpoAgent::new(&device, Default::default())?;
    agent.load(&PathBuf::from(&model))?;
    let cfg = EnvConfig { frame_skip: 2, sticky_action_prob: 0.0, ..Default::default() };
    let mut env = NesEnv::new(PathBuf::from("kungfu.nes"), true, cfg, RewardConfig::default())?;
    let mut state = env.reset()?;

    let names = ["Noop","Right","Left","Crouch","Jump","RightPunch","RightKick","LeftPunch","LeftKick","CrouchPunch","CrouchKick","JumpPunch","JumpKick"];
    // conditional action counts when a knife is inbound within 48px
    let mut hi = [0u64; 13]; // knife above player line (dy < -15): correct = crouch/crouch-attack
    let mut lo = [0u64; 13]; // knife at/below player line: correct = jump/jump-attack
    let (mut hi_n, mut lo_n) = (0u64, 0u64);
    let mut hp_drops_on_knife = 0u64;
    let mut prev_hp: u8 = 48;
    let mut drops_total = 0u64;

    for _ in 0..steps {
        let s = &env.prev_state;
        // classify inbound knives from current state, count agent's next action
        let mut cls_hi = false; let mut cls_lo = false;
        for i in 0..4 {
            if s.knife_active[i] {
                let dx = sdx(s.knife_x[i], s.player_x);
                let inbound = (s.knife_facing[i] == 0 && dx > 0) || (s.knife_facing[i] == 1 && dx < 0);
                if inbound && dx.abs() <= 48 {
                    let dy = s.knife_y[i] as i32 - s.player_y as i32;
                    if dy < -15 { cls_hi = true; } else { cls_lo = true; }
                }
            }
        }
        let (a, _, _) = agent.act(&state, false)?;
        if cls_hi { hi[a] += 1; hi_n += 1; }
        if cls_lo { lo[a] += 1; lo_n += 1; }
        let knife_near = cls_hi || cls_lo;

        let r = env.step(Action::from_index(a))?;
        if !r.playing { state = if r.game_over { env.reset()? } else { r.state }; prev_hp = env.prev_state.player_hp; continue; }
        let s2 = &env.prev_state;
        if s2.player_hp != 0xFF && prev_hp != 0xFF && s2.player_hp < prev_hp {
            drops_total += 1;
            if knife_near { hp_drops_on_knife += 1; }
        }
        if s2.player_hp != 0xFF { prev_hp = s2.player_hp; }
        state = r.state;
        if r.done { state = env.reset()?; prev_hp = env.prev_state.player_hp; }
    }
    let show = |label: &str, v: &[u64; 13], n: u64, good: &[usize]| {
        if n == 0 { println!("{label}: no frames"); return; }
        let good_n: u64 = good.iter().map(|&i| v[i]).sum();
        println!("{label}: {n} frames, correct-response rate {:.1}%", 100.0 * good_n as f64 / n as f64);
        for (i, c) in v.iter().enumerate() { if *c > 0 { println!("   {}: {} ({:.1}%)", names[i], c, 100.0 * *c as f64 / n as f64); } }
    };
    show("HIGH knife inbound (should crouch)", &hi, hi_n, &[3, 9, 10]);
    show("LOW knife inbound (should jump)", &lo, lo_n, &[4, 11, 12]);
    println!("dodge reward accumulated (scaled): {:.1}", env.reward_breakdown().dodge);
    println!("hp drop events: {drops_total} total, {hp_drops_on_knife} while knife inbound within 48px");
    Ok(())
}
