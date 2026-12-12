//! Headless RAM scanner: plays Kung Fu with a simple heuristic bot (or by
//! poking the floor byte) and records, for every floor, which enemy type IDs
//! actually appear in the four enemy slots ENEMY_TYPE ($0087-$008A).
//!
//! Usage:
//!   cargo run --example scan_enemies -- [--steps 40000] [--rom kungfu.nes]
//!   cargo run --example scan_enemies -- --poke-floor 2 --steps 8000
use kungfu_rl_rs::{Action, EnvConfig, NesEnv, RewardConfig, ram};
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

fn sdx(a: u8, b: u8) -> i32 {
    let mut d = a as i32 - b as i32;
    if d > 128 { d -= 256; } else if d < -128 { d += 256; }
    d
}

fn bot(env: &NesEnv, step: u64) -> Action {
    let s = &env.prev_state;
    let progress = if s.floor.is_multiple_of(2) { Action::Left } else { Action::Right };
    let facing_right = s.player_state & 1 == 1;
    let toward = |dx: i32| -> Action {
        if dx > 0 { Action::Right } else { Action::Left }
    };
    let facing_toward = |dx: i32| (dx > 0) == facing_right;
    let attack = |dx: i32, low: bool, step: u64| -> Action {
        if low || step % 3 == 0 {
            if dx > 0 { Action::RightKick } else { Action::LeftKick }
        } else if dx > 0 { Action::RightPunch } else { Action::LeftPunch }
    };

    // Boss first: crouch-kick spam next to him (per GameFAQs), face him first.
    if s.boss_active != 0 && s.boss_active != 0x7F {
        let dx = sdx(s.boss_x, s.player_x);
        if dx.abs() > 10 && !facing_toward(dx) { return toward(dx); }
        if dx.abs() <= 30 { return Action::CrouchKick; }
        return toward(dx);
    }
    // Nearest active enemy in the 4 slots.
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
        let low = s.enemy_type[i] == 1; // tiny/Tom Tom must be hit low
        if low { return Action::CrouchKick; }
        return attack(dx, false, step);
    }
    progress
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let get = |k: &str, d: &str| -> String {
        args.windows(2).find(|w| w[0] == k).map(|w| w[1].clone()).unwrap_or_else(|| d.into())
    };
    let steps: u64 = get("--steps", "40000").parse().unwrap_or(40000);
    let rom = PathBuf::from(get("--rom", "kungfu.nes"));
    let poke_floor: Option<u8> = args.windows(2).find(|w| w[0] == "--poke-floor")
        .and_then(|w| w[1].parse().ok());

    let cfg = EnvConfig { frame_skip: 2, sticky_action_prob: 0.0, ..Default::default() };
    let mut env = NesEnv::new(rom, true, cfg, RewardConfig::default())?;
    env.reset()?;
    if let Some(f) = poke_floor {
        env.poke(ram::FLOOR, f);
        eprintln!("[scan] poked FLOOR ($005F) = {f}");
    }

    // floor -> set of type IDs seen active; (floor,type) -> frame count
    let mut seen: BTreeMap<u8, BTreeSet<u8>> = BTreeMap::new();
    let mut counts: BTreeMap<(u8, u8), u64> = BTreeMap::new();
    let mut yrange: BTreeMap<u8, (u8, u8)> = BTreeMap::new();
    let mut last_floor = u8::MAX;

    for step in 0..steps {
        let result = env.step(bot(&env, step))?;
        if let Some(f) = poke_floor { env.poke(ram::FLOOR, f); }
        let s = &env.prev_state;
        if s.floor != last_floor {
            eprintln!("[scan] step {step}: floor byte = {} score={} kills={}",
                s.floor, s.score, s.kill_count);
            last_floor = s.floor;
        }
        for i in 0..4 {
            if s.enemy_active[i] {
                let t = s.enemy_type[i];
                seen.entry(s.floor).or_default().insert(t);
                *counts.entry((s.floor, t)).or_insert(0) += 1;
                let e = yrange.entry(t).or_insert((s.enemy_y[i], s.enemy_y[i]));
                e.0 = e.0.min(s.enemy_y[i]); e.1 = e.1.max(s.enemy_y[i]);
            }
        }
        if result.game_over {
            eprintln!("[scan] step {step}: game over, resetting");
            env.reset()?;
            if let Some(f) = poke_floor { env.poke(ram::FLOOR, f); }
        }
    }
    println!("=== scan summary ({} steps) ===", steps);
    for (floor, types) in &seen {
        let list: Vec<String> = types.iter().map(|t| {
            let n = counts[&(*floor, *t)];
            let (lo, hi) = yrange[t];
            format!("type {t} ({} frames, y {lo}..{hi})", n)
        }).collect();
        println!("floor byte {floor} (floor {}): {}", floor + 1, list.join(", "));
    }
    println!("max floor byte reached: {}", seen.keys().max().copied().unwrap_or(255));
    Ok(())
}
