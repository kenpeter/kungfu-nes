//! Curriculum proof: one env, floors 2→3→4→5 in sequence.
//! For each floor: set `start_floor`, reset, and verify the episode begins
//! on that floor (fresh score, that floor's enemies spawn) — no playing
//! through earlier floors in between. Ends with a normal floor-1 start.
//!
//! Run: cargo run --release --example curriculum_check

use anyhow::{ensure, Result};
use kungfu_rl_rs::env::{ram, Action, EnvConfig, NesEnv, RewardConfig};
use std::collections::BTreeSet;
use std::path::PathBuf;

fn main() -> Result<()> {
    let cfg = EnvConfig {
        frame_skip: 2,
        sticky_action_prob: 0.0,
        start_floor: 2,
        ..Default::default()
    };
    let mut env = NesEnv::new(
        PathBuf::from("kungfu.nes"),
        true,
        cfg,
        RewardConfig::default(),
    )?;

    for game_floor in 2..=5u8 {
        let byte = game_floor - 1;
        // Press the "level select" button for this stage. Same env instance —
        // no earlier floor is played to get here.
        env.env_config.start_floor = game_floor;
        env.reset()?;
        ensure!(env.prev_state.floor == byte, "expected floor byte {byte}, got {}", env.prev_state.floor);
        ensure!(env.prev_state.score == 0, "score must start clean");

        // Walk the floor (parity direction) and collect its enemy roster.
        let progress = if byte.is_multiple_of(2) {
            Action::Left
        } else {
            Action::Right
        };
        let mut seen = BTreeSet::new();
        for _ in 0..300 {
            let r = env.step(progress)?;
            if r.game_over {
                break;
            }
            if r.done {
                // Death: reset() re-applies this stage's floor, like training.
                env.reset()?;
                continue;
            }
            if r.playing && env.prev_state.floor == byte {
                for (active, etype) in env
                    .prev_state
                    .enemy_active
                    .iter()
                    .zip(env.prev_state.enemy_type)
                {
                    if *active && ram::is_expected_enemy_type(byte, etype) {
                        seen.insert(ram::enemy_type_name(etype).to_string());
                    }
                }
            }
        }
        ensure!(!seen.is_empty(), "game floor {game_floor}: no enemies spawned");
        println!(
            "stage floor {game_floor}: starts on byte {byte}, clean score, enemies seen: {}",
            seen.into_iter().collect::<Vec<_>>().join(", ")
        );
    }

    // Final stage: normal full-game start on floor 1.
    env.env_config.start_floor = 0;
    env.reset()?;
    ensure!(env.prev_state.floor == 0 && env.prev_state.score == 0);
    println!("final stage floor 1 (normal start): byte 0, clean score");
    println!("CURRICULUM PROOF OK: floors 2→3→4→5→1 each startable directly, same env, no traversal between stages");
    Ok(())
}
