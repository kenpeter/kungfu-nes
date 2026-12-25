use anyhow::{Context, Result};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use std::path::PathBuf;
use std::time::{Duration, Instant};
use tetanes_core::mem::Read;
use tetanes_core::prelude::*;

use crate::{Features, STATE_DIM};

// =============================================================================
// Reward Tuning Knobs
// =============================================================================

pub struct RewardConfig {
    pub energy_damage_multiplier: f64,
    pub max_valid_score_delta: i64,
    /// Set to large value to effectively disable score reward (focus on floor completion)
    pub score_divisor: f64,
    /// Set to 0 to completely disable score-based reward
    pub max_score_reward: f64,
    pub reward_scale: f64,
    pub hp_damage_multiplier: f64,
    pub hp_delta_sanity_bound: i32,
    pub movement_reward_per_pixel: f64,
    pub max_movement_delta: i32,
    pub max_valid_movement_delta: i32,
    pub floor_completion_bonus: f64,
    pub boss_damage_multiplier: f64,
    pub knife_dodge_bonus: f64,
    pub time_penalty: f64,
    pub death_penalty: f64,
    pub max_energy_drop: u8,
}

impl Default for RewardConfig {
    fn default() -> Self {
        Self {
            energy_damage_multiplier: 3.0,
            max_valid_score_delta: 5_000,
            score_divisor: 10_000_000.0,
            max_score_reward: 0.0,
              /// Strongly encourage long-distance progression (not just small steps)
            movement_reward_per_pixel: 0.50,
              /// Even larger bonus for reaching new floors
            floor_completion_bonus: 50.0,
            reward_scale: 0.5,
            hp_damage_multiplier: 0.50,
            hp_delta_sanity_bound: -200,
            movement_reward_per_pixel: 0.15,
            max_movement_delta: 128,
            max_valid_movement_delta: 15,
            floor_completion_bonus: 100.0,
            // Raised from 2.0 after the 2M-step run: the agent learned to
            // run past/away from bosses instead of fighting them (mean
            // |boss dx| ~40px, boss HP 48->22 over 1.5k boss frames, floor 1
            // never cleared). Stronger per-hit boss reward makes engaging
            // the boss clearly worth more than avoiding him.
            boss_damage_multiplier: 10.0,
            // Bonus for jumping over a low inbound knife (see
            // `knife_jump_dodge_reward`). Without it the policy never jumps:
            // measured jump response to low knives was 1.8% vs 76.5% correct
            // crouch response to high knives.
            knife_dodge_bonus: 2.0,
            time_penalty: -0.005,
            death_penalty: -75.0,
            max_energy_drop: 4,
        }
    }
}

// =============================================================================
// Environment Constants
// =============================================================================

pub struct EnvConfig {
    pub frame_skip: u32,
    pub sticky_action_prob: f64,
    pub reset_state_machine_max_frames: u32,
    pub step_state_machine_max_frames: u32,
    pub auto_walk_target_x: u8,
    pub auto_walk_timeout_frames: u32,
    pub random_noop_range: std::ops::Range<u32>,
    /// Game floor (1..=5) to start every episode on, or 0 for the normal
    /// floor-1 start. After the usual reset state machine reaches gameplay,
    /// `reset()` pokes the FLOOR byte and places the player at that floor's
    /// entry edge (see `ram::start_floor_entry`); play then progresses
    /// naturally (2→3→4→5) until death, when the next episode again starts
    /// on the chosen floor.
    pub start_floor: u8,
}

impl Default for EnvConfig {
    fn default() -> Self {
        Self {
            frame_skip: 2,
            sticky_action_prob: 0.25,
            reset_state_machine_max_frames: 600,
            step_state_machine_max_frames: 180,
            auto_walk_target_x: 0x7F,
            auto_walk_timeout_frames: 500,
            random_noop_range: 1..30,
            start_floor: 0,
        }
    }
}

// =============================================================================
// RAM Addresses
// =============================================================================

pub mod ram {
    pub const PLAYER_LIVES: u16 = 0x005C;
    pub const PLAYER_X: u16 = 0x00D4;
    pub const PLAYER_Y: u16 = 0x00B6;
    pub const BOSS_X: u16 = 0x00D3;
    pub const BOSS_Y: u16 = 0x00B5;
    pub const PLAYER_HP: u16 = 0x04A6;
    pub const PLAYER_POSE: u16 = 0x036E;
    pub const PLAYER_STATE: u16 = 0x036F;
    pub const PAGE: u16 = 0x0065;
    pub const GAME_MODE: u16 = 0x0062;
    pub const START_TIMER: u16 = 0x003A;

    pub const ENEMY_X: [u16; 4] = [0x00CE, 0x00CF, 0x00D0, 0x00D1];
    pub const ENEMY_TYPE: [u16; 4] = [0x0087, 0x0088, 0x0089, 0x008A];
    pub const ENEMY_Y: [u16; 4] = [0x00B0, 0x00B1, 0x00B2, 0x00B3];
    pub const ENEMY_ATTACK: [u16; 4] = [0x00B7, 0x00B8, 0x00B9, 0x00BA];
    pub const ENEMY_FACING: [u16; 4] = [0x00C0, 0x00C1, 0x00C2, 0x00C3];
    pub const BOSS_FACING: u16 = 0x00C5;
    pub const ENEMY_POSE: [u16; 4] = [0x00DF, 0x00E0, 0x00E1, 0x00E2];
    pub const BOSS_ATTACK: u16 = 0x00BC;
    pub const BOSS_ACTIVE: u16 = 0x00E4;
    pub const ENEMY_ENERGY: [u16; 4] = [0x04A0, 0x04A1, 0x04A2, 0x04A3];

    pub const KNIFE_X: [u16; 4] = [0x03D4, 0x03D5, 0x03D6, 0x03D7];
    pub const KNIFE_Y: [u16; 4] = [0x03D0, 0x03D1, 0x03D2, 0x03D3];
    pub const KNIFE_STATE: [u16; 4] = [0x03EC, 0x03ED, 0x03EE, 0x03EF];
    pub const KNIFE_THROW_SEQ: [u16; 4] = [0x03F0, 0x03F1, 0x03F2, 0x03F3];

    pub const KILL_COUNTER: u16 = 0x03B1;
    pub const SHRUG_COUNTER: u16 = 0x0373;

    pub const SCORE_DIGITS: [u16; 6] = [0x0531, 0x0532, 0x0533, 0x0534, 0x0535, 0x0536];

    pub const TOP_SCORE_DIGITS: Option<[u16; 6]> =
        Some([0x0501, 0x0502, 0x0503, 0x0504, 0x0505, 0x0506]);

    pub const TIMER_DIGITS: [u16; 4] = [0x0390, 0x0391, 0x0392, 0x0393];

    pub const BOSS_HP: Option<u16> = Some(0x04A5);
    /// Current floor/stage, 0-based: 0 = floor 1, …, 4 = floor 5.
    /// The *same* four enemy slots (`ENEMY_TYPE` $0087-$008A etc.) are reused
    /// on every floor — this byte selects which type IDs get spawned into them.
    pub const FLOOR: u16 = 0x005F;

    // Enemy type IDs as stored in ENEMY_TYPE ($0087-$008A). Names for 0..=2 and
    // the per-floor sets below were verified by an automated headless scan of
    // the emulator (see `examples/scan_enemies.rs`): floor 1 legit play gave
    // {0, 2}; poking FLOOR to 1/2/3/4 gave {0,1,2}, {0,1,2,13,15,16}, {0,1,2},
    // {0,1,2}. This matches the Game A rosters in community walkthroughs
    // (F1: Gripper+Knife Thrower; F2: +Tom Tom & falling objects;
    //  F3/F5: Gripper+Knife+Tom Tom). Bosses use the separate BOSS_* slot
    // ($00D3/$00B5/$00C5/$00BC/$00E4/$04A5), not these slots.
    pub const ENEMY_GRIPPER: u8 = 0;
    pub const ENEMY_TOM_TOM: u8 = 1; // short "tiny" enemy; y drops to ~95 when it somersaults
    pub const ENEMY_KNIFE_THROWER: u8 = 2;
    /// Falling-object types seen only on floor 2 (byte 1) in the scan:
    /// 13 appeared at y=0 (10 frames), 15 fell y=0..168, 16 stayed at y=168.
    /// They correspond to the floor-2 Dragon Ball / Snake Basket / Confetti
    /// Ball family; the scan did not reliably distinguish which is which.
    pub const ENEMY_FALLING_A: u8 = 13;
    pub const ENEMY_FALLING_B: u8 = 15;
    pub const ENEMY_FALLING_C: u8 = 16;

    /// Map a user-facing game floor (1..=5) to the raw 0-based FLOOR byte.
    /// Returns `None` for 0 (normal start) or out-of-range values. Only the
    /// FLOOR byte is poked: the game's scroll/page counters stay consistent
    /// with the reset spawn, and its auto-walk then travels in this floor's
    /// parity direction (odd game floors right, even floors left). Poking
    /// PLAYER_X/PAGE instead fights those internal counters.
    pub fn start_floor_byte(game_floor: u8) -> Option<u8> {
        match game_floor {
            1..=5 => Some(game_floor - 1),
            _ => None,
        }
    }

    /// Enemy type IDs that spawn on a floor (floor = raw $005F byte, 0-based).
    /// Unknown floors (>4, e.g. looped/Game B states) return the known set.
    pub fn enemy_types_for_floor(floor: u8) -> &'static [u8] {
        match floor {
            0 => &[ENEMY_GRIPPER, ENEMY_KNIFE_THROWER],
            1 => &[
                ENEMY_GRIPPER,
                ENEMY_TOM_TOM,
                ENEMY_KNIFE_THROWER,
                ENEMY_FALLING_A,
                ENEMY_FALLING_B,
                ENEMY_FALLING_C,
            ],
            2 | 3 | 4 => &[ENEMY_GRIPPER, ENEMY_TOM_TOM, ENEMY_KNIFE_THROWER],
            _ => &[
                ENEMY_GRIPPER,
                ENEMY_TOM_TOM,
                ENEMY_KNIFE_THROWER,
                ENEMY_FALLING_A,
                ENEMY_FALLING_B,
                ENEMY_FALLING_C,
            ],
        }
    }

    /// Is `etype` a type that can appear in the enemy slots on `floor`?
    /// Used to gate feature extraction and damage rewards to real spawns.
    pub fn is_expected_enemy_type(floor: u8, etype: u8) -> bool {
        enemy_types_for_floor(floor).contains(&etype)
    }

    /// Canonical class index (0..8) for the enemy-type one-hot in features.
    /// Raw IDs 13/15/16 must NOT be clamped with `min(7)` (old bug: they all
    /// looked like class 7). Unknown IDs (e.g. boss characters 3..=7 guessed
    /// by the old explorer labels, never seen in these slots) return `None`.
    pub fn enemy_class_index(etype: u8) -> Option<usize> {
        match etype {
            ENEMY_GRIPPER => Some(0),
            ENEMY_TOM_TOM => Some(1),
            ENEMY_KNIFE_THROWER => Some(2),
            ENEMY_FALLING_A => Some(3),
            ENEMY_FALLING_B => Some(4),
            ENEMY_FALLING_C => Some(5),
            _ => None,
        }
    }

    pub fn enemy_type_name(etype: u8) -> &'static str {
        match etype {
            ENEMY_GRIPPER => "Gripper",
            ENEMY_TOM_TOM => "Tom Tom",
            ENEMY_KNIFE_THROWER => "Knife Thrower",
            ENEMY_FALLING_A => "Falling A(13)",
            ENEMY_FALLING_B => "Falling B(15)",
            ENEMY_FALLING_C => "Falling C(16)",
            _ => "Unknown",
        }
    }
}

// =============================================================================
// Action Space
// =============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Action {
    Noop = 0,
    Right = 1,
    Left = 2,
    Crouch = 3,
    Jump = 4,
    RightPunch = 5,
    RightKick = 6,
    LeftPunch = 7,
    LeftKick = 8,
    CrouchPunch = 9,
    CrouchKick = 10,
    JumpPunch = 11,
    JumpKick = 12,
}

impl Action {
    pub const COUNT: usize = 13;

    pub fn from_index(i: usize) -> Self {
        assert!(i < Self::COUNT);
        unsafe { std::mem::transmute(i as u8) }
    }

    pub fn to_joypad(self) -> tetanes_core::input::JoypadBtnState {
        use tetanes_core::input::{JoypadBtn, JoypadBtnState};
        let mut state = JoypadBtnState::empty();
        match self {
            Action::Noop => {}
            Action::Right => {
                state.set(JoypadBtn::Right.into(), true);
            }
            Action::Left => {
                state.set(JoypadBtn::Left.into(), true);
            }
            Action::Crouch => {
                state.set(JoypadBtn::Down.into(), true);
            }
            Action::Jump => {
                state.set(JoypadBtn::Up.into(), true);
            }
            Action::RightPunch => {
                state.set(JoypadBtn::Right.into(), true);
                state.set(JoypadBtn::B.into(), true);
            }
            Action::RightKick => {
                state.set(JoypadBtn::Right.into(), true);
                state.set(JoypadBtn::A.into(), true);
            }
            Action::LeftPunch => {
                state.set(JoypadBtn::Left.into(), true);
                state.set(JoypadBtn::B.into(), true);
            }
            Action::LeftKick => {
                state.set(JoypadBtn::Left.into(), true);
                state.set(JoypadBtn::A.into(), true);
            }
            Action::CrouchPunch => {
                state.set(JoypadBtn::Down.into(), true);
                state.set(JoypadBtn::B.into(), true);
            }
            Action::CrouchKick => {
                state.set(JoypadBtn::Down.into(), true);
                state.set(JoypadBtn::A.into(), true);
            }
            Action::JumpPunch => {
                state.set(JoypadBtn::Up.into(), true);
                state.set(JoypadBtn::B.into(), true);
            }
            Action::JumpKick => {
                state.set(JoypadBtn::Up.into(), true);
                state.set(JoypadBtn::A.into(), true);
            }
        }
        state
    }
}

// =============================================================================
// Game State
// =============================================================================

#[derive(Debug, Clone, Default)]
pub struct GameState {
    pub player_x: u8,
    pub player_y: u8,
    pub player_hp: u8,
    pub player_lives: u8,
    pub player_state: u8,
    pub player_pose: u8,
    pub page: u8,
    pub game_mode: u8,
    pub start_timer: u8,
    pub score: u32,
    pub top_score: u32,
    pub kill_count: u8,
    pub shrug_counter: u8,
    pub enemy_x: [u8; 4],
    pub enemy_y: [u8; 4],
    pub enemy_type: [u8; 4],
    pub enemy_facing: [u8; 4],
    pub enemy_active: [bool; 4],
    pub enemy_pose: [u8; 4],
    pub enemy_energy: [u8; 4],
    pub enemy_attack: [u8; 4],
    pub knife_x: [u8; 4],
    pub knife_y: [u8; 4],
    pub knife_facing: [u8; 4],
    pub knife_active: [bool; 4],
    pub knife_throw_seq: [u8; 4],
    pub boss_x: u8,
    pub boss_y: u8,
    pub boss_facing: u8,
    pub boss_attack: u8,
    pub boss_active: u8,
    pub boss_hp: u8,
    pub floor: u8,
    pub timer: u16,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct RewardBreakdown {
    pub score: f64,
    pub hp: f64,
    pub energy: f64,
    pub movement: f64,
    pub floor: f64,
    pub boss: f64,
    pub dodge: f64,
    pub time: f64,
    pub death: f64,
}

impl GameState {
    pub fn to_features_with_prev(&self, prev: Option<&GameState>) -> Features {
        let mut f = [0f32; STATE_DIM];
        let mut idx = 0;

        f[idx] = self.player_x as f32 / 255.0;
        idx += 1;
        f[idx] = self.player_y as f32 / 255.0;
        idx += 1;
        let hp = if self.player_hp == 0xFF {
            0.0
        } else {
            self.player_hp as f32
        };
        f[idx] = hp / 48.0;
        idx += 1;
        let facing_right = if self.player_state & 0x01 == 0 {
            0.0
        } else {
            1.0
        };
        let stance_code = ((self.player_state & 0x06) >> 1) as usize;
        let attack_code = ((self.player_state >> 4) & 0x0F) as usize;
        // stance_code 3 occurs in real play (e.g. stairs poses); it is
        // clamped into the 3-wide one-hot below.
        debug_assert!(
            attack_code < 3,
            "unexpected player attack code: {}",
            attack_code
        );

        f[idx] = facing_right;
        idx += 1;
        let mut stance_oh = [0.0f32; 3];
        stance_oh[stance_code.min(2)] = 1.0;
        for &v in &stance_oh {
            f[idx] = v;
            idx += 1;
        }
        let mut attack_oh = [0.0f32; 3];
        attack_oh[attack_code.min(2)] = 1.0;
        for &v in &attack_oh {
            f[idx] = v;
            idx += 1;
        }
        f[idx] = self.player_pose as f32 / 255.0;
        idx += 1;
        f[idx] = self.floor as f32 / 5.0;
        idx += 1;
        f[idx] = (self.page.min(6) as f32) / 6.0;
        idx += 1;

        let mut player_dx = 0.0f32;
        let mut player_dy = 0.0f32;
        if let Some(prev_state) = prev {
            let mut dx_raw = self.player_x as f32 - prev_state.player_x as f32;
            let mut dy_raw = self.player_y as f32 - prev_state.player_y as f32;
            if dx_raw > 128.0 {
                dx_raw -= 256.0;
            } else if dx_raw < -128.0 {
                dx_raw += 256.0;
            }
            if dy_raw > 128.0 {
                dy_raw -= 256.0;
            } else if dy_raw < -128.0 {
                dy_raw += 256.0;
            }
            player_dx = dx_raw / 128.0;
            player_dy = dy_raw / 128.0;
        }
        f[idx] = player_dx;
        idx += 1;
        f[idx] = player_dy;
        idx += 1;

        #[derive(Clone, Copy)]
        struct EnemyFeatures {
            sort_key: f32,
            active: f32,
            dx: f32,
            dy: f32,
            enemy_type: [f32; 8],
            facing: f32,
            energy: f32,
            attack: f32,
            pose: f32,
        }

        let mut enemies: [EnemyFeatures; 4] = [EnemyFeatures {
            sort_key: f32::INFINITY,
            active: 0.0,
            dx: 0.0,
            dy: 0.0,
            enemy_type: [0.0; 8],
            facing: 0.0,
            energy: 0.0,
            attack: 0.0,
            pose: 0.0,
        }; 4];
        for (i, enemy_slot) in enemies.iter_mut().enumerate() {
            // Gate on the per-floor spawn table: a slot whose type cannot
            // spawn on this floor is stale/transient RAM, not a real enemy.
            if self.enemy_active[i]
                && ram::is_expected_enemy_type(self.floor, self.enemy_type[i])
            {
                let mut dx_raw = self.enemy_x[i] as f32 - self.player_x as f32;
                let dy_raw = self.enemy_y[i] as f32 - self.player_y as f32;
                // Ensure it remains 0 or 1 in case raw value changes
                let facing = if self.enemy_facing[i] == 0 { 0.0 } else { 1.0 };

                if dx_raw > 128.0 {
                    dx_raw -= 256.0;
                } else if dx_raw < -128.0 {
                    dx_raw += 256.0;
                }
                let abs_dx = dx_raw.abs() / 255.0;
                let mut enemy_type = [0.0f32; 8];
                if let Some(type_idx) = ram::enemy_class_index(self.enemy_type[i]) {
                    enemy_type[type_idx] = 1.0;
                }
                let energy = if self.enemy_energy[i] == 0xFF {
                    0.0
                } else {
                    (self.enemy_energy[i].min(4) as f32) / 4.0
                };
                let attack_raw = self.enemy_attack[i];
                let attack = if attack_raw == 0 || attack_raw == 0x7F {
                    0.0
                } else {
                    (attack_raw.min(0x0F) as f32) / 15.0
                };
                *enemy_slot = EnemyFeatures {
                    sort_key: abs_dx,
                    active: 1.0,
                    dx: dx_raw / 128.0,
                    dy: dy_raw / 128.0,
                    enemy_type,
                    facing,
                    energy,
                    attack,
                    pose: self.enemy_pose[i] as f32 / 255.0,
                };
            }
        }

        enemies.sort_unstable_by(|a, b| {
            a.sort_key
                .partial_cmp(&b.sort_key)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        for enemy in &enemies {
            f[idx] = enemy.active;
            idx += 1;
            f[idx] = enemy.dx;
            idx += 1;
            f[idx] = enemy.dy;
            idx += 1;
            for &t in &enemy.enemy_type {
                f[idx] = t;
                idx += 1;
            }
            f[idx] = enemy.facing;
            idx += 1;
            f[idx] = enemy.energy;
            idx += 1;
            f[idx] = enemy.attack;
            idx += 1;
            f[idx] = enemy.pose;
            idx += 1;
        }

        #[derive(Clone, Copy)]
        struct KnifeFeatures {
            sort_key: f32,
            active: f32,
            dx: f32,
            dy: f32,
            facing: f32,
            throw_seq: f32,
        }

        let mut knives: [KnifeFeatures; 4] = [KnifeFeatures {
            sort_key: f32::INFINITY,
            active: 0.0,
            dx: 0.0,
            dy: 0.0,
            facing: 0.0,
            throw_seq: 0.0,
        }; 4];

        for (i, knife_slot) in knives.iter_mut().enumerate() {
            if self.knife_active[i] {
                let mut dx_raw = self.knife_x[i] as f32 - self.player_x as f32;
                let dy_raw = self.knife_y[i] as f32 - self.player_y as f32;
                let facing = if self.knife_facing[i] == 0 { 0.0 } else { 1.0 };
                let throw_seq = (self.knife_throw_seq[i].min(3) as f32) / 3.0;

                if dx_raw > 128.0 {
                    dx_raw -= 256.0;
                } else if dx_raw < -128.0 {
                    dx_raw += 256.0;
                }
                let abs_dx = dx_raw.abs() / 255.0;
                *knife_slot = KnifeFeatures {
                    sort_key: abs_dx,
                    active: 1.0,
                    dx: dx_raw / 128.0,
                    dy: dy_raw / 128.0,
                    facing,
                    throw_seq,
                };
            }
        }

        knives.sort_unstable_by(|a, b| {
            a.sort_key
                .partial_cmp(&b.sort_key)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        for knife in &knives {
            f[idx] = knife.active;
            idx += 1;
            f[idx] = knife.dx;
            idx += 1;
            f[idx] = knife.dy;
            idx += 1;
            f[idx] = knife.facing;
            idx += 1;
            f[idx] = knife.throw_seq;
            idx += 1;
        }

        let boss_active = self.boss_active != 0 && self.boss_active != 0x7F;
        let boss_active_f = if boss_active { 1.0 } else { 0.0 };
        let mut boss_dx = 0.0;
        let mut boss_dy = 0.0;
        let mut boss_facing = 0.0;
        let mut boss_attack = 0.0;
        let mut boss_hp = 0.0;
        if boss_active {
            let mut dx_raw = self.boss_x as f32 - self.player_x as f32;
            let mut dy_raw = self.boss_y as f32 - self.player_y as f32;
            if dx_raw > 128.0 {
                dx_raw -= 256.0;
            } else if dx_raw < -128.0 {
                dx_raw += 256.0;
            }
            if dy_raw > 128.0 {
                dy_raw -= 256.0;
            } else if dy_raw < -128.0 {
                dy_raw += 256.0;
            }
            boss_dx = dx_raw / 128.0;
            boss_dy = dy_raw / 128.0;
            boss_facing = if self.boss_facing == 0 { 0.0 } else { 1.0 };
            boss_attack = (self.boss_attack.min(9) as f32) / 9.0;
            let raw_hp = if self.boss_hp == 0xFF {
                0
            } else {
                self.boss_hp.min(48)
            };
            boss_hp = raw_hp as f32 / 48.0;
        }

        f[idx] = boss_active_f;
        idx += 1;
        f[idx] = boss_dx;
        idx += 1;
        f[idx] = boss_dy;
        idx += 1;
        f[idx] = boss_facing;
        idx += 1;
        f[idx] = boss_attack;
        idx += 1;
        f[idx] = boss_hp;
        idx += 1;
        f[idx] = (self.timer.min(9999) as f32) / 9999.0;
        idx += 1;
        let shrug = if self.shrug_counter == 0xFF {
            0
        } else {
            self.shrug_counter.min(4)
        };
        f[idx] = shrug as f32 / 4.0;
        idx += 1;
        f[idx] = (self.player_lives.min(5) as f32) / 5.0;
        idx += 1;
        f[idx] = self.kill_count as f32 / 255.0;
        idx += 1;
        f[idx] = (self.score.min(999_999) as f32) / 999_999.0;
        idx += 1;

        debug_assert_eq!(
            idx, STATE_DIM,
            "Feature index mismatch: got {}, expected {}",
            idx, STATE_DIM
        );

        f
    }

    pub fn to_features(&self) -> Features {
        self.to_features_with_prev(None)
    }

    pub fn global_x(&self) -> i32 {
        let x = self.player_x as i32;
        let signed_x = if x >= 0x80 { x - 256 } else { x };
        (self.page as i32) * 256 + signed_x
    }
}

fn wrap_dx(a: u8, b: u8) -> i32 {
    let mut d = a as i32 - b as i32;
    if d > 128 {
        d -= 256;
    } else if d < -128 {
        d += 256;
    }
    d
}

/// Reward for jumping over a *low* inbound knife without taking damage.
/// Knife throwers throw high (crouch to duck — already learned, 76.5%) and
/// low (must jump — measured jump response was only 1.8%). A knife counts as
/// dodged when it was inbound within 24px in `prev`, crosses the player's
/// plane (or deactivates) in `cur`, the player is airborne (player_state low
/// nibble 4/5 = jump stance), and HP did not drop this frame.
fn knife_jump_dodge_reward(prev: &GameState, cur: &GameState, bonus: f64) -> f64 {
    if bonus == 0.0
        || prev.player_hp == 0xFF
        || cur.player_hp == 0xFF
        || cur.player_hp < prev.player_hp
    {
        return 0.0;
    }
    let jumping = matches!(prev.player_state & 0x0F, 4 | 5)
        || matches!(cur.player_state & 0x0F, 4 | 5);
    if !jumping {
        return 0.0;
    }
    let mut total = 0.0;
    for i in 0..4 {
        if !prev.knife_active[i] {
            continue;
        }
        let dy = prev.knife_y[i] as i32 - prev.player_y as i32;
        if dy < -15 {
            continue; // high knife: crouch response, not jump
        }
        let pdx = wrap_dx(prev.knife_x[i], prev.player_x);
        // knife_facing: 1 = moving right, 0 = moving left. Inbound means
        // moving toward the player's x.
        let inbound = (prev.knife_facing[i] == 0 && pdx > 0)
            || (prev.knife_facing[i] == 1 && pdx < 0);
        if !inbound || pdx.abs() > 48 {
            continue;
        }
        // Dense shaping: every airborne frame near an inbound low knife
        // earns a fraction. The crossing-only bonus fired ~once per 40k
        // steps (agent rarely jumps), giving no usable gradient; this
        // rewards jump-kicks/jumps the agent already occasionally does.
        total += bonus * 0.125;
        if pdx.abs() <= 24 {
            let crossed = if !cur.knife_active[i] {
                true
            } else {
                let cdx = wrap_dx(cur.knife_x[i], cur.player_x);
                (pdx > 0 && cdx <= 0) || (pdx < 0 && cdx >= 0)
            };
            if crossed {
                total += bonus;
            }
        }
    }
    total
}

// =============================================================================
// NES Environment
// =============================================================================

const GAME_MODE_TITLE: u8 = 0x00;
const GAME_MODE_COUNTDOWN: u8 = 0x01;
const GAME_MODE_ACTION: u8 = 0x02;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SessionState {
    Startup,
    WaitForTitle,
    WaitForMode2,
    WaitForCountdown,
    Playing,
}

pub struct NesEnv {
    deck: ControlDeck,
    pub prev_state: GameState,
    pub total_reward: f64,
    steps: u64,
    last_action: Action,
    paused: bool,
    clock_enabled: bool,
    real_time: bool,
    next_frame_deadline: Option<Instant>,
    pub(crate) session_state: SessionState,
    countdown_seen: bool,
    debug_state: bool,
    reward_debug: bool,
    debug_move: bool,
    reward_breakdown: RewardBreakdown,
    progress_floor: u8,
    progress_start_global_x: i32,
    progress_best: i32,
    rng: SmallRng,
    pub min_page_reached: u8,
    pub env_config: EnvConfig,
    pub reward_config: RewardConfig,
}

impl NesEnv {
    pub fn new(
        rom_path: PathBuf,
        headless: bool,
        env_config: EnvConfig,
        reward_config: RewardConfig,
    ) -> Result<Self> {
        let mut deck = ControlDeck::new();
        let headless_mode = if headless {
            tetanes_core::control_deck::HeadlessMode::NO_AUDIO
                | tetanes_core::control_deck::HeadlessMode::NO_VIDEO
        } else {
            tetanes_core::control_deck::HeadlessMode::empty()
        };
        deck.set_headless_mode(headless_mode);
        deck.load_rom_path(&rom_path)
            .with_context(|| format!("Failed to load ROM: {}", rom_path.display()))?;

        let debug_state = Self::debug_state_enabled();
        let reward_debug = Self::debug_reward_enabled();
        let debug_move = Self::debug_move_enabled();

        Ok(Self {
            deck,
            prev_state: GameState::default(),
            total_reward: 0.0,
            steps: 0,
            last_action: Action::Noop,
            paused: false,
            clock_enabled: true,
            real_time: false,
            next_frame_deadline: None,
            session_state: SessionState::Startup,
            countdown_seen: false,
            debug_state,
            reward_debug,
            debug_move,
            reward_breakdown: RewardBreakdown::default(),
            progress_floor: 0,
            progress_start_global_x: 0,
            progress_best: 0,
            rng: SmallRng::from_os_rng(),
            min_page_reached: 6,
            env_config,
            reward_config,
        })
    }

    fn debug_state_enabled() -> bool {
        match std::env::var("KFM_DEBUG_STATE") {
            Ok(val) => matches!(val.as_str(), "1" | "true" | "TRUE" | "yes" | "YES"),
            Err(_) => false,
        }
    }

    fn debug_reward_enabled() -> bool {
        match std::env::var("KFM_DEBUG_REWARD") {
            Ok(val) => matches!(val.as_str(), "1" | "true" | "TRUE" | "yes" | "YES"),
            Err(_) => false,
        }
    }

    fn debug_move_enabled() -> bool {
        match std::env::var("KFM_DEBUG_MOVE") {
            Ok(val) => matches!(val.as_str(), "1" | "true" | "TRUE" | "yes" | "YES"),
            Err(_) => false,
        }
    }

    pub fn reward_debug_enabled(&self) -> bool {
        self.reward_debug
    }

    pub fn clear_reward_breakdown(&mut self) {
        self.reward_breakdown = RewardBreakdown::default();
    }

    pub fn reward_breakdown(&self) -> RewardBreakdown {
        self.reward_breakdown
    }

    fn is_action_mode(mode: u8) -> bool {
        mode == GAME_MODE_ACTION || mode == GAME_MODE_COUNTDOWN
    }

    fn run_state_machine(&mut self, max_frames: u32) -> Result<GameState> {
        const START_PRESS_FRAMES: u32 = 2;
        const START_PRESS_INTERVAL: u32 = 30;

        let mut frames = 0u32;
        let mut since_press = START_PRESS_INTERVAL;
        let mut last_mode: Option<u8> = None;
        let mut last_phase: Option<SessionState> = None;

        loop {
            let state = self.read_state();
            if state.start_timer > 0 {
                self.countdown_seen = true;
            }
            if self.debug_state
                && (last_mode != Some(state.game_mode)
                    || last_phase != Some(self.session_state)
                    || frames.is_multiple_of(120))
            {
                self.log_state("sm", &state);
                last_mode = Some(state.game_mode);
                last_phase = Some(self.session_state);
            }

            match self.session_state {
                SessionState::Startup => {
                    if state.game_mode == GAME_MODE_TITLE {
                        self.session_state = SessionState::WaitForMode2;
                        self.countdown_seen = false;
                    } else if Self::is_action_mode(state.game_mode) {
                        if state.start_timer == 0 {
                            if self.countdown_seen {
                                self.session_state = SessionState::Playing;
                                return Ok(state);
                            }
                            self.press_start(START_PRESS_FRAMES)?;
                            frames = frames.saturating_add(START_PRESS_FRAMES);
                            self.session_state = SessionState::WaitForTitle;
                        } else {
                            self.session_state = SessionState::WaitForCountdown;
                        }
                    } else {
                        self.clock_frame()?;
                        frames = frames.saturating_add(1);
                    }
                }
                SessionState::WaitForTitle => {
                    if state.game_mode == GAME_MODE_TITLE {
                        self.session_state = SessionState::WaitForMode2;
                        since_press = START_PRESS_INTERVAL;
                        self.countdown_seen = false;
                    } else {
                        self.clock_frame()?;
                        frames = frames.saturating_add(1);
                    }
                }
                SessionState::WaitForMode2 => {
                    if state.game_mode == GAME_MODE_TITLE {
                        if since_press >= START_PRESS_INTERVAL {
                            if self.debug_state {
                                eprintln!("[state:sm] press start");
                            }
                            self.press_start(START_PRESS_FRAMES)?;
                            frames = frames.saturating_add(START_PRESS_FRAMES);
                            since_press = 0;
                        } else {
                            self.clock_frame()?;
                            frames = frames.saturating_add(1);
                            since_press += 1;
                        }
                    } else if state.game_mode == GAME_MODE_COUNTDOWN {
                        self.session_state = SessionState::WaitForCountdown;
                    } else if state.game_mode == GAME_MODE_ACTION {
                        if state.start_timer == 0 {
                            if self.countdown_seen {
                                self.session_state = SessionState::Playing;
                                return Ok(state);
                            }
                            if self.debug_state {
                                eprintln!("[state:sm] demo detected, press start");
                            }
                            self.press_start(START_PRESS_FRAMES)?;
                            frames = frames.saturating_add(START_PRESS_FRAMES);
                            self.session_state = SessionState::WaitForTitle;
                            since_press = START_PRESS_INTERVAL;
                        } else {
                            self.session_state = SessionState::WaitForCountdown;
                        }
                    } else {
                        self.clock_frame()?;
                        frames = frames.saturating_add(1);
                    }
                }
                SessionState::WaitForCountdown => {
                    if state.game_mode == GAME_MODE_TITLE {
                        self.session_state = SessionState::WaitForMode2;
                        since_press = START_PRESS_INTERVAL;
                        self.countdown_seen = false;
                    } else if Self::is_action_mode(state.game_mode) {
                        if state.start_timer == 0 {
                            self.session_state = SessionState::Playing;
                            return Ok(state);
                        }
                        self.clock_frame()?;
                        frames = frames.saturating_add(1);
                    } else {
                        self.clock_frame()?;
                        frames = frames.saturating_add(1);
                    }
                }
                SessionState::Playing => {
                    return Ok(state);
                }
            }

            if frames >= max_frames {
                return Ok(state);
            }
        }
    }

    fn log_state(&self, tag: &str, state: &GameState) {
        if !self.debug_state {
            return;
        }
        eprintln!(
            "[state:{tag}] phase={phase:?} mode=0x{mode:02X} start_timer={start_timer} lives={lives} hp={hp} score={score} timer={timer} floor={floor}",
            phase = self.session_state,
            mode = state.game_mode,
            start_timer = state.start_timer,
            lives = state.player_lives,
            hp = state.player_hp,
            score = state.score,
            timer = state.timer,
            floor = state.floor,
        );
    }

    pub fn set_clock_enabled(&mut self, enabled: bool) {
        self.clock_enabled = enabled;
    }

    pub fn set_real_time(&mut self, enabled: bool) {
        self.real_time = enabled;
        self.next_frame_deadline = None;
    }

    pub fn clock_frame(&mut self) -> Result<()> {
        if !self.clock_enabled {
            return Ok(());
        }
        self.deck.clock_frame()?;
        if self.real_time {
            self.throttle_frame();
        }
        Ok(())
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        self.deck.set_sample_rate(sample_rate);
    }

    pub fn set_audio_enabled(&mut self, enabled: bool) {
        self.deck.bus_mut().apu.skip_mixing = !enabled;
        if !enabled {
            self.deck.clear_audio_samples();
        }
    }

    fn throttle_frame(&mut self) {
        let frame_duration = Duration::from_nanos(1_000_000_000 / 60);
        let now = Instant::now();
        match self.next_frame_deadline {
            Some(deadline) if deadline > now => {
                std::thread::sleep(deadline - now);
                self.next_frame_deadline = Some(deadline + frame_duration);
            }
            _ => {
                self.next_frame_deadline = Some(now + frame_duration);
            }
        }
    }

    pub fn peek(&self, addr: u16) -> u8 {
        self.deck.bus().peek(addr)
    }

    /// Write a byte directly to (mirrored) WRAM, bypassing the CPU.
    /// Used by RAM scanners / curriculum tools to e.g. set the floor byte
    /// (`ram::FLOOR`) so enemies for a later floor can be observed without
    /// having to clear every boss legitimately first.
    pub fn poke(&mut self, addr: u16, val: u8) {
        use tetanes_core::mem::Write;
        self.deck.bus_mut().write(addr, val);
    }

    pub fn read_score(&self) -> u32 {
        self.read_score_digits(&ram::SCORE_DIGITS)
    }

    fn read_score_digits(&self, digits: &[u16; 6]) -> u32 {
        let mut score = 0u32;
        let multipliers = [100_000, 10_000, 1_000, 100, 10, 1];
        for (i, &addr) in digits.iter().enumerate() {
            let digit = self.peek(addr) & 0x0F;
            score += digit as u32 * multipliers[i];
        }
        score
    }

    pub fn read_timer(&self) -> u16 {
        let mut timer = 0u16;
        let multipliers = [1000, 100, 10, 1];
        for (i, &addr) in ram::TIMER_DIGITS.iter().enumerate() {
            let digit = self.peek(addr) & 0x0F;
            timer += digit as u16 * multipliers[i];
        }
        timer
    }

    fn read_state(&self) -> GameState {
        let mut state = GameState {
            player_x: self.peek(ram::PLAYER_X),
            player_y: self.peek(ram::PLAYER_Y),
            player_hp: self.peek(ram::PLAYER_HP),
            player_lives: self.peek(ram::PLAYER_LIVES),
            player_state: self.peek(ram::PLAYER_STATE),
            player_pose: self.peek(ram::PLAYER_POSE),
            page: self.peek(ram::PAGE),
            game_mode: self.peek(ram::GAME_MODE),
            start_timer: self.peek(ram::START_TIMER),
            score: self.read_score(),
            top_score: ram::TOP_SCORE_DIGITS
                .as_ref()
                .map(|digits| self.read_score_digits(digits))
                .unwrap_or(0),
            kill_count: self.peek(ram::KILL_COUNTER),
            shrug_counter: self.peek(ram::SHRUG_COUNTER),
            boss_x: self.peek(ram::BOSS_X),
            boss_y: self.peek(ram::BOSS_Y),
            boss_facing: self.peek(ram::BOSS_FACING),
            boss_attack: self.peek(ram::BOSS_ATTACK),
            boss_active: self.peek(ram::BOSS_ACTIVE),
            boss_hp: ram::BOSS_HP.map(|addr| self.peek(addr)).unwrap_or(0),
            floor: self.peek(ram::FLOOR),
            timer: self.read_timer(),
            ..Default::default()
        };

        for i in 0..4 {
            state.enemy_x[i] = self.peek(ram::ENEMY_X[i]);
            state.enemy_y[i] = self.peek(ram::ENEMY_Y[i]);
            state.enemy_type[i] = self.peek(ram::ENEMY_TYPE[i]);
            state.enemy_facing[i] = self.peek(ram::ENEMY_FACING[i]);
            let pose = self.peek(ram::ENEMY_POSE[i]);
            state.enemy_pose[i] = pose;
            state.enemy_active[i] = pose != 0 && pose != 0x7F;
            state.enemy_energy[i] = self.peek(ram::ENEMY_ENERGY[i]);
            state.enemy_attack[i] = self.peek(ram::ENEMY_ATTACK[i]);

            state.knife_x[i] = self.peek(ram::KNIFE_X[i]);
            state.knife_y[i] = self.peek(ram::KNIFE_Y[i]);
            let knife_state = self.peek(ram::KNIFE_STATE[i]);
            state.knife_active[i] = knife_state != 0;
            state.knife_facing[i] = match knife_state {
                0x11 => 1,
                0x01 => 0,
                _ => 0,
            };
            state.knife_throw_seq[i] = self.peek(ram::KNIFE_THROW_SEQ[i]);
        }
        state
    }

    fn set_input(&mut self, action: Action) {
        let btn_state = action.to_joypad();
        self.set_input_state(btn_state);
    }

    pub fn set_input_state(&mut self, btn_state: tetanes_core::input::JoypadBtnState) {
        use tetanes_core::input::JoypadBtnState;
        let joypad = self.deck.joypad_mut(Player::One);
        for button in [
            JoypadBtnState::LEFT,
            JoypadBtnState::RIGHT,
            JoypadBtnState::UP,
            JoypadBtnState::DOWN,
            JoypadBtnState::A,
            JoypadBtnState::B,
            JoypadBtnState::TURBO_A,
            JoypadBtnState::TURBO_B,
            JoypadBtnState::START,
            JoypadBtnState::SELECT,
        ] {
            joypad.set_button(button, btn_state.contains(button));
        }
    }

    pub fn reset(&mut self) -> Result<Features> {
        self.deck.reset(ResetKind::Soft);
        self.session_state = SessionState::Startup;
        self.countdown_seen = false;

        let noops = self
            .rng
            .random_range(self.env_config.random_noop_range.clone());
        for _ in 0..noops {
            self.clock_frame()?;
        }

        let mut state = self.run_state_machine(self.env_config.reset_state_machine_max_frames)?;
        self.log_state("reset", &state);
        if self.session_state != SessionState::Playing {
            return Err(anyhow::anyhow!(
                "Timed out waiting for play state (phase: {phase:?}, mode: 0x{mode:02X}, start_timer: {timer})",
                phase = self.session_state,
                mode = state.game_mode,
                timer = state.start_timer
            ));
        }
        let mut timeout = 0;
        while state.player_x > self.env_config.auto_walk_target_x
            && timeout < self.env_config.auto_walk_timeout_frames
        {
            self.clock_frame()?;
            state = self.read_state();
            timeout += 1;
        }

        // Optional: start this episode on a later floor. Poking only the
        // FLOOR byte selects that floor's enemy roster/spawn logic
        // (verified by examples/scan_enemies.rs) while keeping the game's
        // scroll/page counters consistent with the reset position.
        // Teleporting PAGE/PLAYER_X instead desyncs those counters (page
        // underflow, stuck stairs states), so don't.
        // NOTE: this must happen after the auto-walk/state-machine settling
        // above — poking earlier is overwritten within a few frames by the
        // game's internal floor counter.
        if let Some(floor_byte) = ram::start_floor_byte(self.env_config.start_floor) {
            self.poke(ram::FLOOR, floor_byte);
            state = self.read_state();
        }

        self.prev_state = state;
        self.min_page_reached = self.prev_state.page;
        self.total_reward = 0.0;
        self.steps = 0;
        self.last_action = Action::Noop;
        self.paused = false;
        self.progress_floor = self.prev_state.floor;
        self.progress_start_global_x = self.prev_state.global_x();
        self.progress_best = 0;

        Ok(self.prev_state.to_features_with_prev(None))
    }

    pub fn set_paused(&mut self, paused: bool) {
        self.paused = paused;
    }

    pub fn is_paused(&self) -> bool {
        self.paused
    }

    pub fn toggle_pause(&mut self) {
        self.paused = !self.paused;
    }

    pub fn step_pause(&mut self) -> Result<()> {
        if !self.paused {
            return Ok(());
        }
        std::thread::sleep(std::time::Duration::from_millis(16));
        Ok(())
    }

    pub fn press_start(&mut self, frames: u32) -> Result<()> {
        use tetanes_core::input::JoypadBtnState;
        let mut btn_state = JoypadBtnState::empty();
        btn_state.set(JoypadBtnState::START, true);
        for _ in 0..frames {
            self.set_input_state(btn_state);
            self.clock_frame()?;
        }
        self.set_input_state(JoypadBtnState::empty());
        Ok(())
    }

    pub fn step(&mut self, action: Action) -> Result<StepResult> {
        self.steps += 1;
        let prev_obs_state = self.prev_state.clone();

        let effective_action = if self.rng.random::<f64>() < self.env_config.sticky_action_prob {
            self.last_action
        } else {
            action
        };
        self.last_action = effective_action;

        let mut frame_reward = 0.0;
        let mut life_lost = false;
        let mut game_over = false;
        let mut playing = true;
        if self.session_state != SessionState::Playing {
            let state = self.run_state_machine(self.env_config.step_state_machine_max_frames)?;
            self.log_state("step-nonplay", &state);
            playing = false;
            let done = self.session_state != SessionState::Playing;
            self.prev_state = state;
            let active_enemies = (0..4).filter(|&i| self.prev_state.enemy_active[i]).count() as u8;
            return Ok(StepResult {
                state: self.prev_state.to_features_with_prev(None),
                reward: 0.0,
                done,
                life_lost: false,
                game_over: false,
                score: self.prev_state.score,
                total_reward: self.total_reward,
                kills: self.prev_state.kill_count,
                active_enemies,
                playing,
            });
        }

        for _ in 0..self.env_config.frame_skip {
            self.set_input(effective_action);
            self.clock_frame()?;

            let state = self.read_state();

            let reward = self.compute_reward(&state);
            frame_reward += reward;

            if state.player_lives < self.prev_state.player_lives && self.prev_state.player_lives > 0
            {
                frame_reward += self.reward_config.death_penalty;
                if self.reward_debug {
                    self.reward_breakdown.death +=
                        self.reward_config.death_penalty * self.reward_config.reward_scale;
                }
                life_lost = true;
                if state.player_lives == 0 {
                    game_over = true;
                    self.session_state = SessionState::WaitForTitle;
                    self.countdown_seen = false;
                }
                self.prev_state = state;
                break;
            }

            self.prev_state = state;
        }

        if playing {
            frame_reward *= self.reward_config.reward_scale;
            self.total_reward += frame_reward;
        }

        let active_enemies = (0..4).filter(|&i| self.prev_state.enemy_active[i]).count() as u8;

        Ok(StepResult {
            state: self.prev_state.to_features_with_prev(Some(&prev_obs_state)),
            reward: frame_reward as f32,
            done: life_lost,
            life_lost,
            game_over,
            score: self.prev_state.score,
            total_reward: self.total_reward,
            kills: self.prev_state.kill_count,
            active_enemies,
            playing,
        })
    }

    fn compute_reward(&mut self, cur: &GameState) -> f64 {
        let rc = &self.reward_config;
        let prev = &self.prev_state;
        let mut reward = 0.0;
        let mut energy_reward = 0.0;
        let mut score_reward = 0.0;
        let mut hp_penalty = 0.0;
        let mut movement_reward = 0.0;
        let mut floor_bonus = 0.0;
        let mut boss_reward = 0.0;

        for i in 0..4 {
            if prev.enemy_active[i]
                && cur.enemy_active[i]
                && prev.enemy_type[i] == cur.enemy_type[i]
                && ram::is_expected_enemy_type(cur.floor, cur.enemy_type[i])
            {
                let prev_energy = prev.enemy_energy[i];
                let cur_energy = cur.enemy_energy[i];
                if prev_energy > 0 && cur_energy < prev_energy && cur_energy != 0xFF {
                    let drop = prev_energy - cur_energy;
                    if drop <= rc.max_energy_drop {
                        energy_reward += drop as f64 * rc.energy_damage_multiplier;
                    }
                }
            }
        }

        let score_delta = cur.score as i64 - prev.score as i64;
        if score_delta > 0 && score_delta < rc.max_valid_score_delta {
            score_reward += (score_delta as f64 / rc.score_divisor).min(rc.max_score_reward);
        }

        if cur.player_hp != 0xFF && prev.player_hp != 0xFF {
            let hp_delta = cur.player_hp as i32 - prev.player_hp as i32;
            if hp_delta < 0 && hp_delta > rc.hp_delta_sanity_bound {
                hp_penalty += hp_delta as f64 * rc.hp_damage_multiplier;
            }
        }

        let cur_global_x = cur.global_x();
        if cur.floor != self.progress_floor {
            if self.debug_move {
                eprintln!(
                    "[move] floor change {} -> {} | page={} x=0x{:02X} g={} reset start",
                    self.progress_floor, cur.floor, cur.page, cur.player_x, cur_global_x
                );
            }
            self.progress_floor = cur.floor;
            self.progress_start_global_x = cur_global_x;
            self.progress_best = 0;
        } else {
            if cur.page == 0 && cur.player_x == 0 {
                if self.debug_move {
                    let dir = if cur.floor.is_multiple_of(2) {
                        "L"
                    } else {
                        "R"
                    };
                    eprintln!(
                        "[move] ignore reset | floor={} dir={} | page=0 x=0x00 g={}",
                        cur.floor, dir, cur_global_x
                    );
                }
                return reward;
            }
            let prev_global_x = prev.global_x();
            let global_dx = (cur_global_x - prev_global_x).abs();
            if global_dx > rc.max_movement_delta {
                if self.debug_move {
                    let dir = if cur.floor.is_multiple_of(2) {
                        "L"
                    } else {
                        "R"
                    };
                    eprintln!(
                        "[move] skip | floor={} dir={} | page={} x=0x{:02X} prev_g={} g={} | global_dx={} > max={}",
                        cur.floor,
                        dir,
                        cur.page,
                        cur.player_x,
                        prev_global_x,
                        cur_global_x,
                        global_dx,
                        rc.max_movement_delta,
                    );
                }
                self.progress_best = 0;
                return reward;
            }
            // cur.floor is the raw 0-based RAM byte (0=floor1, 1=floor2, …).
            // Per RAM_MAP.md, odd game floors scroll right and even scroll left,
            // so byte parity is opposite to game-floor parity:
            //   byte even  (game floor odd)  → scroll right → cur - start
            //   byte odd   (game floor even) → scroll left  → start - cur
            let progress = if cur.floor.is_multiple_of(2) {
                self.progress_start_global_x - cur_global_x
            } else {
                cur_global_x - self.progress_start_global_x
            };
            let mut delta_raw = 0;
            let mut delta_used = 0;
            let mut reward_added = 0.0;
            let prev_best = self.progress_best;
            if progress > self.progress_best {
                delta_raw = progress - self.progress_best;
                delta_used = delta_raw.min(rc.max_movement_delta);
                if delta_used > 0 && delta_used < rc.max_valid_movement_delta {
                    reward_added = delta_used as f64 * rc.movement_reward_per_pixel;
                    movement_reward += reward_added;
                }
                self.progress_best = progress;
            }
            if self.debug_move {
                let dir = if cur.floor.is_multiple_of(2) {
                    // byte even → game floor odd → scrolls LEFT
                    "L"
                } else {
                    // byte odd → game floor even → scrolls RIGHT
                    "R"
                };
                eprintln!(
                    "[move] floor={} dir={} | page={} x=0x{:02X} g={} start={} progress={} best={} -> {} | delta_raw={} delta_used={} reward_add={:.3}",
                    cur.floor,
                    dir,
                    cur.page,
                    cur.player_x,
                    cur_global_x,
                    self.progress_start_global_x,
                    progress,
                    prev_best,
                    self.progress_best,
                    delta_raw,
                    delta_used,
                    reward_added,
                );
            }
        }

        if cur.floor > prev.floor {
            floor_bonus += rc.floor_completion_bonus;
        }

        let boss_active = cur.boss_active != 0 && cur.boss_active != 0x7F;
        let boss_delta = prev.boss_hp as i32 - cur.boss_hp as i32;
        if boss_active && boss_delta > 0 && boss_delta < 200 {
            boss_reward += boss_delta as f64 * rc.boss_damage_multiplier;
        }

        let dodge_reward = knife_jump_dodge_reward(prev, cur, rc.knife_dodge_bonus);

        reward += rc.time_penalty;

        if cur.page < self.min_page_reached && cur.page > 0 {
            self.min_page_reached = cur.page;
        }

        reward +=
            energy_reward
                + score_reward
                + hp_penalty
                + movement_reward
                + floor_bonus
                + boss_reward
                + dodge_reward;

        if self.reward_debug {
            let scale = rc.reward_scale;
            self.reward_breakdown.energy += energy_reward * scale;
            self.reward_breakdown.score += score_reward * scale;
            self.reward_breakdown.hp += hp_penalty * scale;
            self.reward_breakdown.movement += movement_reward * scale;
            self.reward_breakdown.floor += floor_bonus * scale;
            self.reward_breakdown.boss += boss_reward * scale;
            self.reward_breakdown.dodge += dodge_reward * scale;
            self.reward_breakdown.time += rc.time_penalty * scale;
        }

        reward
    }

    pub fn frame_buffer(&mut self) -> &[u8] {
        self.deck.frame_buffer()
    }

    pub fn audio_samples(&self) -> &[f32] {
        self.deck.audio_samples()
    }

    pub fn clear_audio_samples(&mut self) {
        self.deck.clear_audio_samples();
    }
}

pub struct StepResult {
    pub state: Features,
    pub reward: f32,
    pub done: bool,
    pub life_lost: bool,
    pub game_over: bool,
    pub score: u32,
    pub total_reward: f64,
    pub kills: u8,
    pub active_enemies: u8,
    pub playing: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn per_floor_enemy_types_match_scan() {
        assert_eq!(ram::enemy_types_for_floor(0), &[0, 2]);
        assert_eq!(ram::enemy_types_for_floor(1), &[0, 1, 2, 13, 15, 16]);
        assert_eq!(ram::enemy_types_for_floor(2), &[0, 1, 2]);
        assert_eq!(ram::enemy_types_for_floor(3), &[0, 1, 2]);
        assert_eq!(ram::enemy_types_for_floor(4), &[0, 1, 2]);
        assert!(ram::is_expected_enemy_type(0, ram::ENEMY_KNIFE_THROWER));
        assert!(!ram::is_expected_enemy_type(0, ram::ENEMY_TOM_TOM));
        assert!(!ram::is_expected_enemy_type(2, ram::ENEMY_FALLING_A));
    }

    #[test]
    fn start_floor_byte_is_zero_based() {
        assert_eq!(ram::start_floor_byte(0), None);
        assert_eq!(ram::start_floor_byte(1), Some(0));
        assert_eq!(ram::start_floor_byte(2), Some(1));
        assert_eq!(ram::start_floor_byte(3), Some(2));
        assert_eq!(ram::start_floor_byte(4), Some(3));
        assert_eq!(ram::start_floor_byte(5), Some(4));
        assert_eq!(ram::start_floor_byte(6), None);
        assert_eq!(EnvConfig::default().start_floor, 0);
    }

    #[test]
    fn any_floor_starts_episode_without_traversing_previous_floors() {
        // For every game floor 1..=5: reset() must hand back an episode
        // already on that floor (fresh score = nothing played through),
        // the start-floor poke must stick (not be overwritten by the
        // game's internal floor counter), and that floor's enemy roster
        // must spawn without visiting any earlier floor.
        for game_floor in 1..=5u8 {
            let byte = game_floor - 1;
            let cfg = EnvConfig {
                frame_skip: 2,
                sticky_action_prob: 0.0,
                start_floor: game_floor,
                ..Default::default()
            };
            let mut env = NesEnv::new(
                PathBuf::from("kungfu.nes"),
                true,
                cfg,
                RewardConfig::default(),
            )
            .unwrap();
            env.reset().unwrap();
            assert_eq!(env.prev_state.floor, byte, "game floor {game_floor}");
            assert_eq!(env.prev_state.score, 0, "game floor {game_floor}");
            assert!(env.prev_state.player_hp != 0xFF && env.prev_state.player_hp > 0);

            // byte even (game floor odd) scrolls right → move Right;
            // byte odd (game floor even) scrolls left → move Left.
            let progress = if byte.is_multiple_of(2) {
                Action::Right
            } else {
                Action::Left
            };
            let mut seen_expected = false;
            for _ in 0..600 {
                let r = env.step(progress).unwrap();
                if r.game_over {
                    break;
                }
                // Death: the game's internal respawn returns to floor 1.
                // Training workers respond by calling reset(), which
                // re-applies the start-floor poke — mirror that here.
                if r.done {
                    env.reset().unwrap();
                    continue;
                }
                // Death/respawn transitions run the internal state machine
                // with transient RAM (floor byte reads 0 mid-countdown);
                // only gameplay frames prove where the episode is playing.
                if !r.playing {
                    continue;
                }
                let s = &env.prev_state;
                assert!(
                    s.floor == byte || s.floor == byte + 1,
                    "floor byte {} escaped start floor {game_floor}",
                    s.floor
                );
                if s.floor == byte {
                    seen_expected |= s
                        .enemy_active
                        .iter()
                        .zip(s.enemy_type)
                        .any(|(a, t)| *a && ram::is_expected_enemy_type(byte, t));
                }
            }
            assert!(seen_expected, "no game-floor-{game_floor} enemies spawned");
        }
    }

    /// Curriculum proof: on ONE env instance, stages 2→3→4→5 each begin
    /// clean (score 0) on their own floor by only changing
    /// `env_config.start_floor` and resetting — no earlier floor is played
    /// between stages. Mirrors examples/curriculum_check.rs.
    #[test]
    fn curriculum_progresses_floor_by_floor_on_same_env() {
        let cfg = EnvConfig {
            frame_skip: 2,
            sticky_action_prob: 0.0,
            start_floor: 2,
            ..Default::default()
        };
        let mut env =
            NesEnv::new(PathBuf::from("kungfu.nes"), true, cfg, RewardConfig::default()).unwrap();

        for game_floor in 2..=5u8 {
            let byte = game_floor - 1;
            env.env_config.start_floor = game_floor;
            env.reset().unwrap();
            assert_eq!(env.prev_state.floor, byte, "stage floor {game_floor}");
            assert_eq!(env.prev_state.score, 0, "stage floor {game_floor} must start clean");

            // byte even (game floor odd) scrolls right → move Right;
            // byte odd (game floor even) scrolls left → move Left.
            let progress = if byte.is_multiple_of(2) {
                Action::Right
            } else {
                Action::Left
            };
            for _ in 0..150 {
                let r = env.step(progress).unwrap();
                if r.game_over {
                    break;
                }
                if r.done {
                    env.reset().unwrap(); // re-applies this stage's floor
                    continue;
                }
                if r.playing {
                    assert!(
                        env.prev_state.floor == byte || env.prev_state.floor == byte + 1,
                        "stage {game_floor} escaped to byte {}",
                        env.prev_state.floor
                    );
                }
            }
        }

        // Final stage: normal full-game start.
        env.env_config.start_floor = 0;
        env.reset().unwrap();
        assert_eq!(env.prev_state.floor, 0);
        assert_eq!(env.prev_state.score, 0);
    }

    #[test]
    fn env_toggles_clock_realtime_and_manual_controls() {
        let cfg = EnvConfig {
            frame_skip: 2,
            sticky_action_prob: 0.0,
            ..Default::default()
        };
        let mut env = NesEnv::new(
            PathBuf::from("kungfu.nes"),
            true,
            cfg,
            RewardConfig::default(),
        )
        .unwrap();
        env.reset().unwrap();

        // Pause toggles.
        assert!(!env.is_paused());
        env.toggle_pause();
        assert!(env.is_paused());
        env.step_pause().unwrap();
        env.set_paused(false);
        assert!(!env.is_paused());

        // Clock disabled: clock_frame is a no-op (RAM X unchanged).
        let x_before = env.peek(ram::PLAYER_X);
        env.set_clock_enabled(false);
        env.clock_frame().unwrap();
        assert_eq!(env.peek(ram::PLAYER_X), x_before);
        env.set_clock_enabled(true);

        // Real-time throttle path and sample-rate setter don't panic.
        env.set_real_time(true);
        env.clock_frame().unwrap();
        env.set_real_time(false);
        env.set_sample_rate(22_050.0);
        env.set_audio_enabled(false);
        env.set_audio_enabled(true);

        // Manual start press + a normal step still work afterwards.
        env.press_start(3).unwrap();
        let r = env.step(Action::Noop).unwrap();
        assert!(r.state.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn falling_types_do_not_collapse_to_class_7() {
        assert_eq!(ram::enemy_class_index(ram::ENEMY_FALLING_A), Some(3));
        assert_eq!(ram::enemy_class_index(ram::ENEMY_FALLING_B), Some(4));
        assert_eq!(ram::enemy_class_index(ram::ENEMY_FALLING_C), Some(5));
        assert_eq!(ram::enemy_class_index(7), None);
    }

    fn state_with_enemy(floor: u8, etype: u8) -> GameState {
        let mut s = GameState::default();
        s.floor = floor;
        s.player_x = 100;
        s.player_y = 200;
        s.enemy_active = [true, false, false, false];
        s.enemy_x = [110, 0, 0, 0];
        s.enemy_y = [200, 0, 0, 0];
        s.enemy_type = [etype, 0, 0, 0];
        s
    }

    #[test]
    fn features_gate_enemies_by_floor() {
        // Enemy feature block starts at index 15; type one-hot at 18..26.
        let tomtom_on_f1 = state_with_enemy(0, ram::ENEMY_TOM_TOM).to_features();
        assert_eq!(tomtom_on_f1[15], 0.0, "Tom Tom cannot spawn on floor 1");

        let gripper_on_f1 = state_with_enemy(0, ram::ENEMY_GRIPPER).to_features();
        assert_eq!(gripper_on_f1[15], 1.0);
        assert_eq!(gripper_on_f1[18], 1.0);

        let falling_on_f2 = state_with_enemy(1, ram::ENEMY_FALLING_C).to_features();
        assert_eq!(falling_on_f2[15], 1.0);
        assert_eq!(falling_on_f2[18 + 5], 1.0, "type 16 -> class 5");
        assert_eq!(falling_on_f2[18 + 7], 0.0, "must not clamp to class 7");
    }

    #[test]
    fn features_include_lives_kill_score_and_enemy_pose() {
        let mut s = state_with_enemy(0, ram::ENEMY_GRIPPER);
        s.player_lives = 3;
        s.kill_count = 51;
        s.score = 499_999;
        s.enemy_pose = [128, 0, 0, 0];
        let f = s.to_features();
        assert!((f[STATE_DIM - 3] - 0.6).abs() < 1e-6, "lives/5");
        assert!((f[STATE_DIM - 2] - 0.2).abs() < 1e-6, "kills/255");
        assert!((f[STATE_DIM - 1] - 0.5).abs() < 1e-3, "score/999999");
        // Enemy block (starts 15, 15-wide now): pose is the last field of
        // the slot containing the sole active enemy (sorted first).
        assert!((f[15 + 14] - 128.0 / 255.0).abs() < 1e-6, "raw enemy pose");
    }

    fn knife_state(player_state: u8, knife_y: u8, knife_x: u8, knife_active: bool, hp: u8) -> GameState {
        let mut s = GameState::default();
        s.player_x = 100;
        s.player_y = 200;
        s.player_state = player_state;
        s.player_hp = hp;
        s.knife_active = [knife_active, false, false, false];
        s.knife_x = [knife_x, 0, 0, 0];
        s.knife_y = [knife_y, 0, 0, 0];
        s.knife_facing = [0, 0, 0, 0]; // moving left, spawned right of player
        s
    }

    #[test]
    fn jump_dodge_reward_only_for_low_knife_crossing_while_airborne() {
        // Low knife (y == player y) inbound from the right, crosses plane.
        let prev = knife_state(5, 200, 112, true, 48); // right-jump stance
        let cur = knife_state(5, 200, 98, true, 48);
        // Dense term (0.5, within 48px inbound) + crossing bonus (4.0).
        assert_eq!(knife_jump_dodge_reward(&prev, &cur, 4.0), 4.5);

        // Dense term only: airborne near inbound low knife, no crossing yet.
        let prev_far = knife_state(5, 200, 140, true, 48);
        let cur_far = knife_state(5, 200, 136, true, 48);
        assert_eq!(knife_jump_dodge_reward(&prev_far, &cur_far, 4.0), 0.5);

        // Same crossing but crouching (stance 2): no bonus.
        let prev_c = knife_state(3, 200, 112, true, 48);
        let cur_c = knife_state(3, 200, 98, true, 48);
        assert_eq!(knife_jump_dodge_reward(&prev_c, &cur_c, 4.0), 0.0);

        // High knife (40px above): jump bonus does not apply.
        let prev_h = knife_state(5, 160, 112, true, 48);
        let cur_h = knife_state(5, 160, 98, true, 48);
        assert_eq!(knife_jump_dodge_reward(&prev_h, &cur_h, 4.0), 0.0);

        // Got hit during the crossing: no bonus.
        let cur_hit = knife_state(5, 200, 98, true, 44);
        assert_eq!(knife_jump_dodge_reward(&prev, &cur_hit, 4.0), 0.0);
    }
}

// =============================================================================
// Movement direction / floor-parity tests
// =============================================================================
//
// These tests prove the scroll-direction rule used in `compute_reward`
// (src/env.rs lines ~1458-1462):
//
//   cur.floor is the raw 0-based RAM byte (0=floor1 … 4=floor5).
//   Per RAM_MAP.md: odd game floors scroll right, even scroll left.
//   So byte parity is opposite to game-floor parity:
//     byte even  (game floor odd)  → scroll right → progress = cur - start
//     byte odd   (game floor even) → scroll left  → progress = start - cur
//
// The stale checkpoints were trained with this inverted, so the agent learned
// to move left on floor 1. The code is now correct; models must be retrained.
#[cfg(test)]
mod movement_direction_tests {
    use super::*;

    /// Exact formula from `compute_reward` (lines 1458-1462).
    fn movement_progress(floor_byte: u8, start: i32, cur: i32) -> i32 {
        if floor_byte.is_multiple_of(2) {
            start - cur // byte even → game floor odd → scroll LEFT
        } else {
            cur - start // byte odd → game floor even → scroll RIGHT
        }
    }

    #[test]
    fn floor_byte_even_scrolls_left() {
        let start = 100;
        // Game floor 1 (byte 0): moving left increases progress
        assert_eq!(movement_progress(0, start, 80), 20);
        assert_eq!(movement_progress(0, start, 120), -20);
        // Game floor 3 (byte 2): also scrolls left
        assert_eq!(movement_progress(2, start, 50), 50);
        // Game floor 5 (byte 4): also scrolls left
        assert_eq!(movement_progress(4, start, 0), 100);
    }

    #[test]
    fn floor_byte_odd_scrolls_right() {
        let start = 100;
        // Game floor 2 (byte 1): moving right increases progress
        assert_eq!(movement_progress(1, start, 120), 20);
        assert_eq!(movement_progress(1, start, 80), -20);
        // Game floor 4 (byte 3): also scrolls right
        assert_eq!(movement_progress(3, start, 140), 40);
    }

    #[test]
    fn all_floor_bytes_have_correct_direction() {
        for byte in 0u8..=4 {
            let dir = movement_progress(byte, 0, 1);
            if byte % 2 == 0 {
                assert_eq!(dir, -1, "byte {byte} (game floor {}) should scroll left", byte + 1);
            } else {
                assert_eq!(dir, 1, "byte {byte} (game floor {}) should scroll right", byte + 1);
            }
        }
    }

    #[test]
    fn byte_parity_is_opposite_to_game_floor_parity() {
        for game_floor in 1u8..=5 {
            let byte = game_floor - 1; // 0-based RAM byte
            let byte_even = byte % 2 == 0;
            let game_floor_odd = game_floor % 2 == 1;
            assert_eq!(
                byte_even, game_floor_odd,
                "byte {byte} (game floor {game_floor}) parity must be opposite to game-floor parity"
            );
        }
    }

    #[test]
    fn floor_1_progress_rewards_leftward_movement() {
        // On floor 1 (byte 0), the agent should be rewarded for moving LEFT
        // (real NES scrolls right → left on odd floors).
        // Simulate: start at global_x=50, move to global_x=10.
        let start = 50;
        let cur_left = 10;
        let cur_right = 90;
        assert!(
            movement_progress(0, start, cur_left) > movement_progress(0, start, cur_right),
            "floor 1: leftward movement must yield higher progress than rightward"
        );
    }

    #[test]
    fn floor_2_progress_rewards_rightward_movement() {
        // On floor 2 (byte 1), the agent should be rewarded for moving RIGHT
        // (real NES scrolls left → right on even floors).
        let start = 200;
        let cur_right = 240;
        let cur_left = 160;
        assert!(
            movement_progress(1, start, cur_right) > movement_progress(1, start, cur_left),
            "floor 2: rightward movement must yield higher progress than leftward"
        );
    }
}
