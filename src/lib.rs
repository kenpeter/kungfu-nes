/// 99 original + enemy pose (4) + lives/kill/score (3) = 106. All documented
/// RAM fields in `RAM_MAP.md` are now represented in the observation.
pub const STATE_DIM: usize = 106;
pub type Features = [f32; STATE_DIM];

pub mod audio;
pub mod env;
pub mod ppo;

pub use ppo::{play_ppo, train_ppo, PlayPpoArgs, PpoAgent, PpoArgs, PpoConfig};
pub use env::{
    Action, EnvConfig, GameState, NesEnv, RewardBreakdown, RewardConfig, StepResult, ram,
};

