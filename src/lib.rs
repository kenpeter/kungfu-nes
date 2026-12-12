/// 99 original + enemy pose (4) + lives/kill/score (3) = 106. All documented
/// RAM fields in `RAM_MAP.md` are now represented in the observation.
pub const STATE_DIM: usize = 106;
pub type Features = [f32; STATE_DIM];

pub mod audio;
pub mod dqn;
pub mod env;
pub mod eval;
pub mod train_parallel;
pub mod ppo;

pub use ppo::{play_ppo, train_ppo, PlayPpoArgs, PpoAgent, PpoArgs, PpoConfig};
pub use dqn::{AgentConfig, BatchTensors, DqnAgent, DqnNet, ReplayBuffer, TrainMeta, Transition};
pub use env::{
    Action, EnvConfig, GameState, NesEnv, RewardBreakdown, RewardConfig, StepResult, ram,
};
pub use eval::{EvalStats, run_eval};
