//! Fulcrum Real2Sim Physics Compiler & Vectorized MuJoCo RL Engine.
//!
//! Compiles validated `SceneSpec` descriptions (reconstructed from images + asset retrieval)
//! into domain-randomized MuJoCo 3.17 worlds backed by a lockstep C++17 multi-threaded stepper.

pub mod c_abi;
pub mod error;
pub mod mesh_gen;
pub mod mjcf_builder;
pub mod physics_band;
pub mod reward;
pub mod schema;
pub mod vec_env;

pub use error::{Real2SimError, Result};
pub use mjcf_builder::{MujocoXmlCompiler, SceneCompiler};
pub use physics_band::{ObjectVariant, PhysicsSweepSampler, SceneVariant};
pub use reward::{
    CompositeReward, ContactForcePenalty, EnvStateView, FragileForcePenalty, JointTargetReward,
    ObjectToGoalReward, ReachBodyReward, RewardTerm, TermEval,
};
pub use schema::{
    ArticulationSpec, CameraSpec, GeomShape, GripperProbeSpec, Interval, JointKind, MaterialKind,
    ObjectSpec, OpticalMaterial, PhysicsBand, SceneSpec, SupportSpec,
};
pub use vec_env::{StepBatch, VecMeta, VecSimEnv};
