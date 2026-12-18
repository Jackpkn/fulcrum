use std::fmt;

/// Explicit error type for Real2Sim compilation, validation, and vectorized stepping.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Real2SimError {
    Validation(String),
    Compile(String),
    DimensionMismatch(String),
    Runtime(String),
    NonFiniteState(String),
}

impl fmt::Display for Real2SimError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Validation(m) => write!(f, "validation error: {m}"),
            Self::Compile(m) => write!(f, "mujoco compile error: {m}"),
            Self::DimensionMismatch(m) => write!(f, "dimension mismatch: {m}"),
            Self::Runtime(m) => write!(f, "runtime error: {m}"),
            Self::NonFiniteState(m) => write!(f, "non-finite simulation state: {m}"),
        }
    }
}

impl std::error::Error for Real2SimError {}

pub type Result<T> = std::result::Result<T, Real2SimError>;
