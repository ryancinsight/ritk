//! Error type for the elastix parameter-map surface.

use thiserror::Error;

/// Errors raised by parsing, planning, executing, or applying elastix
/// parameter maps.
#[derive(Error, Debug)]
pub enum ElastixError {
    /// The parameter text is not well-formed elastix syntax.
    #[error("elastix parameter parse error at line {line}: {message}")]
    Parse {
        /// 1-based line at which the error was detected.
        line: usize,
        /// What is malformed.
        message: String,
    },

    /// A recognized elastix parameter carries a value this surface
    /// cannot honour. The parameter is named rather than silently
    /// substituted.
    #[error("unsupported value {value:?} for elastix parameter {parameter:?}: {reason}")]
    UnsupportedValue {
        /// The parameter whose value is unsupported (e.g. `Transform`).
        parameter: String,
        /// The offending value (e.g. `SimilarityTransform`).
        value: String,
        /// Why ritk cannot honour it.
        reason: String,
    },

    /// A parameter names a capability ritk does not have (an unknown
    /// parameter name, or a known name with no ritk counterpart).
    #[error("unsupported elastix parameter {parameter:?}: {reason}")]
    UnsupportedParameter {
        /// The parameter name, exactly as written in the map.
        parameter: String,
        /// Why ritk cannot honour it.
        reason: String,
    },

    /// A parameter is present but malformed for its role (wrong arity,
    /// non-numeric where a number is required, inconsistent schedule).
    #[error("invalid elastix parameter {parameter:?}: {reason}")]
    InvalidParameter {
        /// The parameter name.
        parameter: String,
        /// What is wrong with it.
        reason: String,
    },

    /// The shared optimizer failed to evaluate the registration objective.
    #[error("QuasiNewtonLBFGS at resolution {level} failed: {source}")]
    Optimizer {
        /// Zero-based resolution.
        level: usize,
        /// Solver or objective failure.
        source: daedalus::wolfe::LbfgsError,
    },

    /// The classical engine rejected the run.
    #[error(transparent)]
    Classical(#[from] crate::classical::RegistrationError),

    /// A registration engine rejected the run.
    #[error(transparent)]
    Registration(#[from] crate::error::RegistrationError),
}

/// Result type for the elastix parameter-map surface.
pub type Result<T> = std::result::Result<T, ElastixError>;
