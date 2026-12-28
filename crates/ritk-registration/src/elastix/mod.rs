//! Elastix parameter-map surface (ritk #1859).
//!
//! Elastix registrations are driven by *parameter maps*: named text
//! parameters (`(Transform "AffineTransform")`, per-resolution
//! schedules, metric and optimizer selections) rather than code. This
//! module is ritk's counterpart to that contract.
//!
//! [`ParameterMap`] parses and serializes the elastix parameter-file
//! format with named-parameter fidelity: the model preserves every
//! entry in file order, including parameters ritk does not recognize.
//! Recognition is the vocabulary layer's job, never the parser's —
//! nothing is silently dropped.

mod controls;
mod lbfgs;
pub use lbfgs::{LbfgsLevel, LbfgsStop};
pub mod error;
pub mod execute;
pub mod parameter_map;
pub(crate) mod pyramid;
pub(crate) mod section;
pub mod transform_map;
pub mod transformix;
pub mod vocabulary;

pub use error::{ElastixError, Result};
pub use execute::{register, register_with_spacing, RegistrationOutcome, StageReport};
pub use parameter_map::{ParameterMap, ParameterValue};
pub use transform_map::TransformParameterMap;
pub use transformix::{transformix, transformix_points};
pub use vocabulary::{fidelity_report, Disposition, FidelityReport, ParameterAssessment};

#[cfg(test)]
#[path = "tests_execute.rs"]
mod tests_execute;
#[cfg(test)]
#[path = "tests_fidelity.rs"]
mod tests_fidelity;
#[cfg(test)]
#[path = "tests_parser.rs"]
mod tests_parser;
#[cfg(test)]
#[path = "tests_transformix.rs"]
mod tests_transformix;
