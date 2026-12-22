//! Selective State Space (S6) Module
//!
//! Implements the core State Space Model from Mamba (Gu & Dao, 2023) adapted for
//! 3D volumetric medical image registration. The key innovation is input-dependent
//! parameters (Δ, B, C) that enable content-based selective propagation of information.
//!
//! # Architecture
//!
//! The continuous state space model is:
//!   h'(t) = Ah(t) + Bx(t)
//!   y(t)  = Ch(t)
//!
//! Discretized with input-dependent step size Δ:
//!   h_k = Āh_{k-1} + B̄x_k
//!   y_k = Ch_k
//!
//! where Ā = exp(ΔA) and B̄ = ΔB, matching Mamba’s selective scan.

pub mod config;
pub mod model;
/// Seeded construction retained for the 0.7 migration period.
/// Migrate to [`SelectiveStateSpace`] and [`SelectiveStateSpaceConfig`] before 0.8.
#[deprecated(
    since = "0.7.0",
    note = "Use state_space::SelectiveStateSpace before 0.8"
)]
pub mod native;
pub mod scan;

pub use config::{SelectiveStateSpaceConfig, StateSpaceParameters};
pub use model::SelectiveStateSpace;

#[cfg(test)]
mod scan_tests;
#[cfg(test)]
mod tests;
