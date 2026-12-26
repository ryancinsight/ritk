//! Thirion Demons deformable image registration.
//!
//! # Mathematical Specification
//!
//! Given fixed image F and moving image M, the Demons algorithm computes a
//! displacement field D : ℤ³ → ℝ³ that warps M toward F.
//!
//! **Optical-flow force at voxel p** (Thirion 1998):
//!
//!   f(p) = (F(p) − M_w(p)) · ∇F(p) / (|∇F(p)|² + (F(p) − M_w(p))²/K + ε)
//!
//! where:
//! - M_w(p) = M(p + D(p))  — current warp of M
//! - ∇F(p)               — gradient of the fixed image, per millimetre
//! - K                   — `max_step_length` squared times the mean squared spacing
//! - ε                   — numerical floor
//!
//! Each component of f is divided by its spacing to give a displacement in
//! voxels.
//!
//! **Per-iteration update:**
//! 1. Warp M with current D → M_w
//! 2. Compute forces f from (F, M_w, ∇F), none longer than √K / 2
//! 3. Optional fluid regularisation: smooth f with G_{σ_fluid}
//! 4. Accumulate: D ← D + f
//! 5. Diffusive regularisation: D ← G_{σ_diff} ∗ D
//! 6. Compute MSE = mean((F − warp(M, D))²) for convergence tracking
//!
//! # References
//! - Thirion, J.-P. (1998). Image matching as a diffusion process: an analogy
//!   with Maxwell's demons. *Medical Image Analysis* 2(3):243–260.

mod forces;
mod registration;

#[cfg(test)]
mod tests;

pub use registration::ThirionDemonsRegistration;

/// Re-export `thirion_forces_into` for zero-allocation loop variants.
pub(crate) use forces::thirion_forces_into;
