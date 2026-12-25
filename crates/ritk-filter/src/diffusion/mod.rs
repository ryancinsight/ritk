pub mod coherence;
pub mod curvature;
pub mod curvature_flow;
pub mod gradient_anisotropic;
pub mod min_max_curvature_flow;
pub mod perona_malik;
pub mod srad;
mod stencil;

pub(crate) use stencil::{central_diff, clamp_at};

/// Explicit-Euler CFL stability limit for a 3-D second-order finite-difference
/// diffusion or curvature-flow stencil in physical spacing units:
/// `dt_max = 1 / (2 * sum_d (1 / h_d^2))`.
///
/// Clamps `time_step` down to `dt_max` when it exceeds the limit, preventing
/// checkerboard noise amplification on sub-millimetre grids (#1215).
///
/// Edge behavior:
/// - Non-positive or non-finite `time_step` returns `0.0`.
/// - Non-positive or non-finite spacing axes are ignored when forming the
///   stability sum; if no valid axis remains or the sum overflows, returns `0.0`.
/// - At exactly `dt == dt_max`, the Nyquist checkerboard mode `(-1)^(i+j+k)`
///   has amplification factor `-1` (neutrally stable, undamped oscillation).
///   Callers requiring strict high-frequency damping should pick `dt < dt_max`.
pub(crate) fn clamp_cfl_time_step(time_step: f64, spacing: [f64; 3]) -> f64 {
    if !time_step.is_finite() || time_step <= 0.0 {
        return 0.0;
    }
    let inv_sq_sum: f64 = spacing
        .iter()
        .filter(|&&h| h.is_finite() && h > 0.0)
        .map(|&h| {
            let inv = h.recip();
            inv * inv
        })
        .sum();
    if inv_sq_sum.is_finite() && inv_sq_sum > 0.0 {
        let dt_max = 0.5 / inv_sq_sum;
        time_step.min(dt_max)
    } else {
        0.0
    }
}

pub use coherence::{CoherenceConfig, CoherenceEnhancingDiffusionFilter};
pub use curvature::{CurvatureAnisotropicDiffusionFilter, CurvatureConfig};
pub use curvature_flow::{CurvatureFlowConfig, CurvatureFlowImageFilter};
pub use gradient_anisotropic::{GradientAnisotropicDiffusionFilter, GradientDiffusionConfig};
pub use min_max_curvature_flow::{
    BinaryMinMaxCurvatureFlowConfig, BinaryMinMaxCurvatureFlowImageFilter,
    MinMaxCurvatureFlowConfig, MinMaxCurvatureFlowImageFilter,
};
pub use perona_malik::{
    AnisotropicDiffusionFilter, ConductanceFunction, ConductanceKernel, DiffusionConfig,
    ExponentialConductance, QuadraticConductance,
};
pub use srad::{SpeckleReducingDiffusionFilter, SradConfig};
