//! From an image force in millimetres to a displacement in voxels.

/// The constants that turn intensities and gradients into a Demons step on a
/// grid of any spacing.
///
/// Gradients are per millimetre, so the optical-flow step
///
/// ```text
/// u = d · ∇f / (|∇f|² + d²/K + ε)        d = fixed − warped moving
/// ```
///
/// is a displacement in millimetres along the physical gradient. The warp and
/// composition kernels read voxels, so component `a` is divided by the spacing
/// `h_a` before it is used (#1177). As in ITK, `K` is the step length squared
/// times the mean of `h_a²`. An axis with one voxel takes no part in that mean:
/// nothing moves along it, and the thickness of a single slice must not lengthen
/// the step within it.
///
/// Computing the gradient per voxel instead would also agree on units, but its
/// step is the shortest one in voxels, not in millimetres: on uneven voxels it
/// turns away from the gradient and depends on how the scan was sampled.
///
/// No step needs clamping. By the inequality of arithmetic and geometric means,
/// `|∇f|² + d²/K ≥ 2 |∇f| |d| / √K`, so `|u| ≤ √K / 2`. The symmetric step has
/// twice the numerator and is at most `√K`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct StepScale {
    /// `K`, in mm².
    pub(crate) length_sq: f32,
    /// `ε`, in (intensity / mm)². It only keeps flat regions finite.
    pub(crate) floor: f32,
    /// `1 / h_a` along z, y and x.
    pub(crate) voxels_per_mm: [f32; 3],
}

impl StepScale {
    /// `step_length` is in voxels, and `spacing` is `[z, y, x]` in mm.
    pub(crate) fn new(step_length: f32, dims: [usize; 3], spacing: [f64; 3]) -> Self {
        let squares = || {
            let axes = dims.iter().zip(spacing);
            axes.filter(|(extent, _)| **extent > 1).map(|(_, h)| h * h)
        };
        // On a single voxel every gradient is zero, and any scale will do.
        let mean_sq = match squares().count() {
            0 => 1.0,
            axes => squares().sum::<f64>() / axes as f64,
        };
        Self {
            length_sq: step_length * step_length * mean_sq as f32,
            floor: (1e-5 / mean_sq) as f32,
            voxels_per_mm: spacing.map(|h| h.recip() as f32),
        }
    }
}

#[cfg(test)]
mod tests;
