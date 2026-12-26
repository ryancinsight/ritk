//! Threshold Level Set segmentation for 3-D medical images.
//!
//! Evolves a level set function with a speed function driven by intensity
//! thresholds: the contour expands where the image intensity is within
//! [lower_threshold, upper_threshold] and contracts elsewhere.
//!
//! PDE: d_phi/dt = |grad_phi| * (w_c * kappa - w_p * T(I))
//!   where T(I) = +1 if lower <= I <= upper, else -1.
//!
//! Reference: Whitaker, R.T. (1998). "A Level-Set Approach to 3D
//! Reconstruction from Range Data." IJCV.

use super::helpers::{self, Grid, Schedule, Weights};
use ritk_image::tensor::{Backend, Tensor};
use ritk_image::Image;
use ritk_tensor_ops::extract_vec;
/// Threshold Level Set segmentation parameters.
///
/// The contour expands where image intensity lies within
/// `[lower_threshold, upper_threshold]` and contracts elsewhere.
///
/// # PDE
///
/// d_phi/dt = |grad_phi| * (curvature_weight * kappa - propagation_weight * T(I(x)))
///
/// where:
/// - kappa = mean curvature = div(grad_phi / |grad_phi|)
/// - T(I) = +1.0 if lower_threshold <= I <= upper_threshold, else -1.0
///
/// With propagation_weight > 0 and T = +1 (inside threshold range),
/// the term -propagation_weight * T is negative, so phi decreases
/// and the contour (phi < 0 region) expands.
///
/// # Convergence
///
/// Iteration terminates when max |dphi| / dt < tolerance, or
/// iteration == max_iterations.
#[derive(Debug, Clone)]
pub struct ThresholdLevelSet {
    /// Lower bound of the intensity threshold range.
    pub lower_threshold: f64,
    /// Upper bound of the intensity threshold range.
    pub upper_threshold: f64,
    /// Weight on the propagation (balloon) term. Positive expands inside range.
    pub propagation_weight: f64,
    /// Weight on the curvature regularisation term.
    pub curvature_weight: f64,
    /// Time step of one iteration. A step too long for the voxel spacing is taken
    /// as several shorter ones.
    pub dt: f64,
    /// Maximum number of PDE iterations.
    pub max_iterations: usize,
    /// Convergence tolerance on max |dphi|/dt.
    pub tolerance: f64,
}

impl ThresholdLevelSet {
    /// Construct with the given intensity threshold range and default PDE parameters.
    ///
    /// | Parameter            | Default |
    /// |----------------------|---------|
    /// | `propagation_weight` | 1.0     |
    /// | `curvature_weight`   | 0.2     |
    /// | `dt`                 | 0.05    |
    /// | `max_iterations`     | 200     |
    /// | `tolerance`          | 1e-3    |
    pub fn new(lower: f64, upper: f64) -> Self {
        Self {
            lower_threshold: lower,
            upper_threshold: upper,
            propagation_weight: 1.0,
            curvature_weight: 0.2,
            dt: 0.05,
            max_iterations: 200,
            tolerance: 1e-3,
        }
    }

    /// Apply threshold level set segmentation to a 3-D image.
    ///
    /// # Arguments
    /// - `image`: input scalar 3-D image.
    /// - `initial_phi`: initial level set function (same shape as `image`).
    ///   phi < 0 inside the initial contour, phi > 0 outside.
    ///
    /// # Returns
    /// Binary mask image: 1.0 where phi < 0 (inside), 0.0 elsewhere.
    /// Metadata (origin, spacing, direction) is preserved from `image`.
    ///
    /// # Errors
    /// Returns `Err` if shapes mismatch or tensor data cannot be read as f32.
    pub fn apply<B: Backend>(
        &self,
        image: &Image<f32, B, 3>,
        initial_phi: &Image<f32, B, 3>,
    ) -> anyhow::Result<Image<f32, B, 3>> {
        let grid = helpers::checked_grid(image.shape(), initial_phi.shape(), image.spacing())?;
        let (values, _) = extract_vec(image)?;
        let (phi, _) = extract_vec(initial_phi)?;
        let mask = self.segment(&values, &phi, grid)?;
        let tensor = Tensor::<f32, B>::from_slice_on(grid.dims, &mask, &B::default())?;
        Image::new_like(tensor, image)
    }

    /// Apply threshold level set segmentation to Coeus-native images.
    ///
    /// # Errors
    ///
    /// Returns the same shape-validation errors as [`Self::apply`], plus an
    /// error when either tensor is not host-addressable/contiguous or the native
    /// output image cannot be constructed.
    pub fn apply_native<B>(
        &self,
        image: &ritk_image::Image<f32, B, 3>,
        initial_phi: &ritk_image::Image<f32, B, 3>,
        backend: &B,
    ) -> anyhow::Result<ritk_image::Image<f32, B, 3>>
    where
        B: coeus_core::ComputeBackend,
        B::DeviceBuffer<f32>: coeus_core::CpuAddressableStorage<f32>,
    {
        let grid = helpers::checked_grid(image.shape(), initial_phi.shape(), image.spacing())?;
        let mask = self.segment(image.data_slice()?, initial_phi.data_slice()?, grid)?;
        crate::native_output::from_values(image, mask, backend)
    }

    /// Evolve the level set over the raw samples and threshold it.
    fn segment(&self, image: &[f32], phi: &[f32], grid: Grid) -> anyhow::Result<Vec<f32>> {
        // Expand inside the range, contract outside it.
        let range = self.lower_threshold..=self.upper_threshold;
        let speed: Vec<f64> = helpers::widen(image)
            .iter()
            .map(|value| if range.contains(value) { -1.0 } else { 1.0 })
            .collect();
        let phi = helpers::speed_driven::<helpers::MaxAbsRate>(
            helpers::widen(phi),
            grid,
            Schedule {
                time_step: self.dt,
                max_iterations: self.max_iterations,
                tolerance: self.tolerance,
            },
            Weights {
                propagation: self.propagation_weight,
                curvature: self.curvature_weight,
                advection: 0.0,
            },
            &speed,
        )?;
        Ok(helpers::binary_mask(&phi))
    }
}

impl Default for ThresholdLevelSet {
    fn default() -> Self {
        Self::new(0.0, 255.0)
    }
}

#[cfg(test)]
#[path = "tests_threshold_level_set.rs"]
mod tests;
