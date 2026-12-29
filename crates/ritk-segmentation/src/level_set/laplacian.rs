//! Laplacian level set segmentation for 3-D medical images.
//!
//! # Mathematical Specification
//!
//! Segments structures where the image Laplacian is negative (local bright
//! maxima, thin bright structures).  The contour expands toward bright regions
//! driven by the normalised Laplacian speed function.
//!
//! ## Speed Function
//!
//! Let `I` be the Gaussian pre-smoothed input image.  The second-order
//! central-difference Laplacian per mm², with clamped boundaries, is:
//!
//! ```text
//! L(I)(x) = d2I/dz2 + d2I/dy2 + d2I/dx2
//! ```
//!
//! Normalised to bound values in `(-1, 1)`:
//!
//! ```text
//! F(x) = L(I)(x) / (1.0 + |L(I)(x)|)
//! ```
//!
//! ## PDE
//!
//! Forward-Euler level set evolution:
//!
//! ```text
//! dphi/dt = [w_p * F(x) + w_c * kappa] * |grad phi|
//! ```
//!
//! where:
//! - `kappa = div(grad phi / |grad phi|)` is mean curvature,
//! - `w_p` (`propagation_weight`) controls Laplacian-driven expansion/contraction,
//! - `w_c` (`curvature_weight`) regularises the contour via curvature flow.
//!
//! For a 3-D Gaussian blob `I(r) = exp(-r^2/(2*sigma^2))` the Laplacian at
//! the centre is `L = -3/sigma^2`, giving `F < 0`.  With default `w_p = 1.0`
//! the propagation term `w_p * F < 0`, so the speed is negative and the
//! contour expands toward bright maxima.
//!
//! ## Output
//!
//! Binary mask: `1.0` where `phi < 0`, `0.0` elsewhere.
//!
//! ## Convergence
//!
//! Stops when `max |delta phi| / dt < tolerance` or
//! `iterations >= max_iterations`.
//!
//! # References
//!
//! - Sethian, J. A. (1999). *Level Set Methods and Fast Marching Methods*.
//!   Cambridge University Press.

use super::helpers::{self, Grid, Schedule, Weights};
use ritk_filter::edge::GaussianSigma;
use ritk_image::tensor::{Backend, Tensor};
use ritk_image::Image;
use ritk_tensor_ops::extract_vec;

/// Laplacian level set segmentation.
///
/// Evolves an initial level set `phi` using a speed function derived from the
/// normalised image Laplacian.  Regions where `L(I) < 0` (local bright
/// maxima) produce negative propagation speed, driving the contour to expand
/// toward bright structures.
///
/// | Parameter            | Default |
/// |----------------------|---------|
/// | `propagation_weight` | 1.0     |
/// | `curvature_weight`   | 0.2     |
/// | `sigma`              | 1.0     |
/// | `dt`                 | 0.05    |
/// | `max_iterations`     | 200     |
/// | `tolerance`          | 1e-3    |
#[derive(Debug, Clone)]
pub struct LaplacianLevelSet {
    /// Weight `w_p` on the Laplacian propagation term.
    pub propagation_weight: f64,
    /// Weight `w_c` on the curvature regularisation term.
    pub curvature_weight: f64,
    /// Standard deviation for Gaussian pre-smoothing of the input image, in
    /// millimetres.
    pub sigma: GaussianSigma,
    /// Time step `dt` of one iteration. A step too long for the voxel spacing is
    /// taken as several shorter ones.
    pub dt: f64,
    /// Maximum number of PDE iterations.
    pub max_iterations: usize,
    /// Convergence tolerance on `max |delta phi| / dt`.
    pub tolerance: f64,
}

impl LaplacianLevelSet {
    /// Construct with default parameters.
    pub fn new() -> Self {
        Self {
            propagation_weight: 1.0,
            curvature_weight: 0.2,
            sigma: GaussianSigma::new_unchecked(1.0),
            dt: 0.05,
            max_iterations: 200,
            tolerance: 1e-3,
        }
    }

    /// Apply Laplacian level set segmentation to a 3-D image.
    ///
    /// # Errors
    ///
    /// Returns `Err` if shapes differ or data cannot be read as `f32`.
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

    /// Apply Laplacian level set segmentation to Coeus-native images.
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
        let image = helpers::widen(image);
        let smoothed = helpers::smooth_or_borrow(&image, grid, self.sigma.get());
        // L / (1 + |L|) maps the Laplacian into (−1, 1).
        let speed = helpers::map_stencils(&smoothed, grid, |stencil| {
            let laplacian = stencil.second().iter().sum::<f64>();
            laplacian / (1.0 + laplacian.abs())
        });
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

impl Default for LaplacianLevelSet {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
#[path = "tests_laplacian_level_set.rs"]
mod tests;
