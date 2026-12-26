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
//! central-difference Laplacian with clamped boundaries is:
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

use super::helpers;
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
    /// Standard deviation for Gaussian pre-smoothing of the input image.
    pub sigma: GaussianSigma,
    /// Forward-Euler time step `dt`.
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
        let dims = helpers::checked_dims(image.shape(), initial_phi.shape())?;

        let device = B::default();
        let [nz, ny, nx] = dims;
        let n: usize = nz * ny * nx;

        let (img_vals, _) = extract_vec(image)?;
        let (phi_init, _) = extract_vec(initial_phi)?;
        let img_wide: Vec<f64> = img_vals.iter().map(|&v| v as f64).collect();
        let phi: Vec<f64> = phi_init.iter().map(|&v| v as f64).collect();

        // Optional Gaussian pre-smoothing of the input image (zero-copy when
        // sigma <= 0).
        let smoothed = helpers::smooth_or_borrow(&img_wide, dims, self.sigma.get());

        // L(I)[i] = d2I/dz2 + d2I/dy2 + d2I/dx2  (central diffs, clamped BC).
        // Parallelised over all elements using moirai.
        let laplacian = moirai::map_collect_index_with::<moirai::Adaptive, _, _>(n, |i| {
            let iz = i / (ny * nx);
            let rem = i % (ny * nx);
            let iy = rem / nx;
            let ix = rem % nx;
            let zz = iz as isize;
            let yy = iy as isize;
            let xx = ix as isize;

            let d2z = smoothed[helpers::idx_clamped(zz + 1, yy, xx, nz, ny, nx)]
                - 2.0 * smoothed[i]
                + smoothed[helpers::idx_clamped(zz - 1, yy, xx, nz, ny, nx)];
            let d2y = smoothed[helpers::idx_clamped(zz, yy + 1, xx, nz, ny, nx)]
                - 2.0 * smoothed[i]
                + smoothed[helpers::idx_clamped(zz, yy - 1, xx, nz, ny, nx)];
            let d2x = smoothed[helpers::idx_clamped(zz, yy, xx + 1, nz, ny, nx)]
                - 2.0 * smoothed[i]
                + smoothed[helpers::idx_clamped(zz, yy, xx - 1, nz, ny, nx)];

            d2z + d2y + d2x
        });

        // F[i] = L[i] / (1.0 + |L[i]|) maps L into (-1, +1).
        let speed_field: Vec<f64> = laplacian.iter().map(|&l| l / (1.0 + l.abs())).collect();

        let sp = image.spacing();
        let spacing = [sp[0], sp[1], sp[2]];
        let phi = helpers::evolve_to_convergence::<helpers::evolve::MaxAbsRate, _, _>(
            phi,
            dims,
            spacing,
            self.dt,
            self.max_iterations,
            self.tolerance,
            |_phi, _scratch| {},
            |idx, grad, scratch| {
                // dphi = dt * (w_c * kappa * |grad phi| + w_p * F(x) * |grad phi|_upwind)
                let prop_term = self.propagation_weight * speed_field[idx];
                let curv_term = self.curvature_weight * scratch.kappa[idx] * grad.central;
                self.dt * (curv_term + prop_term * grad.upwind_for_speed(-prop_term))
            },
        );

        let mask = helpers::binary_mask(&phi);
        let tensor = Tensor::<f32, B>::from_slice_on(dims, &mask, &device)?;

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
        let dims = helpers::checked_dims(image.shape(), initial_phi.shape())?;
        let [nz, ny, nx] = dims;
        let n: usize = nz * ny * nx;

        let img_vals = image.data_slice()?;
        let phi_init = initial_phi.data_slice()?;
        let img_wide: Vec<f64> = img_vals.iter().map(|&v| v as f64).collect();
        let phi: Vec<f64> = phi_init.iter().map(|&v| v as f64).collect();

        let smoothed = helpers::smooth_or_borrow(&img_wide, dims, self.sigma.get());

        let laplacian = moirai::map_collect_index_with::<moirai::Adaptive, _, _>(n, |i| {
            let iz = i / (ny * nx);
            let rem = i % (ny * nx);
            let iy = rem / nx;
            let ix = rem % nx;
            let zz = iz as isize;
            let yy = iy as isize;
            let xx = ix as isize;

            let d2z = smoothed[helpers::idx_clamped(zz + 1, yy, xx, nz, ny, nx)]
                - 2.0 * smoothed[i]
                + smoothed[helpers::idx_clamped(zz - 1, yy, xx, nz, ny, nx)];
            let d2y = smoothed[helpers::idx_clamped(zz, yy + 1, xx, nz, ny, nx)]
                - 2.0 * smoothed[i]
                + smoothed[helpers::idx_clamped(zz, yy - 1, xx, nz, ny, nx)];
            let d2x = smoothed[helpers::idx_clamped(zz, yy, xx + 1, nz, ny, nx)]
                - 2.0 * smoothed[i]
                + smoothed[helpers::idx_clamped(zz, yy, xx - 1, nz, ny, nx)];

            d2z + d2y + d2x
        });

        let speed_field: Vec<f64> = laplacian.iter().map(|&l| l / (1.0 + l.abs())).collect();

        let sp = image.spacing();
        let spacing = [sp[0], sp[1], sp[2]];
        let phi = helpers::evolve_to_convergence::<helpers::evolve::MaxAbsRate, _, _>(
            phi,
            dims,
            spacing,
            self.dt,
            self.max_iterations,
            self.tolerance,
            |_phi, _scratch| {},
            |idx, grad, scratch| {
                let prop_term = self.propagation_weight * speed_field[idx];
                let curv_term = self.curvature_weight * scratch.kappa[idx] * grad.central;
                self.dt * (curv_term + prop_term * grad.upwind_for_speed(-prop_term))
            },
        );

        crate::native_output::from_values(image, helpers::binary_mask(&phi), backend)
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
