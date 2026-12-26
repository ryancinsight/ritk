//! Sato multi-scale line filter for curvilinear structure detection.
//!
//! # Mathematical Specification
//!
//! At each Gaussian scale σ the normalised Hessian `H_σ = σ² · H(I_σ)` is
//! computed, where `I_σ = G_σ ∗ I`. A [`LineMeasure`] turns its three eigenvalues
//! into the response, and the output is the **maximum** over all scales.
//!
//! Dark lines on a bright background are found by negating the eigenvalues.
//!
//! # References
//!
//! - Sato, Y. et al. (1997). 3D multi-scale line filter for segmentation and
//!   visualization of curvilinear structures in medical images. *CVRMed-MRCAS*,
//!   LNCS 1205:213–222.
//! - Sato, Y. et al. (1998). Three-dimensional multi-scale line filter for
//!   segmentation and visualization of curvilinear structures in medical images.
//!   *Medical Image Analysis* 2(2):143–168.

use super::hessian::symmetric_3x3_eigenvalues;
use super::{LineMeasure, VesselPolarity};
use crate::recursive_gaussian::compute_hessian_iir;
use ritk_image::tensor::Backend;
use ritk_image::Image;
use ritk_tensor_ops::{extract_vec, rebuild};

// ── Public types ──────────────────────────────────────────────────────────────

/// Configuration for the Sato line filter.
#[derive(Debug, Clone)]
pub struct SatoConfig {
    /// Gaussian scale values σ (physical units, e.g. mm) at which to evaluate
    /// the filter. The output is the per-voxel maximum over all scales.
    pub scales: Vec<f64>,
    /// How eigenvalues score. The default is the measure and constants of ITK.
    pub measure: LineMeasure,
    /// Vessel polarity: detect bright structures on a dark background
    /// or dark structures on a bright background.
    pub polarity: VesselPolarity,
}

impl Default for SatoConfig {
    fn default() -> Self {
        Self {
            scales: vec![1.0, 2.0, 4.0],
            measure: LineMeasure::default(),
            polarity: VesselPolarity::Bright,
        }
    }
}

/// Multi-scale Sato line filter.
///
/// Produces a line-probability map in `[0, ∞)` (not normalised to 1 because the
/// raw Hessian eigenvalue magnitudes carry scale information useful for
/// downstream thresholding).  The output has the same shape and spatial metadata
/// as the input image.
///
/// # Example
/// ```rust,ignore
/// let config = SatoConfig { scales: vec![1.0, 2.0], ..Default::default() };
/// let filter = SatoLineFilter::new(config);
/// let line_map = filter.apply(&image)?;
/// ```
#[derive(Debug, Clone)]
pub struct SatoLineFilter {
    /// Algorithm configuration.
    pub config: SatoConfig,
}

impl SatoLineFilter {
    /// Construct with explicit configuration.
    pub fn new(config: SatoConfig) -> Self {
        Self { config }
    }

    /// Apply the filter to a 3-D image.
    ///
    /// The input tensor must have `f32` element type.
    ///
    /// # Errors
    /// Returns an error if a parameter of the line measure is invalid or the image
    /// tensor cannot be converted to `f32`.
    pub fn apply<B: Backend>(&self, image: &Image<f32, B, 3>) -> anyhow::Result<Image<f32, B, 3>> {
        self.config.measure.validate()?;
        let (vals_vec, dims) = extract_vec(image)?;
        let vals = &vals_vec;

        let spacing = [image.spacing()[0], image.spacing()[1], image.spacing()[2]];

        let response = compute_sato_multiscale(vals, dims, spacing, &self.config);

        Ok(rebuild(response, dims, image))
    }

    /// Coeus-native sister of [`SatoLineFilter::apply`].
    ///
    /// Runs the identical multi-scale Sato line response (Hessian eigen-analysis
    /// via recursive-Gaussian derivatives) through the shared
    /// `compute_sato_multiscale` host core on the image's contiguous host
    /// buffer, so the result is bitwise-identical to the Coeus path. No
    /// tensor is constructed. Spatial metadata is preserved.
    ///
    /// # Errors
    /// Returns an error when a parameter of the line measure is invalid, the image
    /// tensor is not host-addressable/contiguous, or the rebuilt image fails shape validation.
    pub fn apply_native<B>(
        &self,
        image: &ritk_image::Image<f32, B, 3>,
        backend: &B,
    ) -> anyhow::Result<ritk_image::Image<f32, B, 3>>
    where
        B: coeus_core::ComputeBackend,
        B::DeviceBuffer<f32>: coeus_core::CpuAddressableStorage<f32>,
    {
        self.config.measure.validate()?;
        let spacing = [image.spacing()[0], image.spacing()[1], image.spacing()[2]];
        crate::native_support::map_flat_image(image, backend, |vals, dims| {
            compute_sato_multiscale(vals, dims, spacing, &self.config)
        })
    }
}

// ── Core computation ──────────────────────────────────────────────────────────

/// Compute per-voxel maximum Sato line response over all scales.
fn compute_sato_multiscale(
    data: &[f32],
    dims: [usize; 3],
    spacing: [f64; 3],
    config: &SatoConfig,
) -> Vec<f32> {
    let n = dims[0] * dims[1] * dims[2];
    let mut max_response = vec![0.0_f32; n];

    for &sigma in &config.scales {
        // Compute Hessian via second-order Deriche IIR recursion —
        // matching ITK HessianRecursiveGaussianImageFilter.
        let hessian = compute_hessian_iir(data, dims, spacing, sigma);

        // Per-voxel line response (scale-normalised by σ²).
        let sigma2 = (sigma * sigma) as f32;
        let hessian_ref = &hessian;
        moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(
            &mut max_response,
            4096,
            |chunk_idx, slice| {
                let start_idx = chunk_idx * 4096;
                for (offset, max_val) in slice.iter_mut().enumerate() {
                    let i = start_idx + offset;
                    let h = hessian_ref[i];
                    // Scale-normalise Hessian (σ² · H_σ convention).
                    let h_scaled = [
                        h[0] * sigma2,
                        h[1] * sigma2,
                        h[2] * sigma2,
                        h[3] * sigma2,
                        h[4] * sigma2,
                        h[5] * sigma2,
                    ];
                    let eigenvalues = symmetric_3x3_eigenvalues(h_scaled).map(|value| {
                        let value = f64::from(value);
                        match config.polarity {
                            VesselPolarity::Bright => value,
                            VesselPolarity::Dark => -value,
                        }
                    });
                    let v = config.measure.evaluate(eigenvalues) as f32;
                    if v > *max_val {
                        *max_val = v;
                    }
                }
            },
        );
    }

    max_response
}

// ── Tests ─────────────────────────────────────────────────────────────────────
#[cfg(test)]
#[path = "tests_sato.rs"]
mod tests;

#[cfg(test)]
mod tests_native {
    use super::{SatoConfig, SatoLineFilter};
    use crate::native_support::{assert_coeus_matches_coeus, make_native_image, native_vals};
    use coeus_core::SequentialBackend;

    #[test]
    fn matches_coeus() {
        let vals: Vec<f32> = (0..210).map(|i| ((i * 5) % 23) as f32).collect();
        assert_coeus_matches_coeus(
            vals,
            [5, 6, 7],
            |img| {
                SatoLineFilter::new(SatoConfig::default())
                    .apply(img)
                    .expect("coeus sato")
            },
            |img, backend| SatoLineFilter::new(SatoConfig::default()).apply_native(img, backend),
        );
    }

    #[test]
    fn oracle_constant_field_zero_response() {
        // The Hessian of a constant field is zero up to rounding of the recursion.
        let img = make_native_image(vec![9.0f32; 343], [7, 7, 7]);
        let out = SatoLineFilter::new(SatoConfig::default())
            .apply_native(&img, &SequentialBackend)
            .expect("native sato");
        for &v in &native_vals(&out) {
            assert!(v.abs() < 9.0 * 1e-7, "constant field: {v}");
        }
    }
}
