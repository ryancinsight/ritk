//! Unsharp mask filter (ITK `UnsharpMaskImageFilter` / ImageJ "Unsharp Mask" parity).
//!
//! # Mathematical Specification
//!
//! Given input I and blurred image B = G_σ ∗ I (Gaussian convolution):
//!
//! ```text
//! mask(p)   = I(p) − B(p)
//! output(p) = I(p)                                          if |mask(p)| < τ
//! output(p) = I(p) + a · (|mask(p)| − τ) · sign(mask(p))    if |mask(p)| ≥ τ
//! ```
//!
//! where:
//! - σ is the spatial Gaussian standard deviation (per dimension, physical units)
//! - a (`amount`) is the sharpening strength in [0, ∞)
//! - τ (`threshold`) is the minimum absolute mask value required to trigger sharpening
//! - Output is optionally clamped to `[min(I), max(I)]` ([`ClampPolicy::ClampToInputRange`])
//!
//! # Equivalence to ITK
//!
//! ITK `UnsharpMaskImageFilter` uses the same formula with identical parameter
//! semantics:
//! - `Sigmas` ↔ `sigmas` (per-dimension σ; single value is broadcast)
//! - `Amount` ↔ `amount` (default 0.5)
//! - `Threshold` ↔ `threshold` (default 0.0)
//! - `Clamp` (default on) ↔ `clamp` (default [`ClampPolicy::NoClamp`])
//!
//! ITK's `Clamp` restricts the output to the range of the **output pixel
//! type** (`NumericTraits<OutputPixel>::NonpositiveMin()` … `max()` in
//! `UnsharpMaskingFunctor`), not to the input intensity range. For the `f32`
//! output used here that range is `±FLT_MAX`, so ITK's default clamp keeps the
//! edge overshoot and undershoot; [`ClampPolicy::NoClamp`] reproduces it (the
//! two differ only if `I + a·mask` overflows to `±∞`).
//! [`ClampPolicy::ClampToInputRange`] is an opt-in that removes the overshoot.
//!
//! # ImageJ "Unsharp Mask"
//!
//! ImageJ uses the special case τ = 0, a ∈ (0, 1], with Gaussian radius in pixels.
//! Equivalent: set `threshold = 0.0`, `sigmas` to the ImageJ radius (1 pixel = 1mm if
//! `use_image_spacing = false`), and `amount` to the ImageJ mask weight p where
//! `amount = p / (1 − p)` (ImageJ sharpens as `(I − p·B) / (1 − p)`), and use
//! [`ClampPolicy::ClampToInputRange`] to mimic its clipping.
//!
//! # Precision
//!
//! All arithmetic is performed in `f32` matching the `Image<f32, B,3>` storage type.
//! The intermediate Gaussian blur uses the recursive (Deriche) Gaussian
//! (`smoothing_recursive_gaussian`) — the smoother ITK/SimpleITK `UnsharpMask`
//! uses (`SmoothingRecursiveGaussian`), float-exact to it.
//!
//! # Complexity
//!
//! O(N) per dimension: the recursive Gaussian costs a constant number of
//! operations per voxel, independent of σ.
//!
//! # References
//!
//! - Crane, R. (1997). A simplified approach to image processing. Ch. 6: Unsharp Masking.
//! - Maini, R., & Aggarwal, H. (2010). A comprehensive review of image enhancement techniques.
//!   *Journal of Computing, 2*(3), 8–13.
//! - ITK Software Guide 4th Ed., §6.5.2 UnsharpMaskingImageFilter.

use crate::edge::GaussianSigma;
use crate::recursive_gaussian::smoothing_recursive_gaussian_vals;
use anyhow::Result;
use ritk_image::tensor::Backend;
use ritk_image::Image;
use ritk_tensor_ops::{extract_vec_infallible, rebuild};
use serde::{Deserialize, Serialize};

/// Whether to clamp the unsharp mask output to the input intensity range.
///
/// - `NoClamp` (default): output may exceed `[min(I), max(I)]`. This matches
///   ITK/SimpleITK `UnsharpMask` with its default `Clamp = on`, which for an
///   `f32` output only clamps to `±FLT_MAX`.
/// - `ClampToInputRange`: output is restricted to `[min(I), max(I)]`
///   (ImageJ-style opt-in; not an ITK mode).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ClampPolicy {
    /// Do not clamp; sharpening can produce values outside the input range.
    #[default]
    NoClamp,
    /// Clamp output to `[min(I), max(I)]`.
    ClampToInputRange,
}

/// Unsharp mask sharpening filter for 3-D volumes.
///
/// Sharpens edges and fine detail by adding back a scaled, thresholded version
/// of the high-frequency component `I − G_σ∗I` to the original image.
///
/// # Default parameters
/// - `sigmas = [1.0]` — isotropic σ = 1.0 physical unit (mm)
/// - `amount = 0.5` — ITK default sharpening strength
/// - `threshold = 0.0` — no minimum edge contrast requirement
/// - `clamp = NoClamp` — ITK/SimpleITK default result for `f32` output
///   (ITK's `Clamp = on` clamps to the output-type range `±FLT_MAX`)
///
/// # Invariants
/// - `amount = 0` ⟹ output identical to input (no sharpening applied)
/// - uniform input ⟹ output identical to input (mask = 0 everywhere)
/// - `threshold > max(|mask|)` ⟹ output identical to input
/// - `clamp = ClampToInputRange` ⟹ `output(p) ∈ [min(I), max(I)]` for all p
pub struct UnsharpMaskFilter {
    /// Per-dimension Gaussian sigma in physical units (mm).
    /// A single-element `Vec` is broadcast to all dimensions.
    pub sigmas: Vec<GaussianSigma>,
    /// Sharpening strength. Typical range [0.0, 5.0]. ITK default: 0.5.
    pub amount: f64,
    /// Minimum absolute mask value to trigger sharpening. ITK default: 0.0.
    pub threshold: f64,
    /// Clamp policy for the output. Default: `NoClamp` (ITK-equivalent for
    /// `f32` output; see [`ClampPolicy`]).
    pub clamp: ClampPolicy,
}

impl Default for UnsharpMaskFilter {
    fn default() -> Self {
        Self {
            sigmas: vec![GaussianSigma::new_unchecked(1.0)],
            amount: 0.5,
            threshold: 0.0,
            clamp: ClampPolicy::NoClamp,
        }
    }
}

impl UnsharpMaskFilter {
    /// Construct an unsharp mask filter.
    ///
    /// # Arguments
    /// * `sigmas`    — per-dimension Gaussian sigma in physical units; broadcast if length 1.
    /// * `amount`    — sharpening strength (ITK default 0.5).
    /// * `threshold` — minimum |mask| to trigger sharpening (ITK default 0.0).
    /// * `clamp`     — output clamp policy; `NoClamp` reproduces ITK's default,
    ///   `ClampToInputRange` clips to `[min(I), max(I)]`.
    pub fn new(
        sigmas: Vec<GaussianSigma>,
        amount: f64,
        threshold: f64,
        clamp: ClampPolicy,
    ) -> Self {
        Self {
            sigmas,
            amount,
            threshold,
            clamp,
        }
    }

    /// Builder-style setter for the clamp policy.
    pub fn with_clamp(mut self, clamp: ClampPolicy) -> Self {
        self.clamp = clamp;
        self
    }

    /// Apply the unsharp mask filter to a 3-D image.
    ///
    /// # Algorithm
    /// 1. Compute `B = SmoothingRecursiveGaussian(σ) · I`.
    /// 2. Compute per-voxel mask `m = I − B`.
    /// 3. Apply `output(p) = I(p) + amount · max(0, |m(p)| − threshold) · sign(m(p))`.
    /// 4. If `clamp = ClampToInputRange`, restrict each output voxel to `[min(I), max(I)]`.
    ///
    /// # Errors
    /// Returns `Err` if tensor data cannot be extracted as `f32`.
    pub fn apply<B: Backend>(&self, image: &Image<f32, B, 3>) -> Result<Image<f32, B, 3>> {
        let (input, dims) = extract_vec_infallible(image);
        let sp = image.spacing();
        let output = self.unsharp_mask_flat(&input, dims, [sp[0], sp[1], sp[2]]);
        Ok(rebuild(output, dims, image))
    }

    /// Coeus-native sister of [`UnsharpMaskFilter::apply`].
    ///
    /// Runs the identical recursive-Gaussian unsharp-mask formula via the shared
    /// `unsharp_mask_flat` host core on the image's
    /// contiguous host buffer, so the result is bitwise-identical to the Coeus
    /// path. No Coeus tensor is constructed. Spatial metadata is preserved.
    ///
    /// # Errors
    /// Returns an error when the image tensor is not host-addressable/contiguous
    /// or the rebuilt image fails shape validation.
    pub fn apply_native<B>(
        &self,
        image: &ritk_image::Image<f32, B, 3>,
        backend: &B,
    ) -> Result<ritk_image::Image<f32, B, 3>>
    where
        B: coeus_core::ComputeBackend,
        B::DeviceBuffer<f32>: coeus_core::CpuAddressableStorage<f32>,
    {
        let sp = image.spacing();
        let spacing = [sp[0], sp[1], sp[2]];
        crate::native_support::map_flat_image(image, backend, |vals, dims| {
            self.unsharp_mask_flat(vals, dims, spacing)
        })
    }

    /// Substrate-agnostic host core: recursive-Gaussian blur, thresholded
    /// mask-add, and optional input-range clamp on a flat z-major buffer. Single
    /// source of truth for the Coeus [`apply`](Self::apply) and Coeus-native
    /// [`apply_native`](Self::apply_native) paths.
    fn unsharp_mask_flat(&self, input: &[f32], dims: [usize; 3], spacing: [f64; 3]) -> Vec<f32> {
        let n = input.len();

        // Blur via the recursive (Deriche) Gaussian — the smoother ITK/SimpleITK
        // `UnsharpMask` uses (`SmoothingRecursiveGaussian`), not the discrete
        // Gaussian. Per-dimension physical sigma, broadcast from the last entry.
        let sigmas: Vec<f64> = self.sigmas.iter().map(|s| s.get()).collect();
        let blurred = smoothing_recursive_gaussian_vals(input.to_vec(), dims, spacing, &sigmas);

        let amount = self.amount as f32;
        let threshold = self.threshold as f32;

        // Derive input intensity range for optional clamping.
        let (v_min, v_max) = match self.clamp {
            ClampPolicy::ClampToInputRange => {
                let (mn, mx) = moirai::fold_reduce_with::<moirai::Adaptive, _, _, _, _>(
                    n,
                    || (f32::INFINITY, f32::NEG_INFINITY),
                    |(mn, mx), i| {
                        let v = input[i];
                        if v.is_finite() {
                            (mn.min(v), mx.max(v))
                        } else {
                            (mn, mx)
                        }
                    },
                    |(a_mn, a_mx), (b_mn, b_mx)| (a_mn.min(b_mn), a_mx.max(b_mx)),
                );
                (mn, mx)
            }
            ClampPolicy::NoClamp => (f32::NEG_INFINITY, f32::INFINITY),
        };

        // Apply unsharp mask formula.
        //
        // For each voxel p:
        //   mask = I(p) − B(p)
        //   |mask| < threshold  → output = I(p)
        //   |mask| ≥ threshold  → output = I(p) + amount · (|mask| − threshold) · sign(mask)
        //
        // Then clamp to [v_min, v_max] if requested.
        let blurred_ref = &blurred;
        moirai::map_collect_index_with::<moirai::Adaptive, _, _>(n, |i| {
            let inp = input[i];
            let mask = inp - blurred_ref[i];
            let abs_mask = mask.abs();
            let sharpened = if abs_mask < threshold {
                inp
            } else {
                inp + amount * (abs_mask - threshold) * mask.signum()
            };
            sharpened.clamp(v_min, v_max)
        })
    }
}

#[cfg(test)]
#[path = "tests_unsharp_mask.rs"]
mod tests;

#[cfg(test)]
mod tests_native {
    use super::{ClampPolicy, GaussianSigma, UnsharpMaskFilter};
    use crate::native_support::{assert_coeus_matches_coeus, make_native_image, native_vals};
    use coeus_core::SequentialBackend;

    fn filter() -> UnsharpMaskFilter {
        UnsharpMaskFilter::new(
            vec![GaussianSigma::new_unchecked(1.0)],
            1.5,
            0.0,
            ClampPolicy::NoClamp,
        )
    }

    #[test]
    fn matches_coeus() {
        let vals: Vec<f32> = (0..60).map(|i| ((i * 3) % 11) as f32).collect();
        assert_coeus_matches_coeus(
            vals,
            [3, 4, 5],
            |img| filter().apply(img).expect("coeus unsharp mask"),
            |img, backend| filter().apply_native(img, backend),
        );
    }

    #[test]
    fn oracle_uniform_input_unchanged() {
        // Blur of a uniform field is the field itself → mask = 0 everywhere →
        // output == input (no sharpening), independent of `amount`.
        let img = make_native_image(vec![9.0f32; 27], [3, 3, 3]);
        let out = filter()
            .apply_native(&img, &SequentialBackend)
            .expect("native unsharp mask");
        for &v in &native_vals(&out) {
            assert!(
                (v - 9.0).abs() < 1e-4,
                "uniform input must be preserved, got {v}"
            );
        }
    }
}
