//! Binary morphological closing filter for 3-D images.
//!
//! # Mathematical Specification
//!
//! Binary closing with structuring element B:
//!
//!   C_B(f) = E_B(D_B(f))
//!
//! i.e. dilation followed by erosion with the same structuring element.
//!
//! # Properties
//!
//! - **Extensivity**: `C_B(f) ≥ f` — closing does not remove foreground voxels.
//! - **Hole filling**: removes dark cavities / holes smaller than B.
//! - **Idempotence**: `C_B(C_B(f)) = C_B(f)`.
//!
//! # ITK Parity
//!
//! Matches `itk::BinaryMorphologicalClosingImageFilter` with:
//! - `SetForegroundValue(foreground_value)` (default 1.0)
//! - `SetSafeBorder(true)` (the ITK default): the input is padded with `r`
//!   background voxels per side before the dilation and erosion and cropped
//!   afterwards, so objects touching the image border are closed exactly as
//!   in an unbounded background and the result is extensive (#1232)
//! - Flat cubic (box) structuring element of half-width r.
//!
//! # Complexity
//!
//! O(2 · N · (2r + 1)³): one dilation pass + one erosion pass.
//!
//! # References
//!
//! - Serra, J. (1982). *Image Analysis and Mathematical Morphology*. Academic Press.
//! - Soille, P. (2003). *Morphological Image Analysis*, 2nd ed. Springer.

use super::binary_dilate::dilate_binary_3d;
use super::binary_erode::erode_binary_3d;
use super::types::{Foreground, ForegroundValue};
use ritk_image::tensor::Backend;
use ritk_image::Image;
use ritk_tensor_ops::{extract_vec, rebuild};

// ── Core algorithm ────────────────────────────────────────────────────────────

/// Binary closing with ITK's `SafeBorder`: pad by `radius` background voxels
/// on every side, dilate, erode, crop back to `dims`.
///
/// Erosion of an output voxel only reads voxels within `radius` of it, all of
/// which lie inside the padded grid, so the result is the closing of the
/// object in an unbounded background: `X ⊆ closing(X)`.
pub(crate) fn closing_safe_border(
    data: &[f32],
    dims: [usize; 3],
    radius: usize,
    fg: impl Into<Foreground>,
) -> Vec<f32> {
    closing_core(data, dims, radius, fg.into())
}

/// Non-generic body of [`closing_safe_border`], compiled once for every
/// caller's foreground type.
fn closing_core(data: &[f32], dims: [usize; 3], radius: usize, fg: Foreground) -> Vec<f32> {
    let [nz, ny, nx] = dims;
    let padded_dims = dims.map(|n| n + 2 * radius);
    let [pz, py, px] = padded_dims;
    let mut padded = vec![0.0_f32; pz * py * px];
    for z in 0..nz {
        for y in 0..ny {
            let src = (z * ny + y) * nx;
            let dst = ((z + radius) * py + y + radius) * px + radius;
            padded[dst..dst + nx].copy_from_slice(&data[src..src + nx]);
        }
    }
    let dilated = dilate_binary_3d(&padded, padded_dims, radius, fg);
    let closed = erode_binary_3d(&dilated, padded_dims, radius, fg.output_predicate());
    let mut out = Vec::with_capacity(nz * ny * nx);
    for z in 0..nz {
        for y in 0..ny {
            let src = ((z + radius) * py + y + radius) * px + radius;
            out.extend_from_slice(&closed[src..src + nx]);
        }
    }
    out
}

// ── Filter struct ─────────────────────────────────────────────────────────────

/// Binary morphological closing filter for 3-D images.
///
/// Applies dilation then erosion with a flat cubic structuring element of
/// half-width `radius`, with ITK's safe border (see the module docs).
/// Removes dark holes / cavities smaller than the SE.
#[derive(Debug, Clone)]
pub struct BinaryMorphologicalClosing {
    /// Structuring element half-width in voxels.
    radius: usize,
    /// Foreground predicate. Default: `Exactly(1.0)` (ITK).
    foreground: Foreground,
}

impl BinaryMorphologicalClosing {
    /// Create a closing filter with `radius` and default `foreground_value = 1.0`.
    pub fn new(radius: usize) -> Self {
        Self {
            radius,
            foreground: Foreground::Exactly(ForegroundValue::ONE),
        }
    }

    /// Set the foreground predicate. An `f32` or [`ForegroundValue`] selects
    /// ITK `SetForegroundValue` equality; [`Foreground::Above`] a threshold.
    pub fn with_foreground(mut self, v: impl Into<Foreground>) -> Self {
        self.foreground = v.into();
        self
    }

    /// Apply binary closing to a 3-D image.
    ///
    /// Returns a new image with identical shape and spatial metadata.
    /// Output voxels are `foreground_value` (foreground) or `0.0` (background).
    pub fn apply<B: Backend>(&self, image: &Image<f32, B, 3>) -> anyhow::Result<Image<f32, B, 3>> {
        let (vals, dims) = extract_vec(image)?;

        // Closing = erode(dilate(f)) on a safe-border-padded grid.
        let result = closing_safe_border(&vals, dims, self.radius, self.foreground);

        Ok(rebuild(result, dims, image))
    }
    /// Coeus-native counterpart to the legacy application method.
    pub fn apply_native<B>(
        &self,
        image: &ritk_image::Image<f32, B, 3>,
        backend: &B,
    ) -> anyhow::Result<ritk_image::Image<f32, B, 3>>
    where
        B: coeus_core::ComputeBackend,
        B::DeviceBuffer<f32>: coeus_core::CpuAddressableStorage<f32>,
    {
        let (vals, dims) = ritk_tensor_ops::native::extract_image_vec(image)?;

        // Closing = erode(dilate(f)) on a safe-border-padded grid.
        let result = closing_safe_border(&vals, dims, self.radius, self.foreground);

        crate::native_support::rebuild_image(result, dims, image, backend)
    }
}

impl Default for BinaryMorphologicalClosing {
    fn default() -> Self {
        Self::new(1)
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
#[expect(clippy::identity_op, reason = "ratchet RITK-LINT-1")]
#[path = "tests_binary_closing.rs"]
mod tests_binary_closing;
