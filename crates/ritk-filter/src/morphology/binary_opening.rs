//! Binary morphological opening filter for 3-D images.
//!
//! # Mathematical Specification
//!
//! Binary opening with structuring element B:
//!
//!   O_B(f) = D_B(E_B(f))
//!
//! i.e. erosion followed by dilation with the same structuring element.
//!
//! # Properties
//!
//! - **Anti-extensivity**: `O_B(f) ≤ f` — opening does not add foreground voxels.
//! - **Spike removal**: removes bright blobs / protrusions smaller than B.
//! - **Idempotence**: `O_B(O_B(f)) = O_B(f)`.
//!
//! # ITK Parity
//!
//! Matches `itk::BinaryMorphologicalOpeningImageFilter` with:
//! - `SetForegroundValue(foreground_value)` (default 1.0)
//! - `SetBackgroundValue(0.0)`
//! - Erosion with out-of-image neighbours treated as foreground
//!   (`BinaryErodeImageFilter`'s default `BoundaryToForeground = true`), so
//!   objects touching the image border are not opened away from it
//! - Flat cubic (box) structuring element of half-width r.
//!
//! # Complexity
//!
//! O(2 · N · (2r + 1)³): one erosion pass + one dilation pass.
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

// ── Filter struct ─────────────────────────────────────────────────────────────

/// Binary morphological opening filter for 3-D images.
///
/// Applies erosion then dilation with a flat cubic structuring element of
/// half-width `radius`.  Removes small foreground protrusions / noise blobs
/// without significantly altering larger connected regions.
#[derive(Debug, Clone)]
pub struct BinaryMorphologicalOpening {
    /// Structuring element half-width in voxels.
    radius: usize,
    /// Foreground predicate. Default: `Exactly(1.0)` (ITK).
    foreground: Foreground,
}

impl BinaryMorphologicalOpening {
    /// Create an opening filter with `radius` and default `foreground_value = 1.0`.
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

    /// Apply binary opening to a 3-D image.
    ///
    /// Returns a new image with identical shape and spatial metadata.
    /// Output voxels are `foreground_value` (foreground) or `0.0` (background).
    pub fn apply<B: Backend>(&self, image: &Image<f32, B, 3>) -> anyhow::Result<Image<f32, B, 3>> {
        let (vals, dims) = extract_vec(image)?;

        // Opening = dilate(erode(f))
        let eroded = erode_binary_3d(&vals, dims, self.radius, self.foreground);
        let result = dilate_binary_3d(
            &eroded,
            dims,
            self.radius,
            self.foreground.output_predicate(),
        );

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

        // Opening = dilate(erode(f))
        let eroded = erode_binary_3d(&vals, dims, self.radius, self.foreground);
        let result = dilate_binary_3d(
            &eroded,
            dims,
            self.radius,
            self.foreground.output_predicate(),
        );

        crate::native_support::rebuild_image(result, dims, image, backend)
    }
}

impl Default for BinaryMorphologicalOpening {
    fn default() -> Self {
        Self::new(1)
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
#[expect(clippy::identity_op, reason = "ratchet RITK-LINT-1")]
#[path = "tests_binary_opening.rs"]
mod tests_binary_opening;
