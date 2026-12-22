//! Binary erosion morphological operation.
//!
//! # Mathematical Specification
//!
//! Binary erosion with a box structuring element of half-width `radius` r:
//!
//! (M ⊖ B)(p) = 1  iff  ∀q ∈ N_r(p): M(q) = 1
//!
//! where N_r(p) is the set of voxels within Chebyshev distance r of p
//! (the axis-aligned hypercube of side 2r+1 centred at p).
//!
//! Out-of-bounds neighbours are treated as **foreground** (the structuring
//! element is clipped at the image boundary), matching ITK's
//! `BinaryErodeImageFilter` default (`BoundaryToForeground = true`): a foreground
//! voxel is not eroded merely for lying against the image edge, and a degenerate
//! `z = 1` (2-D promoted) volume erodes purely in-plane rather than vanishing.
//! This is the dual of dilation, whose out-of-bounds neighbours are background.
//!
//! Foreground is `v > 0.5` ([`Foreground::BINARY_MASK`]), the same predicate
//! as every other operation in this module; output is binary `{0, 1}`.
//!
//! # Complexity
//! O(n · (2r+1)^D) where n is the total voxel count.
//!
//! # Supported dimensionalities
//! D = 1, 2, 3.  For D outside this set the function panics with a clear message.

use ritk_core::image::Image;
use ritk_filter::morphology::binary_erode::erode_binary_3d_with_radii;
use ritk_filter::morphology::Foreground;
use ritk_image::tensor::{Backend, Tensor};
use ritk_tensor_ops::extract_vec_infallible;

/// Binary erosion with a box structuring element of half-width `radius` voxels.
///
/// For each voxel p, output\[p\] = 1.0 iff every voxel within the axis-aligned
/// hypercube of half-width `radius` centred at p is foreground (value > 0.5).
///
/// Out-of-bounds neighbours are treated as foreground (structuring element
/// clipped to the image), matching ITK's `BinaryErodeImageFilter`.
pub struct BinaryErosion {
    /// Half-width of the box structuring element in voxels.
    /// Radius 0 → structuring element = {p} → erosion is the identity.
    /// Radius 1 → 3^D neighbourhood.
    pub radius: usize,
}

impl BinaryErosion {
    /// Create a `BinaryErosion` with the given structuring-element radius.
    pub fn new(radius: usize) -> Self {
        Self { radius }
    }

    /// Apply erosion to a binary mask image.
    ///
    /// Supports D = 1, 2, 3. Panics for other dimensionalities.
    pub fn apply<B: Backend, const D: usize>(&self, mask: &Image<f32, B, D>) -> Image<f32, B, D> {
        let shape: [usize; D] = mask.shape();
        let device = B::default();
        let (flat_vals, _shape) = extract_vec_infallible(mask);
        let flat: &[f32] = &flat_vals;
        let output = erode(flat, &shape, self.radius);
        let tensor = Tensor::<f32, B>::from_slice_on(shape, &output, &device)
            .expect("invariant: segmentation output length matches shape");
        Image::new_like(tensor, mask)
            .expect("invariant: segmentation output tensor preserves the image rank")
    }

    /// Apply erosion to a Coeus-native binary mask image.
    ///
    /// # Errors
    ///
    /// Returns an error when the mask tensor is not host-addressable/contiguous
    /// or the native output image cannot be constructed.
    pub fn apply_native<B, const D: usize>(
        &self,
        mask: &ritk_image::Image<f32, B, D>,
        backend: &B,
    ) -> anyhow::Result<ritk_image::Image<f32, B, D>>
    where
        B: coeus_core::ComputeBackend,
        B::DeviceBuffer<f32>: coeus_core::CpuAddressableStorage<f32>,
    {
        ritk_image::Image::from_flat_like_on(
            erode(mask.data_slice()?, &mask.shape(), self.radius),
            mask,
            backend,
        )
    }
}

impl Default for BinaryErosion {
    fn default() -> Self {
        Self::new(1)
    }
}

impl<B: Backend, const D: usize> super::MorphologicalOperation<B, D> for BinaryErosion {
    fn apply(&self, mask: &Image<f32, B, D>) -> Image<f32, B, D> {
        self.apply(mask)
    }
}

// ── Core CPU-side erosion ─────────────────────────────────────────────────────

/// Apply binary erosion on a flat row-major array for shapes of rank 1, 2, or 3.
///
/// Delegates to `ritk_filter`'s single binary-erosion core with the
/// [`Foreground::BINARY_MASK`] predicate (`v > 0.5`) and out-of-image
/// neighbours as foreground (#1471).
///
/// # Panics
///
/// Panics when `shape` is not rank 1, 2, or 3, or when its product does not
/// match `flat.len()`.
pub fn erode(flat: &[f32], shape: &[usize], radius: usize) -> Vec<f32> {
    let (dims, radii) = super::promote(shape, radius, "BinaryErosion");
    erode_binary_3d_with_radii(flat, dims, radii, Foreground::BINARY_MASK, true)
}

#[cfg(test)]
mod tests;
