//! Binary morphological closing: dilation followed by erosion.
//!
//! # Algorithm
//! Closing fills small holes (background regions) in a binary mask.
//!
//! Given a structuring element S (hypercube of side 2r+1):
//!   closing(I) = erode(dilate(I, S), S)
//!
//! # Complexity
//! O(n · (2r+1)^D) where n = total voxels, r = radius, D = image dimension.

use super::{BinaryDilation, BinaryErosion, MorphologicalOperation};
use ritk_image::tensor::{Backend, Tensor};
use ritk_image::Image;
use ritk_tensor_ops::extract_vec_infallible;

/// Binary morphological closing filter.
///
/// Applies dilation followed by erosion using a hypercube structuring element
/// of half-width `radius`. Fills small holes (background voids) without
/// significantly changing the overall foreground extent.
pub struct BinaryClosing {
    /// Half-width of the structuring element in voxels. Default 1.
    pub radius: usize,
}

impl BinaryClosing {
    /// Create a `BinaryClosing` filter with the given structuring element radius.
    pub fn new(radius: usize) -> Self {
        Self { radius }
    }
}

impl Default for BinaryClosing {
    fn default() -> Self {
        Self { radius: 1 }
    }
}

impl<B: Backend, const D: usize> MorphologicalOperation<B, D> for BinaryClosing {
    /// Apply closing (dilate then erode) to `mask`.
    ///
    /// # Arguments
    /// * `mask` – Binary mask image (0.0 = background, 1.0 = foreground).
    ///
    /// # Returns
    /// A new `Image<f32, B, D>` with holes filled, preserving spatial metadata.
    ///
    /// Uses ITK's default "safe border": the mask is padded with `radius`
    /// background voxels on every face before the dilate→erode, then cropped
    /// back. Without this, the trailing erosion treats out-of-bounds neighbours
    /// as foreground, leaving spurious foreground within `radius` of the volume
    /// border (closing is *not* border-invariant otherwise). This reproduces
    /// SimpleITK's `BinaryMorphologicalClosing` (`SafeBorder = true`).
    fn apply(&self, mask: &Image<f32, B, D>) -> Image<f32, B, D> {
        if self.radius == 0 {
            // Radius 0 is the identity on the binarised mask.
            return BinaryErosion::new(0).apply(mask);
        }
        let padded = pad_background(mask, self.radius);
        let dilated = BinaryDilation::new(self.radius).apply(&padded);
        let eroded = BinaryErosion::new(self.radius).apply(&dilated);
        crop_border(&eroded, self.radius, mask)
    }
}

/// Row-major strides for a shape.
fn strides_of<const D: usize>(shape: &[usize; D]) -> [usize; D] {
    let mut strides = [0usize; D];
    let mut s = 1usize;
    for i in (0..D).rev() {
        strides[i] = s;
        s = s.saturating_mul(shape[i]);
    }
    strides
}

/// Pad `mask` with `r` background (0.0) voxels on every face. Spatial metadata is
/// carried through unchanged — the padded image is a transient processing buffer
/// that `crop_border` reverses.
fn pad_background<B: Backend, const D: usize>(
    mask: &Image<f32, B, D>,
    r: usize,
) -> Image<f32, B, D> {
    let shape: [usize; D] = mask.shape();
    let (vals, _) = extract_vec_infallible(mask);
    let mut new_shape = shape;
    for v in new_shape.iter_mut() {
        *v += 2 * r;
    }
    let in_strides = strides_of(&shape);
    let out_strides = strides_of(&new_shape);
    let in_total: usize = shape.iter().product();
    let mut out = vec![0.0f32; new_shape.iter().product()];
    for (flat, &val) in vals.iter().enumerate().take(in_total) {
        let mut rem = flat;
        let mut out_flat = 0usize;
        for i in 0..D {
            let c = rem / in_strides[i];
            rem %= in_strides[i];
            out_flat += (c + r) * out_strides[i];
        }
        out[out_flat] = val;
    }
    let device = B::default();
    let tensor = Tensor::<f32, B>::from_slice_on(new_shape, &out, &device)
        .expect("invariant: segmentation output length matches shape");
    Image::new(tensor, *mask.origin(), *mask.spacing(), *mask.direction())
        .expect("invariant: segmentation output tensor preserves the image rank")
}

/// Crop `r` voxels from every face of `padded`, restoring `original`'s shape and
/// spatial metadata.
fn crop_border<B: Backend, const D: usize>(
    padded: &Image<f32, B, D>,
    r: usize,
    original: &Image<f32, B, D>,
) -> Image<f32, B, D> {
    let p_shape: [usize; D] = padded.shape();
    let o_shape: [usize; D] = original.shape();
    let (pvals, _) = extract_vec_infallible(padded);
    let p_strides = strides_of(&p_shape);
    let o_strides = strides_of(&o_shape);
    let o_total: usize = o_shape.iter().product();
    let mut out = vec![0.0f32; o_total];
    for (flat, slot) in out.iter_mut().enumerate().take(o_total) {
        let mut rem = flat;
        let mut p_flat = 0usize;
        for i in 0..D {
            let c = rem / o_strides[i];
            rem %= o_strides[i];
            p_flat += (c + r) * p_strides[i];
        }
        *slot = pvals[p_flat];
    }
    let device = B::default();
    let tensor = Tensor::<f32, B>::from_slice_on(o_shape, &out, &device)
        .expect("invariant: segmentation output length matches shape");
    Image::new_like(tensor, original)
        .expect("invariant: segmentation output tensor preserves the image rank")
}
