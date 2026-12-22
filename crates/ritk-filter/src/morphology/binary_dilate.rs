//! Binary dilation filter for 3-D images.
//!
//! # Mathematical Specification
//!
//! Binary dilation with a flat rectangular structuring element B whose
//! `[z, y, x]` half-widths are `r_i`:
//!
//!   (D_B f)(x) = fg  iff  ∃ b ∈ B: f(x − b) = fg
//!             = bg  otherwise
//!
//! Equivalently: a voxel x is foreground in the output iff any voxel in its
//! `Π_i(2r_i+1)` neighbourhood is foreground in the input.
//!
//! # Boundary Handling
//!
//! Out-of-bounds positions are treated as background — they do not contribute
//! foreground.  This is equivalent to `itk::BinaryDilateImageFilter` with
//! `BoundaryToForeground = false` (the ITK default).
//!
//! # ITK Parity
//!
//! Matches `itk::BinaryDilateImageFilter` with:
//! - `SetForegroundValue(foreground_value)` (default 1.0)
//! - `SetBackgroundValue(0.0)`
//! - `SetBoundaryToForeground(false)` (default)
//! - Flat rectangular structuring element with the configured axis radii.
//! - Except the output: ritk writes binary `{0, fg}`, while ITK passes
//!   non-foreground input values through (#1471; see `Foreground`).
//!
//! # Complexity
//!
//! O(N) where N is the total voxel count, independent of the radii.
//! A flat cubic structuring element is the Minkowski sum of three orthogonal
//! line segments, and dilation distributes over the Minkowski sum
//! (`D_{A⊕B} = D_A ∘ D_B`), so the `(2r+1)³` cube is computed as three separable
//! 1-D passes. Each pass is a linear nearest-foreground distance transform, so
//! total work is `O(3N)` rather than the direct `O(N · (2r+1)³)`.
//!
//! # References
//!
//! - Haralick, R.M., Sternberg, S.R., & Zhuang, X. (1987). Image analysis
//!   using mathematical morphology. *IEEE TPAMI*, 9(4), 532–550.
//! - Soille, P. (2003). *Morphological Image Analysis*, 2nd ed. Springer.

use super::types::{Foreground, ForegroundValue};
use ritk_image::tensor::Backend;
use ritk_image::Image;
use ritk_tensor_ops::{extract_vec, rebuild};

// ── Filter struct ─────────────────────────────────────────────────────────────

/// Binary dilation filter for 3-D images.
///
/// Grows foreground regions by the configured `[z, y, x]` voxel radii. Each
/// voxel is foreground in the output iff at least one voxel in its rectangular
/// neighbourhood is foreground in the input.
///
/// Out-of-bounds positions are treated as background, so the foreground
/// region cannot grow beyond the image boundary.
#[derive(Debug, Clone)]
pub struct BinaryDilateFilter {
    /// Structuring-element half-width in `[z, y, x]` voxels.
    radii: [usize; 3],
    /// Foreground predicate. Default: `Exactly(1.0)` (ITK).
    foreground: Foreground,
}

impl BinaryDilateFilter {
    /// Create a binary dilation filter with `radius` and default `foreground_value = 1.0`.
    pub fn new(radius: usize) -> Self {
        Self {
            radii: [radius; 3],
            foreground: Foreground::Exactly(ForegroundValue::ONE),
        }
    }

    /// Set independent `[z, y, x]` voxel radii.
    ///
    /// This represents a rectangular physical neighbourhood when each radius
    /// is derived from one physical distance divided by that axis's spacing.
    #[must_use]
    pub fn with_axis_radii(mut self, radii: [usize; 3]) -> Self {
        self.radii = radii;
        self
    }

    /// Set the foreground predicate. An `f32` or [`ForegroundValue`] selects
    /// ITK `SetForegroundValue` equality; [`Foreground::Above`] a threshold.
    pub fn with_foreground(mut self, v: impl Into<Foreground>) -> Self {
        self.foreground = v.into();
        self
    }

    /// Apply binary dilation to a 3-D image.
    ///
    /// Returns a new image with identical shape and spatial metadata.
    /// Output voxels are `foreground_value` (foreground) or `0.0` (background).
    pub fn apply<B: Backend>(&self, image: &Image<f32, B, 3>) -> anyhow::Result<Image<f32, B, 3>> {
        let (vals, dims) = extract_vec(image)?;

        let result = dilate_binary_3d_with_radii(&vals, dims, self.radii, self.foreground);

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

        let result = dilate_binary_3d_with_radii(&vals, dims, self.radii, self.foreground);

        crate::native_support::rebuild_image(result, dims, image, backend)
    }
}

impl Default for BinaryDilateFilter {
    fn default() -> Self {
        Self::new(1)
    }
}

// ── Core algorithm ────────────────────────────────────────────────────────────

/// Binary dilation on a flat Z×Y×X volume.
///
/// # Invariants
///
/// - Output length = `nz × ny × nx`.
/// - `Output[i]` ∈ {`fg.output_value()`, 0.0}.
/// - `Output[i]` is foreground iff any (2r+1)³ in-bounds neighbour satisfies
///   the predicate.
pub(crate) fn dilate_binary_3d(
    data: &[f32],
    dims: [usize; 3],
    radius: usize,
    fg: impl Into<Foreground>,
) -> Vec<f32> {
    dilate_binary_3d_with_radii(data, dims, [radius; 3], fg)
}

/// Binary dilation with independent `[z, y, x]` voxel radii: the single
/// binary-dilation core shared by [`BinaryDilateFilter`], the native helpers
/// and `ritk-segmentation`'s `BinaryDilation` (#1471).
///
/// # Panics
///
/// Panics when `data.len()` differs from the product of `dims`.
pub fn dilate_binary_3d_with_radii(
    data: &[f32],
    dims: [usize; 3],
    radii: [usize; 3],
    fg: impl Into<Foreground>,
) -> Vec<f32> {
    dilate_core(data, dims, radii, fg.into())
}

/// Non-generic body of [`dilate_binary_3d_with_radii`], compiled once for
/// every caller's foreground type.
fn dilate_core(data: &[f32], dims: [usize; 3], radii: [usize; 3], fg: Foreground) -> Vec<f32> {
    let [nz, ny, nx] = dims;
    let n = nz * ny * nx;
    assert_eq!(
        data.len(),
        n,
        "binary dilation: data length must match dims"
    );
    if n == 0 {
        return Vec::new();
    }

    // Work in a boolean buffer, then map back to {fg, 0.0}. Three separable
    // 1-D dilations (x, then y, then z) reproduce the (2r+1)³ cubic result
    // exactly: each pass marks a voxel foreground iff some in-bounds neighbour
    // within `radius` along that axis is foreground, and out-of-bounds positions
    // never contribute foreground — matching the cubic filter's boundary rule.
    let mut buf: Vec<bool> = fg.classify(data);
    let mut scratch = vec![false; nx.max(ny).max(nz)];

    // X axis: contiguous runs of length nx, stride 1.
    for line in 0..(nz * ny) {
        dilate_line(&mut buf, line * nx, 1, nx, radii[2], &mut scratch);
    }
    // Y axis: runs of length ny, stride nx.
    for iz in 0..nz {
        for ix in 0..nx {
            dilate_line(&mut buf, iz * ny * nx + ix, nx, ny, radii[1], &mut scratch);
        }
    }
    // Z axis: runs of length nz, stride ny*nx.
    let plane = ny * nx;
    for iy in 0..ny {
        for ix in 0..nx {
            dilate_line(&mut buf, iy * nx + ix, plane, nz, radii[0], &mut scratch);
        }
    }

    let out = fg.output_value();
    buf.into_iter().map(|b| if b { out } else { 0.0 }).collect()
}

/// In-place 1-D binary dilation of one strided line by a flat segment of
/// half-width `radius`. Output voxel `i` is foreground iff some in-bounds
/// position within `radius` of `i` is foreground in the input line. Linear in
/// the line length via a two-sided nearest-foreground sweep; `scratch` (length
/// ≥ `len`) is reused across calls to avoid per-line allocation.
fn dilate_line(
    buf: &mut [bool],
    start: usize,
    stride: usize,
    len: usize,
    radius: usize,
    scratch: &mut [bool],
) {
    let r = radius as isize;
    // Forward sweep: distance back to the most recent foreground voxel.
    let mut last_fg = isize::MIN;
    for i in 0..len {
        if buf[start + i * stride] {
            last_fg = i as isize;
        }
        scratch[i] = last_fg != isize::MIN && (i as isize - last_fg) <= r;
    }
    // Backward sweep: distance forward to the next foreground voxel.
    let mut next_fg = isize::MAX;
    for i in (0..len).rev() {
        if buf[start + i * stride] {
            next_fg = i as isize;
        }
        if next_fg != isize::MAX && (next_fg - i as isize) <= r {
            scratch[i] = true;
        }
    }
    for i in 0..len {
        buf[start + i * stride] = scratch[i];
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
#[path = "tests_binary_dilate.rs"]
mod tests_binary_dilate;
