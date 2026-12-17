//! Binary hole filling filter for 3-D images.
//!
//! # Mathematical Specification
//!
//! Given a binary image f with foreground `fg` and background `0`:
//!
//! 1. Compute the set of background voxels reachable from the image border
//!    via 6-connected BFS (external background):
//!    E = { x ∈ background(f) : x is 6-connected to any border voxel }
//!
//! 2. Background voxels not in E are interior holes:
//!    H = background(f) \ E
//!
//! 3. Output:
//!    output(x) = fg   if f(x) = fg  or  x ∈ H
//!    output(x) = 0    if x ∈ E
//!
//! # Properties
//!
//! - **Extensivity**: `output(x) ≥ f(x)` — holes are filled; no fg removed.
//! - **Topology preservation**: fills enclosed cavities only.
//! - All foreground voxels in f remain foreground in the output.
//! - Background voxels connected to the image border remain background.
//!
//! # ITK Parity
//!
//! Matches `itk::BinaryFillholeImageFilter` with:
//! - `SetForegroundValue(foreground_value)` (default 1.0)
//! - `SetFullyConnected(false)` (6-connectivity, ITK default)
//! - Except the output: ritk writes binary `{0, fg}`, while ITK passes
//!   non-foreground input values through (#1471; see `Foreground`).
//!
//! # Complexity
//!
//! O(N) for BFS flood fill + O(N) for output generation, where N is total
//! voxel count.
//!
//! # References
//!
//! - Soille, P. (2003). *Morphological Image Analysis*, 2nd ed. Springer §5.6.
//! - ITK Software Guide, Vol 2, §6.3.4 Binary Fillhole Image Filter.

use super::types::{Foreground, ForegroundValue};
use ritk_image::tensor::Backend;
use ritk_image::Image;
use ritk_tensor_ops::{extract_vec_infallible, rebuild};
use std::collections::VecDeque;

// ── Filter struct ─────────────────────────────────────────────────────────────

/// Binary hole filling filter for 3-D images.
///
/// Fills enclosed cavities (background regions not connected to the image
/// border) by setting them to the foreground value.  Uses a 6-connected BFS
/// flood fill starting from all border voxels.
#[derive(Debug, Clone)]
pub struct BinaryFillholeFilter {
    /// Foreground predicate. Default: `Exactly(1.0)` (ITK).
    foreground: Foreground,
}

impl BinaryFillholeFilter {
    /// Create a hole-filling filter with default `foreground_value = 1.0`.
    pub fn new() -> Self {
        Self {
            foreground: Foreground::Exactly(ForegroundValue::ONE),
        }
    }

    /// Set the foreground predicate. An `f32` or [`ForegroundValue`] selects
    /// ITK `SetForegroundValue` equality; [`Foreground::Above`] a threshold.
    pub fn with_foreground(mut self, v: impl Into<Foreground>) -> Self {
        self.foreground = v.into();
        self
    }

    /// Apply binary hole filling to a 3-D image.
    ///
    /// Returns a new image with identical shape and spatial metadata.
    /// Output voxels are `foreground_value` (foreground or hole) or `0.0` (external background).
    pub fn apply<B: Backend>(&self, image: &Image<f32, B, 3>) -> anyhow::Result<Image<f32, B, 3>> {
        let (vals, dims) = extract_vec_infallible(image);

        let result = fill_holes_3d(&vals, dims, self.foreground);

        Ok(rebuild(result, dims, image))
    }

    /// Coeus-native sister of [`BinaryFillholeFilter::apply`].
    ///
    /// Runs the identical 6-connected BFS hole fill via the shared
    /// `fill_holes_3d` host core on the image's contiguous host buffer, so the
    /// result is bitwise-identical to the Coeus path. No tensor is
    /// constructed. Spatial metadata is preserved.
    ///
    /// # Errors
    /// Returns an error when the image tensor is not host-addressable/contiguous
    /// or the rebuilt image fails shape validation.
    pub fn apply_native<B>(
        &self,
        image: &ritk_image::Image<f32, B, 3>,
        backend: &B,
    ) -> anyhow::Result<ritk_image::Image<f32, B, 3>>
    where
        B: coeus_core::ComputeBackend,
        B::DeviceBuffer<f32>: coeus_core::CpuAddressableStorage<f32>,
    {
        let fg = self.foreground;
        crate::native_support::map_flat_image(image, backend, |vals, dims| {
            fill_holes_3d(vals, dims, fg)
        })
    }
}

impl Default for BinaryFillholeFilter {
    fn default() -> Self {
        Self::new()
    }
}

// ── Core algorithm ────────────────────────────────────────────────────────────

/// Binary hole filling on a flat Z×Y×X volume via 6-connected BFS: the single
/// hole-fill core shared by [`BinaryFillholeFilter`], the native helper and
/// `ritk-segmentation`'s `BinaryFillHoles` (#1471).
///
/// # Algorithm
///
/// 1. Seed the BFS queue with every background voxel on the boundary of each
///    non-degenerate axis (extent > 1). A `z = 1` volume is a promoted 2-D
///    image, so its in-plane holes are filled as SimpleITK's 2-D
///    `BinaryFillhole` does, instead of the whole slice counting as a z-face.
///    A volume with no non-degenerate axis is entirely border.
/// 2. BFS propagates through background voxels using 6-connected adjacency.
/// 3. Any background voxel NOT reached by BFS is a hole → set to fg.
/// 4. All foreground voxels are preserved as fg.
///
/// # Invariants
///
/// - `output.len() == nz * ny * nx`.
/// - `output[i] ∈ {fg.output_value(), 0.0}` (binary even for 255-valued input
///   under [`Foreground::Above`]).
/// - `fg.contains(f(i)) ⇒ output[i] == fg.output_value()` (extensivity).
/// - `i ∈ E ⇒ output[i] == 0.0` (external bg preserved).
///
/// # Panics
///
/// Panics when `data.len()` differs from the product of `dims`.
pub fn fill_holes_3d(data: &[f32], dims: [usize; 3], fg: impl Into<Foreground>) -> Vec<f32> {
    fill_holes_core(data, dims, fg.into())
}

/// Non-generic body of [`fill_holes_3d`], compiled once for every caller's
/// foreground type.
fn fill_holes_core(data: &[f32], dims: [usize; 3], fg: Foreground) -> Vec<f32> {
    let [nz, ny, nx] = dims;
    let n = nz * ny * nx;
    assert_eq!(
        data.len(),
        n,
        "binary fill-hole: data length must match dims"
    );
    let mask = fg.classify(data);
    let out = fg.output_value();

    // `reached[i]` = true if voxel i is external background (BFS-reachable from border).
    let mut reached = vec![false; n];
    let mut queue: VecDeque<usize> = VecDeque::new();

    // ── Seed: background voxels on a non-degenerate axis boundary ──────────
    let on_edge = |i: usize, len: usize| len > 1 && (i == 0 || i == len - 1);
    let all_degenerate = nz <= 1 && ny <= 1 && nx <= 1;
    for idx in 0..n {
        let (iz, iy, ix) = (idx / (ny * nx), (idx / nx) % ny, idx % nx);
        let border = all_degenerate || on_edge(iz, nz) || on_edge(iy, ny) || on_edge(ix, nx);
        if border && !mask[idx] {
            reached[idx] = true;
            queue.push_back(idx);
        }
    }

    // ── BFS through background using 6-connectivity ────────────────────────
    while let Some(idx) = queue.pop_front() {
        let iz = idx / (ny * nx);
        let iy = (idx / nx) % ny;
        let ix = idx % nx;
        let plane = ny * nx;
        let neighbours = [
            (iz > 0).then(|| idx - plane),
            (iz + 1 < nz).then(|| idx + plane),
            (iy > 0).then(|| idx - nx),
            (iy + 1 < ny).then(|| idx + nx),
            (ix > 0).then(|| idx - 1),
            (ix + 1 < nx).then(|| idx + 1),
        ];
        for nidx in neighbours.into_iter().flatten() {
            if !mask[nidx] && !reached[nidx] {
                reached[nidx] = true;
                queue.push_back(nidx);
            }
        }
    }

    // ── Build output ───────────────────────────────────────────────────────
    // Foreground and unreached background (holes) → fg; external bg → 0.
    reached
        .into_iter()
        .map(|external| if external { 0.0 } else { out })
        .collect()
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
#[path = "tests_binary_fillhole.rs"]
mod tests_binary_fillhole;
