//! Contrast Limited Adaptive Histogram Equalization (CLAHE) filter.
//!
//! # Mathematical Specification
//!
//! CLAHE (Zuiderveld 1994) divides an image into a grid of `n_tiles_y × n_tiles_x`
//! non-overlapping rectangular tiles, computes a clip-limited histogram mapping
//! per tile, and interpolates between neighbouring tile mappings for each pixel.
//!
//! ## Tile CDF computation (per tile T with n_T pixels, bins B):
//!
//! 1. **Histogram**: `H_T[b] = |{p ∈ T : bin(p) = b}|`
//!    where `bin(p) = floor((p - v_min) / span * (B - 1))`, clamped to `[0, B-1]`.
//!
//! 2. **Clip threshold**: `C = max(1, alpha * n_T / B)`
//!    where `alpha = clip_limit` (dimensionless factor; uniform distribution ≡ 1.0).
//!
//! 3. **Redistribution**:
//!    - excess `E = Σ_{b: H_T[b] > C} (H_T[b] - C)`
//!    - `H'_T[b] = min(H_T[b], C) + floor(E / B)` for all b
//!    - `H'_T[b] += 1` for the first `E mod B` bins (distributes the integer remainder)
//!
//! 4. **Normalised CDF**: `F_T[b] = (Σ_{i=0}^{b} H'_T[i]) / n_T`
//!    Domain: `[0.0, 1.0]`.
//!
//! ## Per-pixel mapping:
//!
//! For pixel at image coordinate `(y, x)`:
//! - compute `bin_v = floor((v - v_min) / span * (B - 1))`, clamped to `[0, B-1]`
//! - find the four surrounding tile centers `(ty0, tx0), (ty0, tx1), (ty1, tx0), (ty1, tx1)`
//! - bilinear interpolation weights: `u = (y_f - ty0)`, `t = (x_f - tx0)` (both clamped to `[0, 1]`)
//!   where `y_f = (y - tile_h/2) / tile_h`, `x_f = (x - tile_w/2) / tile_w`
//! - `mapped = (1-u)*((1-t)*F_c00[bin_v] + t*F_c01[bin_v]) + u*((1-t)*F_c10[bin_v] + t*F_c11[bin_v])`
//! - `output(y, x) = v_min + mapped * span`
//!
//! ## 3D application:
//!
//! For 3D medical images, CLAHE is applied independently to each axial (Z/depth) slice,
//! which is standard practice in medical image processing toolkits (ITK, ImageJ).
//!
//! ## Output invariant:
//!
//! `output_range ⊆ [v_min, v_max]` where `v_min, v_max` are the per-slice min/max.
//! When `v_min == v_max` (uniform slice), output equals input.
//!
//! # Scratch-buffer reuse
//!
//! `ClaheScratch` holds the per-tile histograms and CDFs. `apply_with_scratch`
//! lets a caller keep one across single-slice calls; the slices of a volume run
//! in parallel and make one each. Slices are written straight into the output
//! volume.
//!
//! # References
//!
//! - Zuiderveld, K. (1994). Contrast limited adaptive histogram equalization.
//!   In *Graphics Gems IV* (pp. 474-485). Academic Press.
//! - FIJI/ImageJ CLAHE plugin: Stephan Saalfeld et al.

pub mod interpolate;
pub mod tile_cdf;

use interpolate::{clahe_2d_into, SliceParameters, TileBlend};

use anyhow::Result;
use mnemosyne::AlignedVec;
use ritk_core::image::Image;
use ritk_image::tensor::Backend;
use ritk_tensor_ops::{extract_vec, rebuild};

/// Contrast Limited Adaptive Histogram Equalization (CLAHE) filter.
///
/// Applies the Zuiderveld (1994) algorithm independently to each axial slice
/// of a 3-D image. Spatial metadata (origin, spacing, direction) is preserved.
///
/// # Default parameters
/// - `tile_grid_size = [8, 8]` — 8×8 tile grid per slice
/// - `clip_limit = 40.0` — clip factor relative to uniform distribution
/// - `bins = 256` — histogram bin count
///
/// # Complexity
/// O(depth × rows × cols × (2r+1)) where r = 0 for bin lookups; total O(N × B/T)
/// for T tiles, B bins per tile (amortized over interpolation).
pub struct ClaheFilter {
    /// Number of tiles in [rows, cols] direction per 2D slice.
    pub tile_grid_size: [usize; 2],
    /// Clip limit factor alpha. Clip threshold per tile = max(1, alpha * tile_pixels / bins).
    /// Values near 1.0 approximate uniform distribution (no enhancement).
    /// ImageJ default = 3.0 (slope), Zuiderveld common default = 40.0.
    pub clip_limit: f32,
    /// Histogram bin count. Default 256.
    pub bins: usize,
}

/// Per-tile working buffers for [`ClaheFilter::apply_with_scratch`].
///
/// Layout: `cdfs` and `histograms` are flattened `n_tiles_y * n_tiles_x * bins`
/// elements; access tile `(ty, tx)` at offset `(ty * n_tiles_x + tx) * bins`.
#[derive(Clone)]
pub struct ClaheScratch {
    pub(crate) cdfs: AlignedVec<f32>,
    pub(crate) histograms: AlignedVec<u64>,
    columns: Vec<TileBlend>,
    n_tiles_y: usize,
    n_tiles_x: usize,
    bins: usize,
}

impl ClaheScratch {
    /// Pre-allocate scratch buffers for the given slice and tile dimensions.
    pub fn new(rows: usize, cols: usize, n_tiles_y: usize, n_tiles_x: usize, bins: usize) -> Self {
        let mut scratch = Self {
            cdfs: AlignedVec::zeroed(0),
            histograms: AlignedVec::zeroed(0),
            columns: Vec::new(),
            n_tiles_y: 0,
            n_tiles_x: 0,
            bins: 0,
        };
        scratch.ensure_dims(rows, cols, n_tiles_y, n_tiles_x, bins);
        scratch
    }

    /// Fit the buffers to the given slice and tile dimensions, keeping the
    /// existing allocation when it is large enough.
    pub fn ensure_dims(
        &mut self,
        rows: usize,
        cols: usize,
        n_tiles_y: usize,
        n_tiles_x: usize,
        bins: usize,
    ) {
        self.n_tiles_y = n_tiles_y.max(1).min(rows).max(1);
        self.n_tiles_x = n_tiles_x.max(1).min(cols).max(1);
        self.bins = bins;
        let table_len = self.n_tiles_y * self.n_tiles_x * bins;
        self.cdfs.resize(table_len, 0.0);
        self.histograms.resize(table_len, 0);
    }

    /// Returns the CDF buffer size in f32 elements.
    pub fn cdf_len(&self) -> usize {
        self.cdfs.len()
    }

    /// Returns the histogram buffer size in u64 elements.
    pub fn histogram_len(&self) -> usize {
        self.histograms.len()
    }

    /// Returns 0: slices are written into the output volume, so the scratch no
    /// longer holds an output buffer.
    #[deprecated(
        since = "0.10.0",
        note = "the scratch no longer holds an output buffer"
    )]
    pub fn output_len(&self) -> usize {
        0
    }

    /// Returns the cached tile grid dimensions `(n_tiles_y, n_tiles_x)`.
    pub fn tile_grid_dims(&self) -> (usize, usize) {
        (self.n_tiles_y, self.n_tiles_x)
    }

    /// Returns the cached bin count.
    pub fn bins(&self) -> usize {
        self.bins
    }
}

impl ClaheFilter {
    /// Create a new CLAHE filter with explicit parameters.
    ///
    /// # Arguments
    /// * `tile_grid_size` — `[n_tiles_rows, n_tiles_cols]`, minimum 1 along each axis.
    /// * `clip_limit` — clip factor ≥ 1.0 (1.0 = no clipping; higher = more enhancement).
    /// * `bins` — histogram bins ≥ 2.
    pub fn new(tile_grid_size: [usize; 2], clip_limit: f32, bins: usize) -> Self {
        Self {
            tile_grid_size: [tile_grid_size[0].max(1), tile_grid_size[1].max(1)],
            clip_limit: clip_limit.max(1.0),
            bins: bins.max(2),
        }
    }

    /// Default CLAHE filter: 8×8 tiles, clip_limit=40.0, 256 bins.
    ///
    /// Matches common ImageJ/SimpleITK defaults for medical image preprocessing.
    pub fn default_medical() -> Self {
        Self::new([8, 8], 40.0, 256)
    }

    /// Apply CLAHE to a 3-D image, creating a fresh scratch buffer internally.
    ///
    /// Processes each axial (Z=depth) slice independently. Returns a new image
    /// with the same spatial metadata as the input.
    ///
    /// # Errors
    /// Returns `Err` if the tensor data cannot be extracted as `f32`.
    pub fn apply<B: Backend>(&self, image: &Image<f32, B, 3>) -> Result<Image<f32, B, 3>> {
        let (vals_vec, dims) = extract_vec(image)?;
        let out = self.clahe_flat(&vals_vec, dims);
        Ok(rebuild(out, dims, image))
    }

    /// Coeus-native sister of [`ClaheFilter::apply`].
    ///
    /// Runs the identical per-axial-slice CLAHE via the shared
    /// `clahe_flat` host core (per-slice driver over
    /// `clahe_2d_into`) on the image's contiguous host buffer, so the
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
    ) -> Result<ritk_image::Image<f32, B, 3>>
    where
        B: coeus_core::ComputeBackend,
        B::DeviceBuffer<f32>: coeus_core::CpuAddressableStorage<f32>,
    {
        crate::native_support::map_flat_image(image, backend, |vals, dims| {
            self.clahe_flat(vals, dims)
        })
    }

    /// Substrate-agnostic host core: applies CLAHE independently to each axial
    /// (Z=depth) slice of a flat z-major buffer. Single source of truth for the
    /// Coeus [`apply`](Self::apply) and Coeus-native
    /// [`apply_native`](Self::apply_native) paths.
    fn clahe_flat(&self, vals: &[f32], dims: [usize; 3]) -> Vec<f32> {
        let mut out = vec![0.0_f32; vals.len()];
        self.for_each_slice(vals, dims, &mut out, None);
        out
    }

    /// Equalize every axial slice of `vals` into the matching slice of `out`.
    ///
    /// The chunk operator compares voxels, not slices, with the policy's
    /// threshold, so a clinical volume runs in parallel whatever its slice count
    /// (#1473). A lone slice uses `reused` if given.
    fn for_each_slice(
        &self,
        vals: &[f32],
        [depth, rows, cols]: [usize; 3],
        out: &mut [f32],
        reused: Option<&mut ClaheScratch>,
    ) {
        let slice_size = rows * cols;
        if depth == 0 || slice_size == 0 {
            return;
        }
        let [n_tiles_y, n_tiles_x] = self.tile_grid_size;
        let parameters = SliceParameters {
            rows,
            cols,
            n_tiles_y: n_tiles_y.min(rows).max(1),
            n_tiles_x: n_tiles_x.min(cols).max(1),
            clip_limit: self.clip_limit,
            bins: self.bins,
        };
        if let (1, Some(scratch)) = (depth, reused) {
            clahe_2d_into(vals, parameters, scratch, out);
            return;
        }
        moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(
            out,
            slice_size,
            |index, slice| {
                let mut scratch = ClaheScratch::new(rows, cols, n_tiles_y, n_tiles_x, self.bins);
                let start = index * slice_size;
                clahe_2d_into(
                    &vals[start..start + slice_size],
                    parameters,
                    &mut scratch,
                    slice,
                );
            },
        );
    }

    /// Apply CLAHE to a 3-D image using a caller-provided scratch buffer.
    ///
    /// `scratch` is fitted to the image and serves single-slice images, so
    /// repeated 2-D calls allocate only their output. The slices of a volume run
    /// in parallel and each make their own.
    ///
    /// # Errors
    /// Returns `Err` if the tensor data cannot be extracted as `f32`.
    pub fn apply_with_scratch<B: Backend>(
        &self,
        image: &Image<f32, B, 3>,
        scratch: &mut ClaheScratch,
    ) -> Result<Image<f32, B, 3>> {
        let (vals, dims) = extract_vec(image)?;
        let [_, rows, cols] = dims;
        let [n_tiles_y, n_tiles_x] = self.tile_grid_size;
        scratch.ensure_dims(rows, cols, n_tiles_y, n_tiles_x, self.bins);
        let mut out = vec![0.0_f32; vals.len()];
        self.for_each_slice(&vals, dims, &mut out, Some(scratch));
        Ok(rebuild(out, dims, image))
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────
#[cfg(test)]
#[path = "../tests_clahe.rs"]
mod tests_clahe;

#[cfg(test)]
#[path = "../tests_clahe_apply.rs"]
mod tests_clahe_apply;

#[cfg(test)]
mod tests_native {
    use super::ClaheFilter;
    use crate::native_support::{assert_coeus_matches_coeus, make_native_image, native_vals};
    use coeus_core::SequentialBackend;

    #[test]
    fn matches_coeus() {
        // Two axial slices, structured intensities so tile histograms differ.
        let vals: Vec<f32> = (0..128).map(|i| ((i * 17) % 64) as f32).collect();
        assert_coeus_matches_coeus(
            vals,
            [2, 8, 8],
            |img| {
                ClaheFilter::new([2, 2], 4.0, 32)
                    .apply(img)
                    .expect("coeus clahe")
            },
            |img, backend| ClaheFilter::new([2, 2], 4.0, 32).apply_native(img, backend),
        );
    }

    #[test]
    fn oracle_uniform_slice_unchanged() {
        // A uniform slice (`v_min == v_max`) maps to itself: the CLAHE per-slice
        // invariant `output == input` when the slice has zero intensity span.
        let img = make_native_image(vec![12.0f32; 64], [1, 8, 8]);
        let out = ClaheFilter::new([2, 2], 4.0, 32)
            .apply_native(&img, &SequentialBackend)
            .expect("native clahe");
        for &v in &native_vals(&out) {
            assert_eq!(v, 12.0, "uniform slice must be preserved, got {v}");
        }
    }
}
