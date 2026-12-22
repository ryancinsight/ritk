//! Tile CDF computation for CLAHE.
//!
//! Implements histogram construction, clip-limit redistribution, and normalised
//! CDF generation for a single tile. Two variants are provided:
//!
//! - **Allocating** (`build_tile_cdf`): returns a `Vec<f32>`, used by the legacy
//!   2-D unit tests that validate the algorithm against a reference path.
//! - **Zero-allocation** (`build_tile_cdf_into`): writes into pre-allocated
//!   slices, used by the production `clahe_2d_with_scratch` path.

use ritk_statistics::{BinGrid, ClampOutOfRange};

/// The CLAHE bin grid of one slice: `bins` equal intervals over the slice's
/// finite `[v_min, v_max]`, the shared `ritk_statistics::BinGrid` index that
/// global histogram equalization uses (#1468). Non-finite pixels map to no bin.
pub(super) type ClaheGrid = BinGrid<ClampOutOfRange>;

/// Build a normalised CDF for a single tile, returning a freshly allocated `Vec<f32>`.
///
/// This is the legacy allocating path, preserved for the 2-D unit tests in
/// `tests_clahe.rs`. The production path uses [`build_tile_cdf_into`] instead.
/// With `v_min == v_max` every finite pixel counts in bin 0.
#[cfg(test)]
pub(super) fn build_tile_cdf(
    tile_vals: &[f32],
    v_min: f32,
    v_max: f32,
    bins: usize,
    clip_limit: f32,
) -> Vec<f32> {
    let mut hist = vec![0u64; bins];
    let mut cdf = vec![0.0_f32; bins];
    match ClaheGrid::uniform(v_min, v_max, bins) {
        Ok(grid) => grid.accumulate(tile_vals.iter().copied(), &mut hist),
        Err(_) => hist[0] = tile_vals.iter().filter(|v| v.is_finite()).count() as u64,
    }
    clipped_cdf(&mut hist, clip_limit, &mut cdf);
    cdf
}

/// Build a normalised CDF for a single tile, writing into pre-allocated slices.
///
/// Writes the clipped histogram into `hist_out` and the normalised CDF into
/// `cdf_out`. Both must have length `grid.bins()`.
///
/// This is the zero-allocation variant used by the production
/// `clahe_2d_with_scratch` path.
///
/// # Algorithm
/// 1. Count the tile's finite pixels into `grid` (`n_T` = finite count).
/// 2. Clip each bucket at threshold `C = max(1, clip_limit * n_T / bins)`.
/// 3. Redistribute excess `E` uniformly: each bin gets `floor(E/bins)`,
///    the first `E mod bins` bins each receive one extra count.
/// 4. Compute cumulative sum and normalise to `[0, 1]` by dividing by `n_T`.
///
/// # Edge case
/// When the tile has no finite pixel, writes identity ramp `b/(bins-1)`.
#[expect(clippy::too_many_arguments, reason = "ratchet RITK-LINT-1")]
pub(super) fn build_tile_cdf_into(
    pixels: &[f32],
    y0: usize,
    y1: usize,
    x0: usize,
    x1: usize,
    cols: usize,
    grid: &ClaheGrid,
    clip_limit: f32,
    hist_out: &mut [u64],
    cdf_out: &mut [f32],
) {
    debug_assert_eq!(hist_out.len(), grid.bins());
    debug_assert_eq!(cdf_out.len(), grid.bins());
    hist_out.fill(0);
    for y in y0..y1 {
        let row = &pixels[y * cols + x0..y * cols + x1];
        grid.accumulate(row.iter().copied(), hist_out);
    }
    clipped_cdf(hist_out, clip_limit, cdf_out);
}

/// Clip `hist`, then write its normalised cumulative sum into `cdf`. The
/// normaliser is the binned (finite) count, so NaN padding cannot hold the
/// CDF below 1; an empty histogram yields the identity ramp `b/(bins-1)`.
fn clipped_cdf(hist: &mut [u64], clip_limit: f32, cdf: &mut [f32]) {
    let bins = hist.len();
    let n = hist.iter().sum::<u64>() as usize;
    if n == 0 {
        let last = bins.saturating_sub(1).max(1) as f32;
        for (b, out) in cdf.iter_mut().enumerate() {
            *out = b as f32 / last;
        }
        return;
    }
    clip_and_redistribute(hist, n, bins, clip_limit);
    let mut cumsum = 0u64;
    for (out, &h) in cdf.iter_mut().zip(hist.iter()) {
        cumsum += h;
        *out = cumsum as f32 / n as f32;
    }
}

/// Clip histogram bins at the computed threshold and redistribute excess
/// uniformly across all bins.
///
/// Clip threshold: `C = max(1, ceil(clip_limit * n / bins))`.
///
/// Redistribution:
/// - excess `E = Σ_{b: H[b] > C} (H[b] - C)`
/// - Each bin receives `floor(E / bins)` additional counts
/// - The first `E mod bins` bins each receive one extra count
fn clip_and_redistribute(hist: &mut [u64], n: usize, bins: usize, clip_limit: f32) {
    let clip_threshold = ((clip_limit * n as f32 / bins as f32).ceil() as u64).max(1);
    let mut excess = 0u64;
    for h in hist.iter_mut() {
        if *h > clip_threshold {
            excess += *h - clip_threshold;
            *h = clip_threshold;
        }
    }

    // Redistribute excess uniformly.
    let redistribute = excess / bins as u64;
    let remainder = (excess as usize) - (redistribute as usize) * bins;
    for h in hist.iter_mut() {
        *h += redistribute;
    }
    for h in hist.iter_mut().take(remainder) {
        *h += 1;
    }
}
