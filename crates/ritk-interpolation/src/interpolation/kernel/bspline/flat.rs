//! Optimized flat-slice B-Spline interpolation functions.
//!
//! These functions operate on the pre-extracted, **pre-filtered** B-spline
//! coefficient buffer (see [`super::prefilter`]) rather than the raw samples, so
//! the reconstruction `Σ_k c_k · β³(x − k)` interpolates the data exactly at the
//! grid points instead of smoothing them.
//!
//! # Axis convention
//! The coefficient buffer is row-major `[d0, d1, d2]` (fastest axis = `d2`), and
//! `coords` are innermost-first `[x, y, z]` — i.e. `coords[0] = x` indexes the
//! fastest axis `d2`, `coords[2] = z` the slowest axis `d0` — matching
//! `Image::world_to_index_tensor` and the linear/nearest kernels. (Pairing
//! `coords[0]` with `d0` instead silently transposed x↔z, which was invisible on
//! cubes but collapsed degenerate `z = 1` grids to zero.)

use crate::interpolation::shared::{in_zero_pad_window, OutOfBoundsMode};
use ritk_statistics::information::parzen::cubic_bspline_weights;

/// Whole-sample mirror reflection of index `i` into `[0, n)` (period `2n − 2`).
/// A degenerate axis (`n == 1`) always maps to `0`.
///
/// Callers pass `n >= 1`: `BSplineInterpolator::interpolate` answers a
/// zero-extent volume before sampling (#1463). The kernels index the
/// coefficient buffer with checked indexing, so a violated precondition is a
/// panic, never an out-of-bounds read.
#[inline]
fn mirror(i: isize, n: isize) -> usize {
    debug_assert!(n >= 1, "mirror needs a non-empty axis, got n = {n}");
    if (0..n).contains(&i) {
        return i as usize; // interior tap: no reflection, no division
    }
    if n <= 1 {
        return 0;
    }
    let period = 2 * (n - 1);
    let mut m = i % period;
    if m < 0 {
        m += period;
    }
    if m >= n {
        m = period - m;
    }
    m as usize
}

/// The four support taps of one axis: buffer offsets (mirrored index × axis
/// stride) and cubic B-spline weights.
///
/// Computed once per axis and point, so the separable reconstruction loops
/// below only multiply and add (`4 + 4 + 4` mirror evaluations per 3-D point
/// instead of `4 + 16 + 64`). The first tap is `floor(c) − 1`, so with
/// `u = c − floor(c)` the taps sit at distances `1 + u, u, 1 − u, 2 − u` from
/// `c` and their weights `β³(1 + u) … β³(2 − u)` are exactly the shared
/// kernel `ritk_statistics::information::parzen::cubic_bspline_weights(u)`
/// (Unser 1999; ITK `BSplineInterpolateImageFunction` at order 3).
///
/// Saturating arithmetic keeps `c = ±inf` or `|c| ≥ 2^63` (whose `as isize`
/// cast saturates) from overflowing, and the mirror still maps every tap into
/// `[0, n)` (#1463). Those coordinates, and NaN, have no representable tap,
/// so their weights are zero.
#[inline(always)]
pub(super) fn axis_taps(c: f32, n: usize, stride: usize) -> ([usize; 4], [f32; 4]) {
    let n = n as isize;
    let base = c.floor();
    let first = (base as isize).saturating_sub(1);
    let mut offsets = [0usize; 4];
    for (k, offset) in offsets.iter_mut().enumerate() {
        *offset = mirror(first.saturating_add(k as isize), n) * stride;
    }
    // `isize::MAX as f32` rounds up to 2^63, the first magnitude whose cast
    // saturates; NaN fails the comparison too.
    let weights = if base.abs() < isize::MAX as f32 {
        cubic_bspline_weights(c - base)
    } else {
        [0.0; 4]
    };
    (offsets, weights)
}

/// 3-D B-spline interpolation for a single point — flat coefficient buffer.
///
/// `coeff_slice` is the pre-filtered coefficient buffer, row-major `[d0, d1, d2]`.
/// `coords = [x, y, z]` index axes `d2`, `d1`, `d0` respectively.
///
/// Support taps always use the whole-sample mirror boundary that the
/// coefficient prefilter was solved under (matching ITK's
/// `BSplineInterpolateImageFunction`). `ZeroPad` only gates the *query point*:
/// it returns `0.0` when the continuous index lies outside the voxel
/// footprint `[-0.5, n - 0.5)` on any axis (see
/// [`crate::interpolation::shared::in_zero_pad_window`]); in-bounds queries
/// reconstruct exactly as in `Extend` mode.
///
/// Every axis of `dims` must be non-empty and `coeff_slice.len()` must equal
/// `product(dims)`; the buffer is read with checked indexing.
#[inline]
pub(super) fn interpolate_point_3d_flat(
    coeff_slice: &[f32],
    coords: &[f32],
    dims: &[usize],
    mode: OutOfBoundsMode,
) -> f32 {
    let x = coords[0]; // fastest axis, d2
    let y = coords[1]; // d1
    let z = coords[2]; // slowest axis, d0

    if mode == OutOfBoundsMode::ZeroPad
        && !(in_zero_pad_window(x, dims[2])
            && in_zero_pad_window(y, dims[1])
            && in_zero_pad_window(z, dims[0]))
    {
        return 0.0;
    }

    let (z_offsets, z_weights) = axis_taps(z, dims[0], dims[1] * dims[2]);
    let (y_offsets, y_weights) = axis_taps(y, dims[1], dims[2]);
    let (x_offsets, x_weights) = axis_taps(x, dims[2], 1);

    let mut result = 0.0f32;
    for (&bz, &wz) in z_offsets.iter().zip(&z_weights) {
        for (&by, &wy) in y_offsets.iter().zip(&y_weights) {
            let byz = bz + by;
            for (&xi, &wx) in x_offsets.iter().zip(&x_weights) {
                result += coeff_slice[byz + xi] * wx * wy * wz;
            }
        }
    }
    result
}

/// 2-D B-spline interpolation for a single point — flat coefficient buffer.
///
/// `coeff_slice` is row-major `[d0, d1]`; `coords = [x, y]` index axes `d1`, `d0`.
/// Same preconditions as the 3-D variant.
#[inline]
pub(super) fn interpolate_point_2d_flat(
    coeff_slice: &[f32],
    coords: &[f32],
    dims: &[usize],
    mode: OutOfBoundsMode,
) -> f32 {
    let x = coords[0]; // fastest axis, d1
    let y = coords[1]; // slowest axis, d0

    if mode == OutOfBoundsMode::ZeroPad
        && !(in_zero_pad_window(x, dims[1]) && in_zero_pad_window(y, dims[0]))
    {
        return 0.0;
    }

    let (y_offsets, y_weights) = axis_taps(y, dims[0], dims[1]);
    let (x_offsets, x_weights) = axis_taps(x, dims[1], 1);

    let mut result = 0.0f32;
    for (&by, &wy) in y_offsets.iter().zip(&y_weights) {
        for (&xi, &wx) in x_offsets.iter().zip(&x_weights) {
            result += coeff_slice[by + xi] * wx * wy;
        }
    }
    result
}
