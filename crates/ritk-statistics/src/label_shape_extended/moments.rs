//! Centroid, principal moments, elongation and flatness of one label from
//! its exact integer moment sums (ITK `ShapeLabelMapFilter`).
//!
//! The covariance is formed in integers, `N²·cov(a, b) = N·Σab − Σa·Σb`,
//! so the only rounding is the conversion to `f64` and the spacing scale
//! (a few ulps per entry, independent of the voxel count). A planar or
//! linear object's tensor is therefore singular to `O(ε)·λ_max`, and the
//! eigenvalues come from [`ritk_spatial::symmetric_eigen_3x3`], which keeps
//! a double root double to `O(ε)` (Eberly 2014, §2–3), so a relative zero
//! test separates a true zero moment from a small one.

use ritk_spatial::symmetric_eigen_3x3;

use super::rows::MomentSums;

/// A principal moment at or below this fraction of the largest is zero: the
/// object has no extent along that axis. The integer covariance and the
/// solver each contribute `O(ε)·λ_max`, well under `64ε`; a non-degenerate
/// lattice object's smallest moment is `≳ s²/N` against `λ_max ≲ s²·N^{2/3}`,
/// above `64ε·λ_max` for every N below ~10¹².
pub(crate) const ZERO_MOMENT_TOLERANCE: f64 = 64.0 * f64::EPSILON;

/// Index pairs of the six distinct covariance entries, in the order of
/// [`MomentSums::second`]: `zz, yy, xx, zy, zx, yx`.
const PAIRS: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)];

/// Moment-derived shape attributes of one label.
pub(super) struct Moments {
    /// Voxel-coordinate centroid `[cz, cy, cx]`.
    pub(super) centroid: [f64; 3],
    /// Principal moments ascending, zero where the object has no extent.
    pub(super) principal: [f64; 3],
    /// `√(λ2/λ1)`, 0 when `λ1 = 0`.
    pub(super) elongation: f64,
    /// `√(λ1/λ0)`, 0 when `λ0 = 0`.
    pub(super) flatness: f64,
}

/// Centroid, principal moments, elongation and flatness from `sums` on a
/// grid of `spacing = [sz, sy, sx]`.
///
/// ITK `ShapeLabelMapFilter::ThreadedProcessLabelObject` (ITK 5.4,
/// `itkShapeLabelMapFilter.hxx`) clamps the principal moments to `≥ 0`,
/// starts `elongation` and `flatness` at 0, and sets them to the square root
/// of the adjacent-moment ratio only when the denominator is not almost
/// zero. A single slice therefore has flatness 0, and a line or a single
/// voxel has elongation and flatness 0. ITK's zero test is absolute
/// (`Math::NotAlmostEquals(λ, 0)`, |λ| ≤ 0.1ε), which lets solver noise of
/// size `ε·λ_max` through as a ratio of two noise values; the relative test
/// here gives the value ITK's formula has in exact arithmetic.
pub(super) fn moments(sums: &MomentSums, spacing: [f64; 3]) -> Moments {
    let count = sums.count as f64;
    let centroid = sums.first.map(|sum| sum as f64 / count);
    let [m00, m11, m22, m01, m02, m12] = std::array::from_fn(|k| {
        let (i, j) = PAIRS[k];
        covariance(sums.count, sums.first[i], sums.first[j], sums.second[k])
            * spacing[i]
            * spacing[j]
    });
    let values = symmetric_eigen_3x3([[m00, m01, m02], [m01, m11, m12], [m02, m12, m22]]).values;
    let floor = ZERO_MOMENT_TOLERANCE * values[2];
    let principal = values.map(|value| if value > floor { value } else { 0.0 });
    let [lambda0, lambda1, lambda2] = principal;
    Moments {
        centroid,
        principal,
        elongation: adjacent_ratio(lambda2, lambda1),
        flatness: adjacent_ratio(lambda1, lambda0),
    }
}

/// `√(larger/smaller)`, or 0 when `smaller` is zero (ITK's convention).
fn adjacent_ratio(larger: f64, smaller: f64) -> f64 {
    if smaller > 0.0 {
        (larger / smaller).sqrt()
    } else {
        0.0
    }
}

/// Population covariance `Σab/N − (Σa/N)(Σb/N)` in index units. The
/// numerator `N·Σab − Σa·Σb` is exact in 128-bit integers for every grid
/// that fits in memory; past that it falls back to floating point.
fn covariance(count: u128, sum_a: u128, sum_b: u128, sum_ab: u128) -> f64 {
    let n = count as f64;
    let numerator = count
        .checked_mul(sum_ab)
        .zip(sum_a.checked_mul(sum_b))
        .and_then(|(ab, a_b)| Some(i128::try_from(ab).ok()? - i128::try_from(a_b).ok()?));
    match numerator {
        Some(numerator) => numerator as f64 / n / n,
        None => sum_ab as f64 / n - (sum_a as f64 / n) * (sum_b as f64 / n),
    }
}
