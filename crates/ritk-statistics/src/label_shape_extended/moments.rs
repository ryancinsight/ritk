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

use super::Rows;

/// A principal moment at or below this fraction of the largest is reported
/// as zero. The integer covariance and the eigen solver leave an absolute
/// error of `O(ε)·λ_max` on every eigenvalue, so in `f64` a moment below
/// about `64ε·λ_max` cannot be told from 0 by any solver: that is the limit
/// of double precision, not of this method. The threshold trades the two
/// errors. A truly degenerate object (a single slice, a line, a voxel) reads
/// exactly 0 instead of noise, but a genuinely 3-D object that thin is
/// reported as 0 too. Compact objects are far from the threshold; thin
/// plates and needles are not. A one-slice `D×D` plate with one voxel in the
/// next slice has `λ_min/λ_max ≈ 12/(N·D²)·(s_off/s_in)²`: with isotropic
/// spacing, `D = 4096` keeps `λ₀` (with 2.6e-3 relative error), while
/// `D = 8192` has `λ₀ = 1.49e-8 < 64ε·λ₂ = 7.9e-8` and reads flatness 0.
/// ITK's own `λ₀` there carries an error of the same size.
pub(crate) const ZERO_MOMENT_TOLERANCE: f64 = 64.0 * f64::EPSILON;

/// Index pairs of the six distinct covariance entries, in the order of
/// [`MomentSums::second`]: `zz, yy, xx, zy, zx, yx`.
const PAIRS: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)];

/// Moment sums of one label's voxel coordinates `(z, y, x)` relative to
/// `origin`: `count = N`, `first = [Σz, Σy, Σx]` and
/// `second = [Σz², Σy², Σx², Σzy, Σzx, Σyx]`.
#[derive(Debug, Default)]
pub(super) struct MomentSums<T> {
    pub(super) origin: [usize; 3],
    pub(super) count: T,
    pub(super) first: [T; 3],
    pub(super) second: [T; 6],
}

/// Number type of [`MomentSums`]: `u128`, exact and checked, or `f64`, the
/// fallback when a `u128` sum would overflow.
pub(super) trait MomentScalar: Copy + Default {
    fn of(value: usize) -> Self;
    fn add(self, other: Self) -> Option<Self>;
    fn mul(self, other: Self) -> Option<Self>;
    /// `(Σ_{i<L} i, Σ_{i<L} i²)` for `L = length`.
    fn index_sums(length: usize) -> Option<(Self, Self)>;
    /// `origin + first/count`, the centroid along one axis.
    fn centroid(origin: usize, count: Self, first: Self) -> f64;
    /// Population covariance `Σab/N − (Σa/N)(Σb/N)` in index units.
    fn covariance(count: Self, sum_a: Self, sum_b: Self, sum_ab: Self) -> f64;
}

impl MomentScalar for u128 {
    fn of(value: usize) -> Self {
        value as u128
    }
    fn add(self, other: Self) -> Option<Self> {
        self.checked_add(other)
    }
    fn mul(self, other: Self) -> Option<Self> {
        self.checked_mul(other)
    }
    /// `L(L−1)/2` is exact for any `usize` length; `L(L−1)(2L−1)/6` is
    /// divided by 3 in whichever factor 3 divides before the checked product.
    fn index_sums(length: usize) -> Option<(Self, Self)> {
        let length = length as u128;
        let indices = length * length.saturating_sub(1) / 2;
        let odd = (2 * length).saturating_sub(1);
        let squares = if indices.is_multiple_of(3) {
            (indices / 3).checked_mul(odd)
        } else {
            indices.checked_mul(odd / 3)
        };
        Some((indices, squares?))
    }
    /// From the exact absolute sum `origin·N + Σ`, so the centroid does not
    /// depend on the origin.
    fn centroid(origin: usize, count: Self, first: Self) -> f64 {
        match (origin as u128)
            .checked_mul(count)
            .and_then(|sum| sum.checked_add(first))
        {
            Some(sum) => sum as f64 / count as f64,
            None => f64::centroid(origin, count as f64, first as f64),
        }
    }
    /// The numerator `N·Σab − Σa·Σb` is exact in 128-bit integers for every
    /// object that fits in memory; past that it falls back to floating point.
    fn covariance(count: Self, sum_a: Self, sum_b: Self, sum_ab: Self) -> f64 {
        let numerator = count
            .checked_mul(sum_ab)
            .zip(sum_a.checked_mul(sum_b))
            .and_then(|(ab, a_b)| Some(i128::try_from(ab).ok()? - i128::try_from(a_b).ok()?));
        match numerator {
            Some(numerator) => numerator as f64 / count as f64 / count as f64,
            None => f64::covariance(count as f64, sum_a as f64, sum_b as f64, sum_ab as f64),
        }
    }
}

impl MomentScalar for f64 {
    fn of(value: usize) -> Self {
        value as f64
    }
    fn add(self, other: Self) -> Option<Self> {
        Some(self + other)
    }
    fn mul(self, other: Self) -> Option<Self> {
        Some(self * other)
    }
    fn index_sums(length: usize) -> Option<(Self, Self)> {
        let length = length as f64;
        let indices = length * (length - 1.0) / 2.0;
        Some((indices, indices * (2.0 * length - 1.0) / 3.0))
    }
    fn centroid(origin: usize, count: Self, first: Self) -> f64 {
        origin as f64 + first / count
    }
    fn covariance(count: Self, sum_a: Self, sum_b: Self, sum_ab: Self) -> f64 {
        sum_ab / count - (sum_a / count) * (sum_b / count)
    }
}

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
/// ITK `ShapeLabelMapFilter::ThreadedProcessLabelObject`
/// (`itkShapeLabelMapFilter.hxx`, ITK 5.4 and later) starts `elongation`
/// and `flatness` at 0 and sets them to the square root of the
/// adjacent-moment ratio only when the denominator is not almost zero and
/// the ratio is positive. From ITK v6.0rc01 it also clamps the principal
/// moments to `≥ 0`; ITK 5.4 (and SimpleITK built on it) does not. In exact
/// arithmetic a single slice therefore has flatness 0, and a line or a
/// single voxel has elongation and flatness 0. ITK's zero test is absolute
/// (`Math::NotAlmostEquals(λ, 0)`, |λ| ≤ 0.1ε), so solver noise of size
/// `ε·λ_max` passes it: in ITK 5.4 a slightly negative noise λ₀ gives
/// flatness 0 and a slightly positive one a huge flatness, so degenerate
/// objects get rounding-dependent results. The relative test here gives the
/// value ITK's formula has in exact arithmetic.
///
/// The sums are exact `u128`; on an object too large for them (far past
/// memory) they are `f64`, relative to the bounding box's low corner.
pub(super) fn moments(rows: &Rows, spacing: [f64; 3]) -> Option<Moments> {
    match rows.moment_sums::<u128>() {
        Some(sums) => Some(moments_of(&sums, spacing)),
        None => rows
            .moment_sums::<f64>()
            .map(|sums| moments_of(&sums, spacing)),
    }
}

/// [`moments`] from one kind of sums.
fn moments_of<T: MomentScalar>(sums: &MomentSums<T>, spacing: [f64; 3]) -> Moments {
    let centroid =
        std::array::from_fn(|axis| T::centroid(sums.origin[axis], sums.count, sums.first[axis]));
    let [m00, m11, m22, m01, m02, m12] = std::array::from_fn(|k| {
        let (i, j) = PAIRS[k];
        T::covariance(sums.count, sums.first[i], sums.first[j], sums.second[k])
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
