//! Widened (`f64`) whole-volume reductions shared by metrics, regularisers and
//! clustering.
//!
//! # Why
//!
//! A sequential sum in `f32` rounds each addend to the running total's ulp, so
//! once the total is ~2²⁴ times larger than an addend most of that addend is
//! lost. Whole-volume means at clinical sizes (256³ ≈ 2²⁴ voxels) were biased
//! by several percent, and the single-pass moment form `ΣF² − (ΣF)²/N` let
//! NCC exceed 1 on offset volumes (ritk#1176). Every reduction here widens each
//! addend to `f64` before accumulating and narrows once at the end, so the
//! result is accurate to `f64` rounding (relative error `O(N·2⁻⁵³)`) for any
//! `f32`/`f64` input. leto 0.52's `sum_all` keeps a running `T` accumulator
//! (ryancinsight/leto#478), so it is not used here.
//!
//! [`CoMoments`] uses the shifted-data single-pass form (Chan, Golub &
//! LeVeque 1983, "Algorithms for computing the sample variance", §3): every
//! pair is shifted by the first pair before squaring, so the `Σx² − (Σx)²/N`
//! cancellation acts only on the spread about that shift, not on the mean. It
//! streams, so callers that never hold both buffers (the translation search)
//! use the same reduction as those that do.

use eunomia::{FloatElement, NumericElement};

/// Running sum of `T` values accumulated in `f64`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WideSum {
    total: f64,
}

impl WideSum {
    /// An empty sum.
    #[must_use]
    pub const fn new() -> Self {
        Self { total: 0.0 }
    }

    /// Adds `value`, widened to `f64` first.
    #[inline]
    pub fn add<T: NumericElement>(&mut self, value: T) {
        self.total += value.to_f64();
    }

    /// The accumulated total in `f64`.
    #[must_use]
    pub const fn total(self) -> f64 {
        self.total
    }

    /// `total / count`, divided in `f64` and narrowed once to `T`.
    ///
    /// `count == 0` yields NaN (`0/0`), as an empty mean is undefined.
    #[must_use]
    pub fn mean<T: FloatElement>(self, count: usize) -> T {
        T::from_f64(self.total / count as f64)
    }
}

impl<T: NumericElement> FromIterator<T> for WideSum {
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        let mut sum = Self::new();
        iter.into_iter().for_each(|value| sum.add(value));
        sum
    }
}

/// Streaming first and second joint moments of paired samples `(a, b)`,
/// accumulated in `f64` about the first pair (shifted-data form).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CoMoments {
    count: usize,
    shift: [f64; 2],
    sum: [f64; 2],
    sum_aa: f64,
    sum_bb: f64,
    sum_ab: f64,
}

impl CoMoments {
    /// No samples yet.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            count: 0,
            shift: [0.0; 2],
            sum: [0.0; 2],
            sum_aa: 0.0,
            sum_bb: 0.0,
            sum_ab: 0.0,
        }
    }

    /// Moments of two equal-length sample slices (pairs beyond the shorter
    /// slice are ignored).
    #[must_use]
    pub fn of_pairs<T: NumericElement>(a: &[T], b: &[T]) -> Self {
        let mut moments = Self::new();
        a.iter().zip(b).for_each(|(&x, &y)| moments.push(x, y));
        moments
    }

    /// Adds one pair.
    #[inline]
    pub fn push<T: NumericElement>(&mut self, a: T, b: T) {
        let (a, b) = (a.to_f64(), b.to_f64());
        if self.count == 0 {
            self.shift = [a, b];
        }
        self.count += 1;
        let (da, db) = (a - self.shift[0], b - self.shift[1]);
        self.sum[0] += da;
        self.sum[1] += db;
        self.sum_aa += da * da;
        self.sum_bb += db * db;
        self.sum_ab += da * db;
    }

    /// Number of pairs pushed.
    #[must_use]
    pub const fn count(&self) -> usize {
        self.count
    }

    /// `[mean(a), mean(b)]` in `f64` (NaN when empty).
    #[must_use]
    pub fn means(&self) -> [f64; 2] {
        let n = self.count as f64;
        [
            self.shift[0] + self.sum[0] / n,
            self.shift[1] + self.sum[1] / n,
        ]
    }

    /// Centred sums `[Σ(a−ā)², Σ(b−b̄)², Σ(a−ā)(b−b̄)]` in `f64`; the two
    /// squared sums are clamped at `0` against rounding.
    #[must_use]
    pub fn centred_sums(&self) -> [f64; 3] {
        if self.count == 0 {
            return [0.0; 3];
        }
        let n = self.count as f64;
        let [sa, sb] = self.sum;
        [
            (self.sum_aa - sa * sa / n).max(0.0),
            (self.sum_bb - sb * sb / n).max(0.0),
            self.sum_ab - sa * sb / n,
        ]
    }

    /// Pearson correlation `Σ(a−ā)(b−b̄) / √(Σ(a−ā)²·Σ(b−b̄)²)` with each
    /// centred squared sum floored at `variance_floor`, or `None` when there
    /// are no pairs or the floored variance product is not positive.
    #[must_use]
    pub fn correlation(&self, variance_floor: f64) -> Option<f64> {
        if self.count == 0 {
            return None;
        }
        let [saa, sbb, sab] = self.centred_sums();
        let product = saa.max(variance_floor) * sbb.max(variance_floor);
        (product > 0.0).then(|| (sab / product.sqrt()).clamp(-1.0, 1.0))
    }
}

#[cfg(test)]
#[path = "tests_reduce.rs"]
mod tests;
