//! The single histogram bin-index source for ritk (#1468).
//!
//! # Mathematical Specification
//!
//! A [`BinGrid`] partitions `[min, min + bins · w]` into `bins` equal-width
//! bins. A finite sample `v` sits at `raw = (v − min) / w` (computed in `f64`)
//! and falls in bin `⌊raw⌋`; the upper edge belongs to the last bin, so every
//! bin is half-open except the last (numpy `histogram`, scipy.ndimage, ITK
//! `Histogram`). [`BinGrid::uniform`] sets `w = (max − min) / bins`, the edges
//! of numpy, skimage `exposure.histogram` and ITK's default;
//! [`BinGrid::with_width`] takes `w` directly, e.g. ITK's marginal-scale
//! widened maximum (`itk::Statistics::ImageToHistogramFilter` with
//! `AutoMinimumMaximum`).
//!
//! Samples outside the grid follow the [`OutOfRange`] type parameter:
//! [`DropOutOfRange`] excludes them (scipy.ndimage, ritk-statistics
//! [`histogram()`](crate::histogram())); [`ClampOutOfRange`] counts them in the
//! first or last bin (a display histogram or a range equal to the data bounds).
//! The policy is a zero-sized type, so each grid is monomorphised and the
//! per-sample loop has no policy branch and no `dyn` dispatch. Non-finite
//! samples never map to a bin; [`histogram_from_slice`](crate::histogram_from_slice)
//! rejects them before binning, every other caller skips them.

use std::marker::PhantomData;
use std::ops::AddAssign;

use crate::StatisticsError;

/// How a finite sample outside the grid is counted.
pub trait OutOfRange: Copy + Default {
    /// Bin for position `raw = (v − min) / w`; `inside` is `min ≤ v ≤ upper`.
    fn bin(raw: f64, inside: bool, last: usize) -> Option<usize>;
}

/// Exclude samples outside `[min, upper]`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DropOutOfRange;

/// Count samples below `min` in bin 0 and above the upper edge in the last bin.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ClampOutOfRange;

impl OutOfRange for DropOutOfRange {
    #[inline]
    fn bin(raw: f64, inside: bool, last: usize) -> Option<usize> {
        // `raw ≥ 0` when inside; `as usize` floors and `v == upper` → last.
        inside.then(|| (raw as usize).min(last))
    }
}

impl OutOfRange for ClampOutOfRange {
    #[inline]
    fn bin(raw: f64, _inside: bool, last: usize) -> Option<usize> {
        // A negative `raw` saturates to 0 under `as usize`.
        Some((raw as usize).min(last))
    }
}

/// Equal-width histogram bins with an explicit out-of-range policy `O`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BinGrid<O: OutOfRange> {
    min: f64,
    upper: f64,
    width: f64,
    bins: usize,
    policy: PhantomData<O>,
}

impl<O: OutOfRange> BinGrid<O> {
    /// `bins` bins of width `(max − min) / bins` over `[min, max]`.
    ///
    /// # Errors
    ///
    /// [`StatisticsError::ZeroBins`], [`StatisticsError::NonFiniteRange`] or
    /// [`StatisticsError::InvalidRange`] (`min ≥ max`).
    pub fn uniform(min: f32, max: f32, bins: usize) -> Result<Self, StatisticsError> {
        if !min.is_finite() || !max.is_finite() {
            return Err(StatisticsError::NonFiniteRange { min, max });
        }
        if min >= max {
            return Err(StatisticsError::InvalidRange { min, max });
        }
        let width = (f64::from(max) - f64::from(min)) / bins.max(1) as f64;
        // Keep `max` itself as the closed upper edge: `min + bins · w` can
        // round below it and would drop `v == max`.
        Self::with_width(min, width, bins).map(|grid| Self {
            upper: f64::from(max),
            ..grid
        })
    }

    /// `bins` bins of explicit `width` starting at `min`; the upper edge is
    /// `min + bins · width`.
    ///
    /// # Errors
    ///
    /// [`StatisticsError::ZeroBins`]; [`StatisticsError::InvalidBinWidth`]
    /// for a non-finite or non-positive `width`; or
    /// [`StatisticsError::NonFiniteRange`] for a non-finite `min` or upper edge.
    pub fn with_width(min: f32, width: f64, bins: usize) -> Result<Self, StatisticsError> {
        if bins == 0 {
            return Err(StatisticsError::ZeroBins);
        }
        if !width.is_finite() || width <= 0.0 {
            return Err(StatisticsError::InvalidBinWidth { width });
        }
        let min64 = f64::from(min);
        let upper = min64 + width * bins as f64;
        if !min.is_finite() || !upper.is_finite() {
            return Err(StatisticsError::NonFiniteRange {
                min,
                max: upper as f32,
            });
        }
        Ok(Self {
            min: min64,
            upper,
            width,
            bins,
            policy: PhantomData,
        })
    }

    /// Number of bins.
    #[inline]
    #[must_use]
    pub fn bins(&self) -> usize {
        self.bins
    }

    /// Bin width `w`.
    #[inline]
    #[must_use]
    pub fn width(&self) -> f64 {
        self.width
    }

    /// Bin of `value`, or `None` for a non-finite or dropped sample.
    #[inline]
    #[must_use]
    pub fn index(&self, value: f32) -> Option<usize> {
        if !value.is_finite() {
            return None;
        }
        let v = f64::from(value);
        let inside = v >= self.min && v <= self.upper;
        O::bin((v - self.min) / self.width, inside, self.bins - 1)
    }

    /// Add one to `counts[index(v)]` for every binned sample.
    ///
    /// # Panics
    ///
    /// Panics when `counts.len() < bins`.
    pub fn accumulate<C>(&self, samples: impl IntoIterator<Item = f32>, counts: &mut [C])
    where
        C: AddAssign + From<u8>,
    {
        assert!(
            counts.len() >= self.bins,
            "histogram count buffer too short"
        );
        for bin in samples.into_iter().filter_map(|v| self.index(v)) {
            counts[bin] += C::from(1);
        }
    }

    /// Fresh counts for `samples`, one entry per bin.
    #[must_use]
    pub fn count<C>(&self, samples: impl IntoIterator<Item = f32>) -> Vec<C>
    where
        C: AddAssign + From<u8> + Copy + Default,
    {
        let mut counts = vec![C::default(); self.bins];
        self.accumulate(samples, &mut counts);
        counts
    }
}

#[cfg(test)]
#[path = "tests_binning.rs"]
mod tests;
