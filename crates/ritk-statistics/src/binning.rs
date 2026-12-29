//! Compatibility adapter for Tyche-owned histogram geometry (#1468).
//!
//! RITK retains its f32 intensity API and typed errors. Indexing and
//! accumulation are implemented once in Tyche using f64 arithmetic.

use std::ops::AddAssign;

use crate::StatisticsError;
use tyche_core::statistics::histogram::{BinGrid as SharedGrid, GridError};
pub use tyche_core::statistics::histogram::{ClampOutOfRange, DropOutOfRange, OutOfRange};

/// Equal-width histogram grid, using Tyche's shared indexing policy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BinGrid<O: OutOfRange>(SharedGrid<O>);

fn map_error(error: GridError, bins: usize) -> StatisticsError {
    match error {
        GridError::ZeroBins => StatisticsError::ZeroBins,
        GridError::TooManyBins => StatisticsError::HistogramAllocationFailed { bins },
        GridError::NonFiniteRange { min, max } => StatisticsError::NonFiniteRange {
            min: min as f32,
            max: max as f32,
        },
        GridError::InvalidRange { min, max } => StatisticsError::InvalidRange {
            min: min as f32,
            max: max as f32,
        },
        GridError::InvalidBinWidth { width } => StatisticsError::InvalidBinWidth { width },
    }
}

impl<O: OutOfRange> BinGrid<O> {
    /// Build equal-width bins over the given closed `f32` range.
    pub fn uniform(min: f32, max: f32, bins: usize) -> Result<Self, StatisticsError> {
        Self::uniform_f64(f64::from(min), f64::from(max), bins)
    }

    /// Build equal-width bins over the given closed `f64` range.
    pub fn uniform_f64(min: f64, max: f64, bins: usize) -> Result<Self, StatisticsError> {
        SharedGrid::uniform(min, max, bins)
            .map(Self)
            .map_err(|error| map_error(error, bins))
    }

    /// Build bins with an explicit width and closed final edge.
    pub fn with_width(min: f32, width: f64, bins: usize) -> Result<Self, StatisticsError> {
        Self::with_width_f64(f64::from(min), width, bins)
    }

    /// Build bins with an explicit `f64` origin, width, and closed final edge.
    pub fn with_width_f64(min: f64, width: f64, bins: usize) -> Result<Self, StatisticsError> {
        SharedGrid::with_width(min, width, bins)
            .map(Self)
            .map_err(|error| map_error(error, bins))
    }

    /// Number of bins.
    #[inline]
    #[must_use]
    pub fn bins(&self) -> usize {
        self.0.bins()
    }

    /// Bin width.
    #[inline]
    #[must_use]
    pub fn width(&self) -> f64 {
        self.0.width()
    }

    /// Index a finite `f32` sample according to the selected policy.
    #[inline]
    #[must_use]
    pub fn index(&self, value: f32) -> Option<usize> {
        self.0.index(f64::from(value))
    }

    /// Index a finite `f64` sample according to the selected policy.
    #[inline]
    #[must_use]
    pub fn index_f64(&self, value: f64) -> Option<usize> {
        self.0.index(value)
    }

    /// Accumulate counts for finite samples.
    pub fn accumulate<C>(&self, samples: impl IntoIterator<Item = f32>, counts: &mut [C])
    where
        C: AddAssign + From<u8>,
    {
        self.0
            .accumulate(samples.into_iter().map(f64::from), counts);
    }

    /// Count samples according to the selected policy.
    #[must_use]
    pub fn count<C>(&self, samples: impl IntoIterator<Item = f32>) -> Vec<C>
    where
        C: AddAssign + From<u8> + Copy + Default,
    {
        self.0.count(samples.into_iter().map(f64::from))
    }
}

#[cfg(test)]
#[path = "tests_binning.rs"]
mod tests;
