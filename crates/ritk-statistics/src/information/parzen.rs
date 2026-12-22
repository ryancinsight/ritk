//! Parzen-window joint histograms for mutual information.
//!
//! One implementation of the density estimators that histogram mutual
//! information uses, shared by [`super::mutual_information_mattes`] and the
//! classical registration engine's `MutualInformationMetric`.
//!
//! # Mattes et al. 2003
//!
//! Mattes, Haynor, Vesselle, Lewellen & Eubank, "PET-CT image registration in
//! the chest using free-form deformations", IEEE TMI 22(1), 2003, §II-B,
//! estimate the joint density with a **zero-order B-spline** (box) Parzen
//! window on the fixed image and a **cubic B-spline** window on the moving
//! image. The cubic window is twice continuously differentiable, so the metric
//! has the analytic derivative of eq. (12):
//!
//! ```text
//! ∂I/∂m_k = (1/N) Σ_j ∂w_k(j)/∂m_k · ln( p(f_k, j) / p_M(j) )
//! ```
//!
//! The bin layout follows ITK's `MattesMutualInformationImageToImageMetricv4`
//! (`itkMattesMutualInformationImageToImageMetricv4.hxx`,
//! `…GetValueAndDerivativeThreader.hxx`): two padding bins at each end, bin
//! width `(max − min)/(bins − 4)`, Parzen term `v/Δ − (min/Δ − 2)`, the box
//! index truncated and clamped to `[2, bins − 3]`, and the cubic window
//! spanning bins `idx − 1 ..= idx + 2`.
//!
//! # Windows
//!
//! [`ParzenWindow::BoxBSpline`] and [`ParzenWindow::CubicBSpline`] are the
//! Mattes pair. [`ParzenWindow::NearestBin`] and [`ParzenWindow::LinearBin`]
//! place `bins` bin centres evenly on `[min, max]` (nearest-bin and
//! first-order partial-volume estimation); they remain selectable for callers
//! that want those estimators.
//!
//! # Cost
//!
//! Accumulation is `O(samples × taps_fixed × taps_moving)` with at most four
//! taps per axis and no per-sample allocation; the histogram owns `bins²`
//! storage allocated once. Probabilities accumulate in `f64` (ITK's
//! `PDFValueType`) whatever the sample type, so `f32` samples do not lose
//! histogram precision.

use anyhow::{bail, Result};
use eunomia::RealField;
use tyche_core::statistics::histogram::{BinGrid, ClampOutOfRange};

/// Cubic B-spline Parzen weights for the four taps of a sample at fractional
/// offset `u ∈ [0, 1]` past its base bin.
///
/// Returns `[β(−1−u), β(−u), β(1−u), β(2−u)]` for the centred cubic B-spline
/// `β`, i.e. `[(1−u)³, 3u³−6u²+4, −3u³+3u²+3u+1, u³] / 6` (Unser 1999). The
/// weights are non-negative and sum to one (partition of unity).
#[inline]
pub fn cubic_bspline_weights<T: RealField>(u: T) -> [T; 4] {
    let three = T::from_f64(3.0);
    let six = T::from_f64(6.0);
    let u2 = u * u;
    let u3 = u2 * u;
    let one_minus = T::ONE - u;
    [
        one_minus * one_minus * one_minus / six,
        (three * u3 - six * u2 + T::from_f64(4.0)) / six,
        (-three * u3 + three * u2 + three * u + T::ONE) / six,
        u3 / six,
    ]
}

/// Derivatives `d/du` of [`cubic_bspline_weights`].
///
/// `[−(1−u)²/2, 3u²/2 − 2u, −3u²/2 + u + 1/2, u²/2]`; they sum to zero, which
/// is why the moving-marginal and fixed-entropy terms drop out of the Mattes
/// derivative.
#[inline]
pub fn cubic_bspline_weight_derivatives<T: RealField>(u: T) -> [T; 4] {
    let half = T::from_f64(0.5);
    let three_halves = T::from_f64(1.5);
    let one_minus = T::ONE - u;
    let u2 = u * u;
    [
        -half * one_minus * one_minus,
        three_halves * u2 - T::from_f64(2.0) * u,
        -three_halves * u2 + u + half,
        half * u2,
    ]
}

/// Parzen window applied to one histogram axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ParzenWindow {
    /// Nearest of `bins` centres spread evenly over `[min, max]`.
    NearestBin,
    /// First-order B-spline (linear partial volume) over the same centres.
    LinearBin,
    /// Zero-order B-spline in the Mattes/ITK padded layout (fixed image).
    BoxBSpline,
    /// Cubic B-spline in the Mattes/ITK padded layout (moving image).
    CubicBSpline,
}

/// Padding bins at each end of the Mattes layout (ITK `padding = 2`).
const MATTES_PADDING: usize = 2;

impl ParzenWindow {
    /// Smallest bin count the window's layout supports.
    #[must_use]
    pub fn minimum_bins(self) -> usize {
        match self {
            Self::NearestBin | Self::LinearBin => 2,
            Self::BoxBSpline | Self::CubicBSpline => 2 * MATTES_PADDING + 1,
        }
    }

    fn is_mattes(self) -> bool {
        matches!(self, Self::BoxBSpline | Self::CubicBSpline)
    }
}

/// The bins one sample touches: `len` contiguous bins from `first`, their
/// weights, and the weights' derivatives with respect to the sample value.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParzenTaps {
    /// First bin touched.
    pub first: usize,
    /// Number of bins touched (1 to 4).
    pub len: usize,
    /// Weight of bin `first + r`; the first `len` sum to one.
    pub weights: [f64; 4],
    /// `∂weights[r]/∂value`; zero for a clamped or degenerate-axis sample.
    pub derivatives: [f64; 4],
}

impl ParzenTaps {
    fn single(bin: usize) -> Self {
        Self {
            first: bin,
            len: 1,
            weights: [1.0, 0.0, 0.0, 0.0],
            derivatives: [0.0; 4],
        }
    }

    /// `(bin, weight, derivative)` for each touched bin.
    pub fn iter(&self) -> impl Iterator<Item = (usize, f64, f64)> + '_ {
        (0..self.len).map(|r| (self.first + r, self.weights[r], self.derivatives[r]))
    }
}

/// One histogram axis: a window, a bin count and an intensity interval.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParzenAxis {
    window: ParzenWindow,
    bins: usize,
    minimum: f64,
    span: f64,
    // N legacy centres define N-1 equal-width intervals. Mattes uses its
    // own padded coordinates. Constant axes have no nonzero intervals.
    intervals: Option<BinGrid<ClampOutOfRange>>,
    /// Bin width; zero marks a degenerate (constant) axis.
    width: f64,
    /// ITK `m_*ImageNormalizedMin`: `min/Δ − padding` (Mattes layout only).
    normalized_min: f64,
}

impl ParzenAxis {
    /// Build an axis over the inclusive interval `[minimum, maximum]`.
    ///
    /// `minimum == maximum` is a constant axis: every sample is a point mass
    /// in one bin (the window has no bandwidth to spread over), so a constant
    /// channel has zero entropy, and its derivative is zero.
    ///
    /// # Errors
    /// Returns an error for a non-finite or decreasing interval, or fewer bins
    /// than [`ParzenWindow::minimum_bins`].
    pub fn new(window: ParzenWindow, bins: usize, minimum: f64, maximum: f64) -> Result<Self> {
        if !minimum.is_finite() || !maximum.is_finite() || maximum < minimum {
            bail!("Parzen axis interval must be finite and non-decreasing, got [{minimum}, {maximum}]");
        }
        if bins < window.minimum_bins() {
            bail!(
                "{window:?} Parzen window needs at least {} bins, got {bins}",
                window.minimum_bins()
            );
        }
        let span = maximum - minimum;
        let intervals = if window.is_mattes() {
            bins - 2 * MATTES_PADDING
        } else {
            bins - 1
        };
        let grid = if span > 0.0 && !window.is_mattes() {
            Some(BinGrid::<ClampOutOfRange>::uniform(
                minimum, maximum, intervals,
            )?)
        } else {
            None
        };
        let width = grid.map_or(span / intervals as f64, |g| g.width());
        if !width.is_finite() || (span > 0.0 && !width.recip().is_finite()) {
            bail!("unrepresentable Parzen bin width");
        }
        let normalized_min = if width > 0.0 {
            minimum / width - MATTES_PADDING as f64
        } else {
            0.0
        };
        Ok(Self {
            window,
            bins,
            minimum,
            span,
            intervals: grid,
            width,
            normalized_min,
        })
    }

    /// Number of bins on this axis.
    #[must_use]
    pub fn bins(&self) -> usize {
        self.bins
    }

    /// Parzen window of this axis.
    #[must_use]
    pub fn window(&self) -> ParzenWindow {
        self.window
    }

    /// Bins, weights and value-derivatives for one sample.
    ///
    /// Values outside the interval are clamped to its ends, where their
    /// derivative is zero; infinite values clamp the same way.
    ///
    /// `value` must not be NaN: it has no bin, and its weights would be NaN.
    /// [`ParzenJointHistogram`]'s callers in this crate and in
    /// `ritk-registration` reject non-finite samples before accumulating;
    /// debug builds assert it here.
    #[must_use]
    pub fn taps(&self, value: f64) -> ParzenTaps {
        self.locate::<true>(value)
    }

    /// Bins and weights for one sample, without the derivatives (left zero).
    ///
    /// The value-only path of [`Self::taps`] for histogram accumulation; the
    /// same NaN precondition applies.
    #[must_use]
    pub fn weights(&self, value: f64) -> ParzenTaps {
        self.locate::<false>(value)
    }

    // The caller checks the window and handles zero-width axes first.
    #[inline]
    fn mattes_position(&self, value: f64) -> (usize, f64, f64) {
        let (term, slope) = clamp_with_slope(
            value / self.width - self.normalized_min,
            MATTES_PADDING as f64,
            (self.bins - 2) as f64,
            self.width,
        );
        let index = (term as usize).clamp(MATTES_PADDING, self.bins - 1 - MATTES_PADDING);
        (index, term - index as f64, slope)
    }

    /// Shared body of [`Self::taps`] and [`Self::weights`], monomorphized on
    /// whether the cubic derivatives are evaluated.
    #[inline]
    fn locate<const DERIVATIVES: bool>(&self, value: f64) -> ParzenTaps {
        debug_assert!(!value.is_nan(), "Parzen sample must not be NaN");
        let last = (self.bins - 1) as f64;
        if self.width <= 0.0 {
            // A constant axis has no bandwidth to spread over: a point mass.
            let bin = if self.window.is_mattes() {
                MATTES_PADDING
            } else {
                0
            };
            return ParzenTaps::single(bin);
        }
        if self.window.is_mattes() {
            let (index, u, slope) = self.mattes_position(value);
            if self.window == ParzenWindow::BoxBSpline {
                return ParzenTaps::single(index);
            }
            let derivatives = if DERIVATIVES {
                cubic_bspline_weight_derivatives(u).map(|d| d * slope)
            } else {
                [0.0; 4]
            };
            return ParzenTaps {
                first: index - 1,
                len: 4,
                weights: cubic_bspline_weights(u),
                derivatives,
            };
        }
        // Preserve the legacy evaluation order. Dividing by rounded width
        // first can turn an exact half-bin tie into its predecessor.
        let (coordinate, slope) = clamp_with_slope(
            ((value - self.minimum) / self.span) * last,
            0.0,
            last,
            self.width,
        );
        let lower = self
            .intervals
            .and_then(|grid| grid.index(value))
            .unwrap_or_else(|| {
                if value.is_sign_positive() {
                    self.bins - 2
                } else {
                    0
                }
            });
        let upper_weight = (coordinate - lower as f64).clamp(0.0, 1.0);
        if self.window == ParzenWindow::NearestBin {
            return ParzenTaps::single(lower + usize::from(upper_weight >= 0.5));
        }
        ParzenTaps {
            first: lower,
            len: 2,
            weights: [1.0 - upper_weight, upper_weight, 0.0, 0.0],
            derivatives: if DERIVATIVES {
                [-slope, slope, 0.0, 0.0]
            } else {
                [0.0; 4]
            },
        }
    }
}

/// Clamp a bin coordinate and return `d coordinate / d value` (`1/width`
/// inside, zero where clamped).
fn clamp_with_slope(coordinate: f64, low: f64, high: f64, width: f64) -> (f64, f64) {
    if coordinate < low {
        (low, 0.0)
    } else if coordinate > high {
        (high, 0.0)
    } else {
        (coordinate, width.recip())
    }
}

#[path = "parzen_histogram.rs"]
mod histogram;

pub use histogram::{
    shannon_entropy, EntropyDerivatives, ParzenEntropies, ParzenJointHistogram, ParzenLogDensity,
};
