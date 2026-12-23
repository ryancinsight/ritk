//! Configurable histogram mutual information for classical registration.

use leto::Array3;
use ritk_statistics::information::parzen::{
    ParzenAxis, ParzenEntropies, ParzenJointHistogram, ParzenWindow,
};

use super::super::error::{RegistrationError, Result};

mod conditioned;
mod derivative;
mod overlap;

pub(super) use overlap::Objective;
pub use overlap::OverlapScore;

pub use conditioned::SpatiallyConditionedMutualInformationMetric;

/// Finite, non-empty intensity interval used by histogram density estimation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IntensityRange {
    minimum: f64,
    maximum: f64,
}

impl IntensityRange {
    /// Validate an inclusive intensity interval.
    ///
    /// # Errors
    ///
    /// Returns [`RegistrationError::InvalidInput`] when either endpoint is not
    /// finite or `maximum` is not greater than `minimum`.
    pub fn try_new(minimum: f64, maximum: f64) -> Result<Self> {
        if !minimum.is_finite() || !maximum.is_finite() || maximum <= minimum {
            return Err(RegistrationError::InvalidInput(format!(
                "intensity range must be finite and increasing, got [{minimum}, {maximum}]"
            )));
        }
        Ok(Self { minimum, maximum })
    }
}

/// Normalization applied to mutual information.
///
/// The numeric codes for mean and joint entropy match the 0.59.0 release.
/// Assign new modes distinct codes without changing published values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum NmiNormalization {
    /// `2·MI/(H(fixed)+H(moving))`, in `[0, 1]` for non-degenerate inputs.
    MeanEntropy = 0,
    /// Studholme NMI: `(H(fixed)+H(moving))/H(fixed,moving)`.
    JointEntropy = 1,
    /// Raw mutual information in nats (the negative of ITK's cost).
    Unnormalized = 2,
}

/// Histogram density estimator used by mutual information.
///
/// Every estimator is a pair of `ritk_statistics` [`ParzenWindow`]s, so the
/// kernels are shared with `ritk_statistics::mutual_information_mattes`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum HistogramEstimator {
    /// Assign each intensity to its nearest bin.
    Discrete,
    /// Linearly distribute the moving intensity between adjacent bins.
    ///
    /// The fixed intensity remains discretely binned. This partial-volume
    /// estimator makes the objective piecewise continuous as a moving image is
    /// resampled without blurring the fixed-image marginal.
    MovingLinearPartialVolume,
    /// Mattes et al. 2003 (IEEE TMI 22(1) §II-B): a zero-order B-spline
    /// window on the fixed image and a cubic B-spline window on the moving
    /// image, in ITK's `MattesMutualInformationImageToImageMetricv4` bin
    /// layout. The objective is twice continuously differentiable in each
    /// moving sample (see
    /// [`MutualInformationMetric::value_and_moving_derivative`]). Needs at
    /// least five bins, four of them padding.
    MattesCubicBSpline,
}

impl HistogramEstimator {
    /// Fixed and moving Parzen windows of this estimator.
    #[must_use]
    pub fn windows(self) -> (ParzenWindow, ParzenWindow) {
        match self {
            Self::Discrete => (ParzenWindow::NearestBin, ParzenWindow::NearestBin),
            Self::MovingLinearPartialVolume => (ParzenWindow::NearestBin, ParzenWindow::LinearBin),
            Self::MattesCubicBSpline => (ParzenWindow::BoxBSpline, ParzenWindow::CubicBSpline),
        }
    }

    fn minimum_bins(self) -> usize {
        let (fixed, moving) = self.windows();
        fixed.minimum_bins().max(moving.minimum_bins())
    }
}

/// Mutual information using a selected histogram density estimator.
///
/// The default maximizes raw Mattes information in nats. A cubic moving
/// kernel is asymmetric and does not satisfy the discrete self-NMI identity.
/// Use [`Self::discrete`] for the previous hard-bin, mean-normalized default.
/// Fixed and moving modalities have independent ranges.
///
/// [`Default`] derives each image's intensity interval from its selected finite
/// samples so CT, normalized MR, and other non-8-bit modalities are not clamped
/// to `[0, 255]`. Use [`Self::new`] or [`Self::with_ranges`] to fix explicit
/// intervals.
///
/// The implementation streams borrowed samples into `O(bins²)` storage; it does
/// not copy or retain image voxels.
#[derive(Debug, Clone, PartialEq)]
pub struct MutualInformationMetric {
    bins: usize,
    fixed_range: Option<IntensityRange>,
    moving_range: Option<IntensityRange>,
    normalization: NmiNormalization,
    estimator: HistogramEstimator,
    exclude_outside: bool,
}

#[derive(Debug, Clone, Copy)]
pub(super) enum ResolvedAxisRange {
    Range(IntensityRange),
    Constant(f64),
}

impl ResolvedAxisRange {
    pub(super) fn axis(self, window: ParzenWindow, bins: usize) -> Result<ParzenAxis> {
        let (minimum, maximum) = match self {
            Self::Range(range) => (range.minimum, range.maximum),
            Self::Constant(value) => (value, value),
        };
        ParzenAxis::new(window, bins, minimum, maximum)
            .map_err(|error| RegistrationError::InvalidInput(error.to_string()))
    }
}

pub(super) fn resolve_axis_ranges(
    fixed_range: Option<IntensityRange>,
    moving_range: Option<IntensityRange>,
    fixed: &[f64],
    moving: &[f64],
    region_check: Option<(&[u8], usize)>,
    mask: Option<&[bool]>,
) -> Result<(ResolvedAxisRange, ResolvedAxisRange)> {
    if let (Some(fixed_r), Some(moving_r)) = (fixed_range, moving_range) {
        return Ok((
            ResolvedAxisRange::Range(fixed_r),
            ResolvedAxisRange::Range(moving_r),
        ));
    }

    let mut fixed_min = f64::INFINITY;
    let mut fixed_max = f64::NEG_INFINITY;
    let mut moving_min = f64::INFINITY;
    let mut moving_max = f64::NEG_INFINITY;
    let mut selected = 0usize;

    for (index, (&fixed_value, &moving_value)) in fixed.iter().zip(moving.iter()).enumerate() {
        if mask.is_some_and(|selection| !selection[index]) {
            continue;
        }
        if !fixed_value.is_finite() || !moving_value.is_finite() {
            return Err(RegistrationError::InvalidInput(format!(
                "mutual-information sample {index} is not finite: fixed={fixed_value}, moving={moving_value}"
            )));
        }
        if let Some((regions, region_count)) = region_check {
            let region = usize::from(regions[index]);
            if region >= region_count {
                return Err(RegistrationError::InvalidInput(format!(
                    "spatial-region label {region} at sample {index} exceeds region count {region_count}"
                )));
            }
        }
        fixed_min = fixed_min.min(fixed_value);
        fixed_max = fixed_max.max(fixed_value);
        moving_min = moving_min.min(moving_value);
        moving_max = moving_max.max(moving_value);
        selected += 1;
    }

    if selected == 0 {
        return Err(RegistrationError::InvalidInput(
            "mutual-information mask selected no samples".to_owned(),
        ));
    }

    let resolve = |configured: Option<IntensityRange>, min: f64, max: f64| match configured {
        Some(range) => ResolvedAxisRange::Range(range),
        None if max > min => ResolvedAxisRange::Range(IntensityRange {
            minimum: min,
            maximum: max,
        }),
        None => ResolvedAxisRange::Constant(min),
    };

    Ok((
        resolve(fixed_range, fixed_min, fixed_max),
        resolve(moving_range, moving_min, moving_max),
    ))
}

impl MutualInformationMetric {
    /// Create a [`HistogramEstimator::Discrete`] metric using one intensity
    /// interval for both images.
    ///
    /// # Errors
    ///
    /// Returns [`RegistrationError::InvalidInput`] for fewer than two bins or
    /// an invalid intensity interval.
    pub fn new(bins: usize, minimum: f64, maximum: f64) -> Result<Self> {
        let range = IntensityRange::try_new(minimum, maximum)?;
        Self::with_ranges(
            bins,
            range,
            range,
            NmiNormalization::MeanEntropy,
            HistogramEstimator::Discrete,
        )
    }

    /// Create a metric with modality-specific intensity intervals.
    ///
    /// # Errors
    ///
    /// Returns [`RegistrationError::InvalidInput`] for fewer than two bins, or
    /// fewer than the estimator needs.
    pub fn with_ranges(
        bins: usize,
        fixed_range: IntensityRange,
        moving_range: IntensityRange,
        normalization: NmiNormalization,
        estimator: HistogramEstimator,
    ) -> Result<Self> {
        if bins < 2 {
            return Err(RegistrationError::InvalidInput(format!(
                "mutual-information histogram requires at least two bins, got {bins}"
            )));
        }
        if bins < estimator.minimum_bins() {
            return Err(RegistrationError::InvalidInput(format!(
                "{estimator:?} mutual information requires at least {} bins, got {bins}",
                estimator.minimum_bins()
            )));
        }
        Ok(Self {
            bins,
            fixed_range: Some(fixed_range),
            moving_range: Some(moving_range),
            normalization,
            estimator,
            exclude_outside: false,
        })
    }

    /// Previous default with adaptive ranges and mean-normalized hard bins.
    #[must_use]
    pub fn discrete() -> Self {
        Self {
            estimator: HistogramEstimator::Discrete,
            normalization: NmiNormalization::MeanEntropy,
            ..Self::default()
        }
    }

    /// Exclude pairs outside either explicit inclusive interval.
    /// The default clamps them. Non-finite selected samples still fail validation.
    #[must_use]
    pub fn excluding_out_of_range(mut self) -> Self {
        self.exclude_outside = true;
        self
    }

    pub(super) fn is_smooth(&self) -> bool {
        self.estimator != HistogramEstimator::Discrete
    }

    fn accepts(&self, fixed: f64, moving: f64) -> bool {
        !self.exclude_outside
            || (self
                .fixed_range
                .is_none_or(|r| (r.minimum..=r.maximum).contains(&fixed))
                && self
                    .moving_range
                    .is_none_or(|r| (r.minimum..=r.maximum).contains(&moving)))
    }

    /// Return the number of bins on each histogram axis.
    #[must_use]
    pub fn bins(&self) -> usize {
        self.bins
    }

    /// Evaluate equally shaped volumes.
    ///
    /// # Errors
    ///
    /// Returns [`RegistrationError::InvalidInput`] for unequal shapes, empty
    /// volumes, or selected non-finite samples.
    pub fn compute(&self, fixed: &Array3<f64>, moving: &Array3<f64>) -> Result<f64> {
        if fixed.shape() != moving.shape() {
            return Err(RegistrationError::InvalidInput(format!(
                "mutual-information volume shapes differ: {:?} versus {:?}",
                fixed.shape(),
                moving.shape()
            )));
        }
        self.compute_masked_samples(
            fixed.as_slice().ok_or_else(|| {
                RegistrationError::InvalidInput(
                    "fixed mutual-information volume is not contiguous".to_owned(),
                )
            })?,
            moving.as_slice().ok_or_else(|| {
                RegistrationError::InvalidInput(
                    "moving mutual-information volume is not contiguous".to_owned(),
                )
            })?,
            None,
        )
    }

    /// Evaluate paired samples, optionally selecting them with a mask.
    ///
    /// # Errors
    ///
    /// Returns [`RegistrationError::InvalidInput`] when sample or mask lengths
    /// differ, no sample is selected, or a selected sample is not finite.
    pub fn compute_masked_samples(
        &self,
        fixed: &[f64],
        moving: &[f64],
        mask: Option<&[bool]>,
    ) -> Result<f64> {
        let (histogram, fixed_resolved, moving_resolved) = self.histogram(fixed, moving, mask)?;
        Ok(self.normalize(
            &histogram,
            histogram.entropies(),
            fixed_resolved,
            moving_resolved,
        ))
    }

    /// Validate lengths, resolve the axis intervals and accumulate the
    /// selected samples.
    fn histogram(
        &self,
        fixed: &[f64],
        moving: &[f64],
        mask: Option<&[bool]>,
    ) -> Result<(ParzenJointHistogram, ResolvedAxisRange, ResolvedAxisRange)> {
        if fixed.len() != moving.len() {
            return Err(RegistrationError::InvalidInput(format!(
                "mutual-information sample lengths differ: {} versus {}",
                fixed.len(),
                moving.len()
            )));
        }
        if let Some(selection) = mask
            && selection.len() != fixed.len()
        {
            return Err(RegistrationError::InvalidInput(format!(
                "mutual-information mask length {} differs from sample length {}",
                selection.len(),
                fixed.len()
            )));
        }
        let (fixed_resolved, moving_resolved) = resolve_axis_ranges(
            self.fixed_range,
            self.moving_range,
            fixed,
            moving,
            None,
            mask,
        )?;
        let (fixed_window, moving_window) = self.estimator.windows();
        let mut histogram = ParzenJointHistogram::new(
            fixed_resolved.axis(fixed_window, self.bins)?,
            moving_resolved.axis(moving_window, self.bins)?,
        )
        .map_err(|error| RegistrationError::InvalidInput(error.to_string()))?;
        for (index, (&fixed_value, &moving_value)) in fixed.iter().zip(moving.iter()).enumerate() {
            if mask.is_some_and(|selection| !selection[index]) {
                continue;
            }
            if !fixed_value.is_finite() || !moving_value.is_finite() {
                return Err(RegistrationError::InvalidInput(format!(
                    "mutual-information sample {index} is not finite: fixed={fixed_value}, moving={moving_value}"
                )));
            }
            if self.accepts(fixed_value, moving_value) {
                histogram.accumulate(fixed_value, moving_value);
            }
        }
        if histogram.mass() == 0.0 {
            return Err(RegistrationError::InvalidInput(
                "mutual-information mask selected no samples".to_owned(),
            ));
        }
        Ok((histogram, fixed_resolved, moving_resolved))
    }

    /// Apply the configured normalization to the histogram's entropies.
    fn normalize(
        &self,
        histogram: &ParzenJointHistogram,
        entropies: ParzenEntropies,
        fixed_resolved: ResolvedAxisRange,
        moving_resolved: ResolvedAxisRange,
    ) -> f64 {
        let ParzenEntropies {
            fixed: fixed_entropy,
            moving: moving_entropy,
            joint: joint_entropy,
        } = entropies;
        match self.normalization {
            NmiNormalization::Unnormalized => histogram.mutual_information(),
            NmiNormalization::MeanEntropy => {
                let denominator = fixed_entropy + moving_entropy;
                if denominator == 0.0 {
                    match (fixed_resolved, moving_resolved) {
                        (ResolvedAxisRange::Range(_), ResolvedAxisRange::Range(_)) => {
                            let fixed_peak = peak_bin(histogram.fixed_marginal());
                            let moving_peak = peak_bin(histogram.moving_marginal());
                            if fixed_peak == moving_peak {
                                1.0
                            } else {
                                0.0
                            }
                        }
                        (ResolvedAxisRange::Constant(f), ResolvedAxisRange::Constant(m))
                            if f == m =>
                        {
                            1.0
                        }
                        _ => 0.0,
                    }
                } else {
                    2.0 * (fixed_entropy + moving_entropy - joint_entropy) / denominator
                }
            }
            NmiNormalization::JointEntropy => {
                if joint_entropy == 0.0 {
                    0.0
                } else {
                    (fixed_entropy + moving_entropy) / joint_entropy
                }
            }
        }
    }
}

impl Default for MutualInformationMetric {
    fn default() -> Self {
        Self {
            bins: 32,
            fixed_range: None,
            moving_range: None,
            normalization: NmiNormalization::Unnormalized,
            estimator: HistogramEstimator::MattesCubicBSpline,
            exclude_outside: false,
        }
    }
}

fn peak_bin(histogram: &[f64]) -> usize {
    histogram
        .iter()
        .enumerate()
        .max_by(|(_, left), (_, right)| left.total_cmp(right))
        .map_or(0, |(index, _)| index)
}

#[cfg(test)]
#[path = "metric_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "conditioned_metric_tests.rs"]
mod conditioned_tests;

#[cfg(test)]
#[path = "mattes_metric_tests.rs"]
mod mattes_tests;
