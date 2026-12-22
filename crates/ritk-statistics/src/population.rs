//! Streaming population statistics for selected image intensities.

use tyche_core::statistics::{CheckedMoments, PopulationVariance};

/// Single-pass population summary for double-precision image samples. Geometry and sample
/// admission remain the caller's responsibility.
#[derive(Debug)]
pub struct IntensityPopulation64 {
    moments: CheckedMoments<f64>,
    invalid: bool,
    min: f64,
    max: f64,
    excluded: usize,
}

/// Moments and extrema of the selected pixels, in their original intensity units.
///
/// `count` is the number of admitted samples. `excluded` is a plain count of
/// samples the caller refused, not a physical quantity.
#[derive(Debug, Clone, Copy)]
pub struct IntensitySummary64 {
    pub mean: f64,
    pub standard_deviation: f64,
    pub min: f64,
    pub max: f64,
    pub count: usize,
    pub excluded: usize,
}

impl Default for IntensityPopulation64 {
    fn default() -> Self {
        Self {
            moments: CheckedMoments::new(),
            invalid: false,
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
            excluded: 0,
        }
    }
}

impl IntensityPopulation64 {
    /// Include one calibrated intensity without narrowing. A rejected sample poisons the
    /// summary rather than silently changing the selected population.
    pub fn push(&mut self, sample: f64) {
        self.push_if(sample, true);
    }

    /// Admit `sample` when `admit` is true. A refused sample increments the
    /// excluded count and does not enter the moments or extrema.
    pub fn push_if(&mut self, sample: f64, admit: bool) {
        if !admit {
            self.excluded = self.excluded.saturating_add(1);
            return;
        }
        self.invalid |= self.moments.update(sample).is_err();
        self.min = self.min.min(sample);
        self.max = self.max.max(sample);
    }

    /// Number of samples refused by [`Self::push_if`].
    #[must_use]
    pub const fn excluded(&self) -> usize {
        self.excluded
    }

    /// Whether an admitted sample was rejected by the moment accumulator.
    #[must_use]
    pub const fn is_invalid(&self) -> bool {
        self.invalid
    }

    /// Report mean, extrema, and population SD, or none for an empty selection.
    /// An invalid selection reports NaN for its mean and standard deviation.
    /// A selection whose every sample was excluded still reports that count.
    #[must_use]
    pub fn summary(self) -> Option<IntensitySummary64> {
        if self.moments.is_empty() && !self.invalid && self.excluded == 0 {
            return None;
        }
        let count = usize::try_from(self.moments.count()).unwrap_or(usize::MAX);
        let (mean, standard_deviation, min, max) = if self.moments.is_empty() {
            (f64::NAN, f64::NAN, f64::NAN, f64::NAN)
        } else if self.invalid {
            (f64::NAN, f64::NAN, self.min, self.max)
        } else {
            (
                self.moments.mean().unwrap_or(f64::NAN),
                self.moments
                    .standard_deviation::<PopulationVariance>()
                    .unwrap_or(f64::NAN),
                self.min,
                self.max,
            )
        };
        Some(IntensitySummary64 {
            mean,
            standard_deviation,
            min,
            max,
            count,
            excluded: self.excluded,
        })
    }
}

/// Single-pass population summary for stored f32 image samples.
/// Geometry and sample admission remain the caller's responsibility.
#[derive(Debug, Default)]
pub struct IntensityPopulation {
    inner: IntensityPopulation64,
}

/// Moments and extrema of selected stored pixels in their original units.
#[derive(Debug, Clone, Copy)]
pub struct IntensitySummary {
    pub mean: f64,
    pub standard_deviation: f64,
    pub min: f32,
    pub max: f32,
    pub count: usize,
    pub excluded: usize,
}

impl IntensityPopulation {
    /// Include one stored modality intensity.
    pub fn push(&mut self, sample: f32) {
        self.push_if(sample, true);
    }

    /// Refused samples increment the excluded count without entering moments.
    pub fn push_if(&mut self, sample: f32, admit: bool) {
        self.inner.push_if(f64::from(sample), admit);
    }

    /// Number of samples refused by [`Self::push_if`].
    #[must_use]
    pub const fn excluded(&self) -> usize {
        self.inner.excluded()
    }

    /// Whether an admitted sample was rejected by the moment accumulator.
    #[must_use]
    pub const fn is_invalid(&self) -> bool {
        self.inner.is_invalid()
    }

    /// Report population moments and extrema with the existing f32 API.
    #[must_use]
    pub fn summary(self) -> Option<IntensitySummary> {
        let summary = self.inner.summary()?;
        Some(IntensitySummary {
            mean: summary.mean,
            standard_deviation: summary.standard_deviation,
            min: summary.min as f32,
            max: summary.max as f32,
            count: summary.count,
            excluded: summary.excluded,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn push_if_keeps_padding_out_of_moments_and_reports_the_exclusion() {
        let mut population = IntensityPopulation::default();
        population.push_if(-3024.0, false);
        population.push_if(10.0, true);
        population.push_if(-3024.0, false);
        population.push_if(30.0, true);
        let summary = population.summary().expect("admitted samples");
        assert_eq!(summary.count, 2);
        assert_eq!(summary.excluded, 2);
        assert_eq!(summary.mean, 20.0);
        assert_eq!(summary.min, 10.0);
        assert_eq!(summary.max, 30.0);
        assert!(summary.standard_deviation > 0.0);
    }

    #[test]
    fn calibrated_population_preserves_sub_f32_resolution() {
        let delta = 1.0 / 1_073_741_824.0;
        let lo = 1.0 + delta;
        let hi = 1.0 + 3.0 * delta;
        let mut population = IntensityPopulation64::default();
        population.push(lo);
        population.push_if(f64::NAN, false);
        population.push(hi);
        let summary = population.summary().expect("calibrated samples");
        assert_eq!(summary.count, 2);
        assert_eq!(summary.excluded, 1);
        assert_eq!(summary.min, lo);
        assert_eq!(summary.max, hi);
        assert_eq!(summary.mean, 1.0 + 2.0 * delta);
        assert_eq!(summary.standard_deviation, delta);
    }

    #[test]
    fn calibrated_population_distinguishes_empty_excluded_and_invalid() {
        assert!(IntensityPopulation64::default().summary().is_none());
        let mut population = IntensityPopulation64::default();
        population.push_if(f64::NAN, false);
        let summary = population.summary().expect("excluded sample");
        assert_eq!(summary.count, 0);
        assert_eq!(summary.excluded, 1);
        assert!(summary.mean.is_nan());
        assert!(summary.min.is_nan());
        assert!(summary.max.is_nan());

        let mut population = IntensityPopulation64::default();
        population.push(2.0);
        population.push(f64::INFINITY);
        assert!(population.is_invalid());
        let summary = population.summary().expect("invalid population");
        assert!(summary.mean.is_nan());
        assert!(summary.standard_deviation.is_nan());
    }
}
