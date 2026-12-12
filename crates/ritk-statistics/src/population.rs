//! Streaming population statistics for selected image intensities.

use tyche_core::statistics::{CheckedMoments, PopulationVariance};

/// Single-pass population summary for image samples. Geometry and sample
/// admission remain the caller's responsibility.
#[derive(Debug)]
pub struct IntensityPopulation {
    moments: CheckedMoments<f64>,
    invalid: bool,
    min: f32,
    max: f32,
    excluded: usize,
}

/// Moments and extrema of the selected pixels, in their original intensity units.
///
/// `count` is the number of admitted samples. `excluded` is a plain count of
/// samples the caller refused, not a physical quantity.
#[derive(Debug, Clone, Copy)]
pub struct IntensitySummary {
    pub mean: f64,
    pub standard_deviation: f64,
    pub min: f32,
    pub max: f32,
    pub count: usize,
    pub excluded: usize,
}

impl Default for IntensityPopulation {
    fn default() -> Self {
        Self {
            moments: CheckedMoments::new(),
            invalid: false,
            min: f32::INFINITY,
            max: f32::NEG_INFINITY,
            excluded: 0,
        }
    }
}

impl IntensityPopulation {
    /// Include one stored modality intensity. A rejected sample poisons the
    /// summary rather than silently changing the selected population.
    pub fn push(&mut self, sample: f32) {
        self.push_if(sample, true);
    }

    /// Admit `sample` when `admit` is true. A refused sample increments the
    /// excluded count and does not enter the moments or extrema.
    pub fn push_if(&mut self, sample: f32, admit: bool) {
        if !admit {
            self.excluded = self.excluded.saturating_add(1);
            return;
        }
        self.invalid |= self.moments.update(f64::from(sample)).is_err();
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
    pub fn summary(self) -> Option<IntensitySummary> {
        if self.moments.is_empty() && !self.invalid && self.excluded == 0 {
            return None;
        }
        let count = usize::try_from(self.moments.count()).unwrap_or(usize::MAX);
        let (mean, standard_deviation, min, max) = if self.moments.is_empty() {
            (f64::NAN, f64::NAN, f32::NAN, f32::NAN)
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
        Some(IntensitySummary {
            mean,
            standard_deviation,
            min,
            max,
            count,
            excluded: self.excluded,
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
}
