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
}

/// Moments and extrema of the selected pixels, in their original intensity units.
#[derive(Debug, Clone, Copy)]
pub struct IntensitySummary {
    pub mean: f64,
    pub standard_deviation: f64,
    pub min: f32,
    pub max: f32,
}

impl Default for IntensityPopulation {
    fn default() -> Self {
        Self {
            moments: CheckedMoments::new(),
            invalid: false,
            min: f32::INFINITY,
            max: f32::NEG_INFINITY,
        }
    }
}

impl IntensityPopulation {
    /// Include one stored modality intensity. A rejected sample poisons the
    /// summary rather than silently changing the selected population.
    pub fn push(&mut self, sample: f32) {
        self.invalid |= self.moments.update(f64::from(sample)).is_err();
        self.min = self.min.min(sample);
        self.max = self.max.max(sample);
    }

    /// Report mean, extrema, and population SD, or none for an empty selection.
    /// An invalid selection reports NaN for its mean and standard deviation.
    #[must_use]
    pub fn summary(self) -> Option<IntensitySummary> {
        if self.moments.is_empty() && !self.invalid {
            return None;
        }
        let (mean, standard_deviation) = if self.invalid {
            (f64::NAN, f64::NAN)
        } else {
            (
                self.moments.mean().unwrap_or(f64::NAN),
                self.moments
                    .standard_deviation::<PopulationVariance>()
                    .unwrap_or(f64::NAN),
            )
        };
        Some(IntensitySummary {
            mean,
            standard_deviation,
            min: self.min,
            max: self.max,
        })
    }
}
