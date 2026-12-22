//! How the Gaussian-weighted samples in the window become one value: the
//! type parameter `R` of [`GaussianInterpolator<D, R>`](super::GaussianInterpolator).

use super::kernel::GaussianAccumulate;

mod sealed {
    /// Seals [`GaussianReduce`](super::GaussianReduce) and names the
    /// per-point accumulator of each reduction.
    pub trait Sealed {
        type Accumulator: super::GaussianAccumulate;
    }
}

/// A reduction of the Gaussian-weighted window: [`WeightedMean`] (ITK
/// `GaussianInterpolateImageFunction`) or [`LabelVote`] (ITK
/// `LabelImageGaussianInterpolateImageFunction`). Sealed.
pub trait GaussianReduce:
    sealed::Sealed + Copy + Default + std::fmt::Debug + PartialEq + Send + Sync + 'static
{
}

/// Normalised weighted mean `Σ w_i f_i / Σ w_i` (ITK `sum_me / sum_m`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct WeightedMean;

/// Label with the largest summed weight. Ties go to the label whose running
/// sum first reached the maximum in raster order (x fastest), as ITK's strict
/// `wtest > wmax` update does.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct LabelVote;

impl sealed::Sealed for WeightedMean {
    type Accumulator = WeightedMeanSums;
}
impl GaussianReduce for WeightedMean {}

impl sealed::Sealed for LabelVote {
    type Accumulator = LabelVoteSums;
}
impl GaussianReduce for LabelVote {}

/// [`WeightedMean`]'s running sums.
#[derive(Default)]
pub struct WeightedMeanSums {
    sum_value: f64,
    sum_weight: f64,
}

impl GaussianAccumulate for WeightedMeanSums {
    fn reset(&mut self) {
        *self = Self::default();
    }

    fn add(&mut self, value: f32, weight: f64) {
        self.sum_value += f64::from(value) * weight;
        self.sum_weight += weight;
    }

    fn finish(&self) -> f32 {
        if self.sum_weight > 0.0 {
            (self.sum_value / self.sum_weight) as f32
        } else {
            0.0
        }
    }
}

/// [`LabelVote`]'s per-label weight sums with ITK's running maximum.
#[derive(Default)]
pub struct LabelVoteSums {
    /// `(label bits, summed weight)`; `-0.0` is stored as `0.0`.
    sums: Vec<(u32, f64)>,
    best_weight: f64,
    best_label: f32,
}

impl GaussianAccumulate for LabelVoteSums {
    fn reset(&mut self) {
        self.sums.clear();
        self.best_weight = 0.0;
        self.best_label = 0.0;
    }

    fn add(&mut self, value: f32, weight: f64) {
        let label = if value == 0.0 { 0.0f32 } else { value };
        let bits = label.to_bits();
        let sum = match self.sums.iter_mut().find(|(key, _)| *key == bits) {
            Some((_, sum)) => {
                *sum += weight;
                *sum
            }
            None => {
                self.sums.push((bits, weight));
                weight
            }
        };
        if sum > self.best_weight {
            self.best_weight = sum;
            self.best_label = label;
        }
    }

    fn finish(&self) -> f32 {
        self.best_label
    }
}
