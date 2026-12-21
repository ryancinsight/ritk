//! Analytic derivative of [`MutualInformationMetric`] with respect to each
//! moving sample.

use ritk_statistics::information::parzen::ParzenEntropies;

use super::{MutualInformationMetric, NmiNormalization};
use crate::classical::error::{RegistrationError, Result};

impl MutualInformationMetric {
    /// Evaluate the metric and write `derivative[k] = ∂value/∂moving[k]`.
    ///
    /// The entropy derivatives come from the moving Parzen window's analytic
    /// derivative (Mattes et al. 2003 eq. 12), chained through the configured
    /// normalization:
    ///
    /// - [`NmiNormalization::MeanEntropy`], `S = 2I/D` with `D = H(F)+H(M)`:
    ///   `S' = 2(I'·D − I·H(M)')/D²`;
    /// - [`NmiNormalization::JointEntropy`], `N = D/H(F,M)`:
    ///   `N' = (H(M)'·H(F,M) − D·H(F,M)')/H(F,M)²`;
    ///
    /// where `I' = H(M)' − H(F,M)'` because `H(F)` does not depend on the
    /// moving image. The intensity intervals are held fixed while
    /// differentiating (as ITK holds them for an iteration), so with derived
    /// ranges the derivative of an extreme sample is one-sided. Unselected
    /// samples receive zero, as do all samples where the normalization's
    /// denominator vanishes. With [`super::HistogramEstimator::MattesCubicBSpline`]
    /// the metric is `C²` in each sample; with
    /// [`super::HistogramEstimator::MovingLinearPartialVolume`] it is piecewise
    /// smooth; with [`super::HistogramEstimator::Discrete`] the derivative is zero.
    ///
    /// Chain with the moving-image gradient and the transform Jacobian for a
    /// parameter gradient. Costs one histogram pass plus `O(samples × 4)`, with
    /// no per-sample allocation.
    ///
    /// # Errors
    ///
    /// As [`Self::compute_masked_samples`], and when `derivative.len()` differs
    /// from the sample count.
    pub fn value_and_moving_derivative(
        &self,
        fixed: &[f64],
        moving: &[f64],
        mask: Option<&[bool]>,
        derivative: &mut [f64],
    ) -> Result<f64> {
        if derivative.len() != moving.len() {
            return Err(RegistrationError::InvalidInput(format!(
                "mutual-information derivative length {} differs from sample length {}",
                derivative.len(),
                moving.len()
            )));
        }
        let (histogram, fixed_resolved, moving_resolved) = self.histogram(fixed, moving, mask)?;
        let entropies = histogram.entropies();
        let value = self.normalize(&histogram, entropies, fixed_resolved, moving_resolved);
        let ParzenEntropies {
            fixed: h_fixed,
            moving: h_moving,
            joint: h_joint,
        } = entropies;
        let sum = h_fixed + h_moving;
        let information = sum - h_joint;
        let density = histogram.into_log_density();
        for (index, slot) in derivative.iter_mut().enumerate() {
            *slot = 0.0;
            if mask.is_some_and(|selection| !selection[index]) {
                continue;
            }
            let d = density.entropy_derivatives(fixed[index], moving[index]);
            *slot = match self.normalization {
                NmiNormalization::MeanEntropy if sum > 0.0 => {
                    2.0 * (d.mutual_information() * sum - information * d.moving) / (sum * sum)
                }
                NmiNormalization::JointEntropy if h_joint > 0.0 => {
                    (d.moving * h_joint - sum * d.joint) / (h_joint * h_joint)
                }
                _ => 0.0,
            };
        }
        Ok(value)
    }
}
