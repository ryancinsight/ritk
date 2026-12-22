//! Joint histogram, entropies and Mattes derivative over two [`ParzenAxis`].

use anyhow::{anyhow, Result};
use tyche_core::statistics::information::MAX_HISTOGRAM_CELLS;

use super::ParzenAxis;

/// Marginal and joint Shannon entropies (nats) of a Parzen joint histogram.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParzenEntropies {
    /// `H(F)`.
    pub fixed: f64,
    /// `H(M)`.
    pub moving: f64,
    /// `H(F, M)`.
    pub joint: f64,
}

/// Shannon entropy `−Σ (c/mass) ln(c/mass)` of unnormalised bin masses.
#[must_use]
pub fn shannon_entropy(counts: &[f64], mass: f64) -> f64 {
    counts
        .iter()
        .copied()
        .filter(|&count| count > 0.0)
        .map(|count| {
            let probability = count / mass;
            -probability * probability.ln()
        })
        .sum()
}

/// Fixed × moving joint histogram built with a Parzen window per axis.
///
/// Row-major with the fixed bin as the row. Storage is allocated once in
/// [`Self::new`]; [`Self::clear`] reuses it.
#[derive(Debug, Clone)]
pub struct ParzenJointHistogram {
    fixed: ParzenAxis,
    moving: ParzenAxis,
    joint: Vec<f64>,
    fixed_marginal: Vec<f64>,
    moving_marginal: Vec<f64>,
    mass: f64,
}

impl ParzenJointHistogram {
    /// Allocate an empty histogram for the two axes.
    ///
    /// # Errors
    /// Returns an error when `fixed.bins() × moving.bins()` exceeds the
    /// 4 194 304-cell histogram budget shared with the hard-binned estimators.
    pub fn new(fixed: ParzenAxis, moving: ParzenAxis) -> Result<Self> {
        let cells = fixed
            .bins()
            .checked_mul(moving.bins())
            .filter(|&count| count <= MAX_HISTOGRAM_CELLS)
            .ok_or_else(|| anyhow!("Parzen joint histogram exceeds {MAX_HISTOGRAM_CELLS} cells"))?;
        Ok(Self {
            fixed,
            moving,
            joint: vec![0.0; cells],
            fixed_marginal: vec![0.0; fixed.bins()],
            moving_marginal: vec![0.0; moving.bins()],
            mass: 0.0,
        })
    }

    /// Reset every bin to zero, keeping the storage.
    pub fn clear(&mut self) {
        self.joint.fill(0.0);
        self.fixed_marginal.fill(0.0);
        self.moving_marginal.fill(0.0);
        self.mass = 0.0;
    }

    /// Add one `(fixed, moving)` sample with unit mass.
    ///
    /// Neither value may be NaN (see [`ParzenAxis::taps`]); callers validate
    /// samples once up front rather than per accumulation.
    pub fn accumulate(&mut self, fixed: f64, moving: f64) {
        let fixed_taps = self.fixed.weights(fixed);
        let moving_taps = self.moving.weights(moving);
        let stride = self.moving.bins();
        for (fixed_bin, fixed_weight, _) in fixed_taps.iter() {
            self.fixed_marginal[fixed_bin] += fixed_weight;
            let start = fixed_bin * stride + moving_taps.first;
            let row = &mut self.joint[start..start + moving_taps.len];
            for (cell, &moving_weight) in row.iter_mut().zip(&moving_taps.weights) {
                *cell += fixed_weight * moving_weight;
            }
        }
        for (moving_bin, moving_weight, _) in moving_taps.iter() {
            self.moving_marginal[moving_bin] += moving_weight;
        }
        self.mass += 1.0;
    }

    /// Number of accumulated samples.
    #[must_use]
    pub fn mass(&self) -> f64 {
        self.mass
    }

    /// Unnormalised fixed marginal.
    #[must_use]
    pub fn fixed_marginal(&self) -> &[f64] {
        &self.fixed_marginal
    }

    /// Unnormalised moving marginal.
    #[must_use]
    pub fn moving_marginal(&self) -> &[f64] {
        &self.moving_marginal
    }

    /// `H(F)`, `H(M)` and `H(F, M)` of the normalised histogram.
    #[must_use]
    pub fn entropies(&self) -> ParzenEntropies {
        ParzenEntropies {
            fixed: shannon_entropy(&self.fixed_marginal, self.mass),
            moving: shannon_entropy(&self.moving_marginal, self.mass),
            joint: shannon_entropy(&self.joint, self.mass),
        }
    }

    /// `I(F; M) = Σ p ln(p / (p_F p_M))`, summed directly as ITK's
    /// `MattesMutualInformationImageToImageMetricv4::GetValue` does, which
    /// avoids the cancellation of `H(F) + H(M) − H(F, M)`.
    #[must_use]
    pub fn mutual_information(&self) -> f64 {
        let stride = self.moving.bins();
        let mut sum = 0.0;
        for (row, &fixed_count) in self.joint.chunks_exact(stride).zip(&self.fixed_marginal) {
            if fixed_count <= 0.0 {
                continue;
            }
            for (&joint_count, &moving_count) in row.iter().zip(&self.moving_marginal) {
                if joint_count > 0.0 {
                    let p = joint_count / self.mass;
                    sum += p * (joint_count * self.mass / (fixed_count * moving_count)).ln();
                }
            }
        }
        sum
    }

    /// Replace the bin masses with their log-probabilities for derivative
    /// evaluation, reusing the storage.
    #[must_use]
    pub fn into_log_density(mut self) -> ParzenLogDensity {
        let mass = self.mass;
        let to_log = |count: &mut f64| {
            *count = if *count > 0.0 {
                (*count / mass).ln()
            } else {
                0.0
            };
        };
        self.joint.iter_mut().for_each(to_log);
        self.moving_marginal.iter_mut().for_each(to_log);
        ParzenLogDensity {
            fixed: self.fixed,
            moving: self.moving,
            ln_joint: self.joint,
            ln_moving: self.moving_marginal,
            mass,
        }
    }
}

/// Per-sample derivatives of the moving and joint entropies.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EntropyDerivatives {
    /// `∂H(M)/∂m_k`.
    pub moving: f64,
    /// `∂H(F, M)/∂m_k`.
    pub joint: f64,
}

impl EntropyDerivatives {
    /// `∂I/∂m_k = ∂H(M)/∂m_k − ∂H(F, M)/∂m_k` (`H(F)` does not depend on the
    /// moving image).
    #[must_use]
    pub fn mutual_information(&self) -> f64 {
        self.moving - self.joint
    }
}

/// Log-probability tables of a finished [`ParzenJointHistogram`], for the
/// analytic derivative with respect to each moving sample (Mattes 2003 eq. 12).
#[derive(Debug, Clone)]
pub struct ParzenLogDensity {
    fixed: ParzenAxis,
    moving: ParzenAxis,
    ln_joint: Vec<f64>,
    ln_moving: Vec<f64>,
    mass: f64,
}

impl ParzenLogDensity {
    /// Entropy derivatives with respect to the moving value of sample
    /// `(fixed, moving)`, holding the axis intervals fixed.
    ///
    /// With `a_k(i)` and `w_k(j)` the sample's fixed and moving weights,
    /// `∂H(F,M)/∂m_k = −(1/N) Σ_i a_k(i) Σ_j w'_k(j) ln p(i,j)` and
    /// `∂H(M)/∂m_k = −(1/N) Σ_j w'_k(j) ln p_M(j)`; the `+1` of `d(p ln p)`
    /// vanishes because `Σ_j w'_k(j) = 0`. `O(taps)` per call.
    #[must_use]
    pub fn entropy_derivatives(&self, fixed: f64, moving: f64) -> EntropyDerivatives {
        let fixed_taps = self.fixed.taps(fixed);
        let moving_taps = self.moving.taps(moving);
        let stride = self.moving.bins();
        let scale = -self.mass.recip();
        let mut d_moving = 0.0;
        for (bin, _, derivative) in moving_taps.iter() {
            d_moving += derivative * self.ln_moving[bin];
        }
        let mut d_joint = 0.0;
        for (fixed_bin, fixed_weight, _) in fixed_taps.iter() {
            let row = fixed_bin * stride;
            let mut inner = 0.0;
            for (bin, _, derivative) in moving_taps.iter() {
                inner += derivative * self.ln_joint[row + bin];
            }
            d_joint += fixed_weight * inner;
        }
        EntropyDerivatives {
            moving: scale * d_moving,
            joint: scale * d_joint,
        }
    }
}
