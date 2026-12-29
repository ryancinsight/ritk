//! Joint histogram, entropies and Mattes derivative over two [`ParzenAxis`].

use anyhow::{anyhow, Result};
use tyche_core::statistics::information::MAX_HISTOGRAM_CELLS;

use super::{cubic_bspline_weight_derivatives, cubic_bspline_weights, ParzenAxis, ParzenWindow};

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

pub use tyche_core::statistics::information::shannon_entropy;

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
    /// Returns an error if the joint grid exceeds the shared 4 194 304-cell
    /// histogram budget or the storage cannot be reserved.
    pub fn new(fixed: ParzenAxis, moving: ParzenAxis) -> Result<Self> {
        let cells = Self::checked_cells(fixed, moving, 1)?;
        Self::allocate(fixed, moving, cells)
    }

    /// Allocate independent histograms under one shared joint-cell budget.
    ///
    /// # Errors
    /// Returns an error if the aggregate grid exceeds the budget of
    /// [`Self::new`] or the storage cannot be reserved.
    pub fn new_batch(fixed: ParzenAxis, moving: ParzenAxis, count: usize) -> Result<Vec<Self>> {
        let cells = Self::checked_cells(fixed, moving, count)?;
        let mut batch = Vec::new();
        batch.try_reserve_exact(count)?;
        for _ in 0..count {
            batch.push(Self::allocate(fixed, moving, cells)?);
        }
        Ok(batch)
    }

    fn checked_cells(fixed: ParzenAxis, moving: ParzenAxis, count: usize) -> Result<usize> {
        fixed
            .bins()
            .checked_mul(moving.bins())
            .filter(|&cells| cells <= MAX_HISTOGRAM_CELLS / count.max(1))
            .ok_or_else(|| anyhow!("Parzen joint histogram exceeds {MAX_HISTOGRAM_CELLS} cells"))
    }

    fn allocate(fixed: ParzenAxis, moving: ParzenAxis, cells: usize) -> Result<Self> {
        fn zeroed(len: usize) -> Result<Vec<f64>> {
            let mut values = Vec::new();
            values.try_reserve_exact(len)?;
            values.resize(len, 0.0);
            Ok(values)
        }
        Ok(Self {
            fixed,
            moving,
            joint: zeroed(cells)?,
            fixed_marginal: zeroed(fixed.bins())?,
            moving_marginal: zeroed(moving.bins())?,
            mass: 0.0,
        })
    }

    /// Clear the histogram and replace its axis ranges and windows in place.
    ///
    /// # Errors
    /// A change in either bin count leaves the histogram untouched and
    /// returns an error.
    pub fn reset_axes(&mut self, fixed: ParzenAxis, moving: ParzenAxis) -> Result<()> {
        if fixed.bins() != self.fixed.bins() || moving.bins() != self.moving.bins() {
            return Err(anyhow!(
                "cannot change the bin counts of a Parzen histogram"
            ));
        }
        self.fixed = fixed;
        self.moving = moving;
        self.clear();
        Ok(())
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
    #[inline]
    pub fn accumulate(&mut self, fixed: f64, moving: f64) {
        debug_assert!(!fixed.is_nan() && !moving.is_nan());
        if self.fixed.window == ParzenWindow::BoxBSpline
            && self.moving.window == ParzenWindow::CubicBSpline
            && self.fixed.width > 0.0
            && self.moving.width > 0.0
        {
            // One row and four consecutive columns. Use the same coordinate
            // and kernel as taps(), without constructing two dynamic stencils.
            let (row, _, _) = self.fixed.mattes_position(fixed);
            let (column, u, _) = self.moving.mattes_position(moving);
            let start = row * self.moving.bins() + column - 1;
            let joint = &mut self.joint[start..start + 4];
            let marginal = &mut self.moving_marginal[column - 1..column + 3];
            for (i, weight) in cubic_bspline_weights(u).into_iter().enumerate() {
                joint[i] += weight;
                marginal[i] += weight;
            }
            self.fixed_marginal[row] += 1.0;
            self.mass += 1.0;
            return;
        }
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
            fixed_marginal: self.fixed_marginal,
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
    fixed_marginal: Vec<f64>,
    ln_joint: Vec<f64>,
    ln_moving: Vec<f64>,
    mass: f64,
}

impl ParzenLogDensity {
    /// Reuse the joint and both marginal buffers for a new accumulation.
    /// Clears the log probabilities and resets the sample mass to zero.
    #[must_use]
    pub fn into_empty_histogram(self) -> ParzenJointHistogram {
        let mut histogram = ParzenJointHistogram {
            fixed: self.fixed,
            moving: self.moving,
            joint: self.ln_joint,
            fixed_marginal: self.fixed_marginal,
            moving_marginal: self.ln_moving,
            mass: self.mass,
        };
        histogram.clear();
        histogram
    }

    /// Entropy derivatives with respect to the moving value of sample
    /// `(fixed, moving)`, holding the axis intervals fixed.
    ///
    /// With `a_k(i)` and `w_k(j)` the sample's fixed and moving weights,
    /// `∂H(F,M)/∂m_k = −(1/N) Σ_i a_k(i) Σ_j w'_k(j) ln p(i,j)` and
    /// `∂H(M)/∂m_k = −(1/N) Σ_j w'_k(j) ln p_M(j)`; the `+1` of `d(p ln p)`
    /// vanishes because `Σ_j w'_k(j) = 0`. `O(taps)` per call.
    #[must_use]
    #[inline]
    pub fn entropy_derivatives(&self, fixed: f64, moving: f64) -> EntropyDerivatives {
        debug_assert!(!fixed.is_nan() && !moving.is_nan());
        if self.fixed.window == ParzenWindow::BoxBSpline
            && self.moving.window == ParzenWindow::CubicBSpline
            && self.fixed.width > 0.0
            && self.moving.width > 0.0
        {
            // Match accumulate(): a single fixed row and four adjacent moving bins.
            // Keep the slope multiplication and both reduction orders unchanged.
            let (row, _, _) = self.fixed.mattes_position(fixed);
            let (column, u, slope) = self.moving.mattes_position(moving);
            let start = row * self.moving.bins() + column - 1;
            let joint = &self.ln_joint[start..start + 4];
            let marginal = &self.ln_moving[column - 1..column + 3];
            let mut d_moving = 0.0;
            let mut d_joint = 0.0;
            for (i, tap) in cubic_bspline_weight_derivatives(u).into_iter().enumerate() {
                let derivative = tap * slope;
                d_moving += derivative * marginal[i];
                d_joint += derivative * joint[i];
            }
            let scale = -self.mass.recip();
            return EntropyDerivatives {
                moving: scale * d_moving,
                joint: scale * d_joint,
            };
        }
        self.stencil_derivatives(fixed, moving)
    }

    fn stencil_derivatives(&self, fixed: f64, moving: f64) -> EntropyDerivatives {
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

#[cfg(test)]
mod tests {
    use super::{ParzenAxis, ParzenJointHistogram};
    use crate::information::ParzenWindow;

    #[test]
    fn mattes_derivative_matches_full_stencils_at_edges_knots_and_interior() {
        for bins in [5, 17, 32, 65] {
            let fixed = ParzenAxis::new(ParzenWindow::BoxBSpline, bins, -2., 2.).expect("fixed");
            let moving =
                ParzenAxis::new(ParzenWindow::CubicBSpline, bins + 2, -1., 3.).expect("moving");
            let mut histogram = ParzenJointHistogram::new(fixed, moving).expect("histogram");
            for i in 0..1024 {
                histogram.accumulate(f64::from(i % 101) / 25. - 2., f64::from(i % 53) / 13. - 1.);
            }
            let density = histogram.into_log_density();
            for f in [-3., -2., -0.25, 0., 0.125, 2., 3.] {
                for m in (-65..=193).map(|i| f64::from(i) / 64.) {
                    let actual = density.entropy_derivatives(f, m);
                    let reference = density.stencil_derivatives(f, m);
                    assert_eq!(actual.moving.to_bits(), reference.moving.to_bits());
                    assert_eq!(actual.joint.to_bits(), reference.joint.to_bits());
                }
            }
        }
    }

    #[test]
    fn derivative_round_trip_reuses_and_clears_all_buffers() {
        let fixed = ParzenAxis::new(ParzenWindow::BoxBSpline, 8, 0.0, 1.0).expect("fixed");
        let moving = ParzenAxis::new(ParzenWindow::CubicBSpline, 9, 0.0, 1.0).expect("moving");
        let mut histogram = ParzenJointHistogram::new(fixed, moving).expect("histogram");
        histogram.accumulate(0.1, 0.2);
        histogram.accumulate(0.8, 0.9);
        let buffers = |h: &ParzenJointHistogram| {
            [
                h.joint.as_ptr(),
                h.fixed_marginal.as_ptr(),
                h.moving_marginal.as_ptr(),
            ]
        };
        let before = buffers(&histogram);
        assert!(histogram.reset_axes(moving, fixed).is_err());
        assert_eq!(histogram.mass(), 2.0);
        let recycled = histogram.into_log_density().into_empty_histogram();
        assert_eq!(buffers(&recycled), before);
        assert_eq!(recycled.mass(), 0.0);
        assert!(recycled.joint.iter().all(|&x| x == 0.0));
        assert!(recycled.fixed_marginal().iter().all(|&x| x == 0.0));
        assert!(recycled.moving_marginal().iter().all(|&x| x == 0.0));
    }
}
