//! Stable explicit-Euler steps on a grid of any spacing.

use anyhow::{bail, Result};

/// Most sub-steps one iteration may be split into. That many already smooth a
/// volume with a standard deviation of 18 voxels, `√(2 · 1024 / 6)`, so asking
/// for more is a wrong unit far more often than a wish to wait.
const MAX_SUB_STEPS: f64 = 1024.0;

/// How one iteration of an explicit scheme advances by its time step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StableSteps {
    /// Euler steps to take per iteration.
    pub count: usize,
    /// Length of each.
    pub dt: f64,
}

impl StableSteps {
    /// Split `time_step` so that explicit diffusion stays stable (#1215).
    ///
    /// The filters take second differences divided by the squared spacing, so
    /// the largest stable step shrinks with the voxels:
    ///
    /// ```text
    /// dt ≤ 1 / (2 · Σ_a 1/h_a²)      over the axes with more than one voxel
    /// ```
    ///
    /// For Perona–Malik diffusion, whose conductance is at most 1, each new value
    /// is then a weighted mean of old ones.
    ///
    /// A longer step is taken as several equal ones rather than cut short, so an
    /// image is smoothed for the time asked for whatever its spacing. A step
    /// within the bound is taken as it is.
    ///
    /// # Errors
    ///
    /// If the step is negative or not finite, or needs more than 1024 parts. The
    /// default step of 0.0625 mm² does below a spacing of about 0.02 mm.
    pub(crate) fn new(time_step: f64, dims: [usize; 3], spacing: [f64; 3]) -> Result<Self> {
        Self::at_rate(time_step, axis_rates(dims, spacing).sum())
    }

    /// As [`Self::new`], for curvature flow `∂I/∂t = ΔI − I_nn`, which allows a longer
    /// step because it does not diffuse along the gradient `n`:
    ///
    /// ```text
    /// dt ≤ 1 / (2 · (Σ_a 1/h_a² − min_a 1/h_a²))
    /// ```
    ///
    /// With frozen coefficients its symbol lies between 0 and four times that
    /// difference, which it reaches for a checkerboard with `n` along the axis of the
    /// largest spacing. Euler is stable while `dt` times the symbol is at most 2. On
    /// noise with equal spacings, ITK's `CurvatureFlowImageFilter` decays at this
    /// limit and grows 10 % above it.
    pub(crate) fn for_curvature_flow(
        time_step: f64,
        dims: [usize; 3],
        spacing: [f64; 3],
    ) -> Result<Self> {
        let rates = || axis_rates(dims, spacing).enumerate();
        let smallest = rates().min_by(|a, b| a.1.total_cmp(&b.1));
        let smallest = smallest.map(|(axis, _)| axis);
        // Left out of the sum rather than subtracted, because the sum may be infinite.
        let others = rates().filter(|(axis, _)| Some(*axis) != smallest);
        Self::at_rate(time_step, others.map(|(_, rate)| rate).sum())
    }

    /// Split `time_step` into the fewest equal parts no longer than `1 / rate`.
    ///
    /// `rate` is half the largest symbol of the scheme: the sum of the weights that
    /// one update takes from a value, per unit of time, for a scheme that averages.
    ///
    /// # Errors
    ///
    /// If the step is negative or not finite, or needs more than 1024 parts.
    pub fn at_rate(time_step: f64, rate: f64) -> Result<Self> {
        if !(time_step.is_finite() && time_step >= 0.0) {
            bail!("time step must be finite and not negative, got {time_step}");
        }
        let parts = (time_step * rate).ceil();
        if parts.is_nan() || parts > MAX_SUB_STEPS {
            bail!(
                "time step {time_step} is {parts:.0} times the stable step {:.3e} on this voxel \
                 spacing; at most {MAX_SUB_STEPS} parts are taken",
                rate.recip()
            );
        }
        let parts = parts.max(1.0);
        Ok(Self {
            count: parts as usize,
            dt: time_step / parts,
        })
    }
}

/// `2/h²` for each axis with more than one voxel.
fn axis_rates(dims: [usize; 3], spacing: [f64; 3]) -> impl Iterator<Item = f64> {
    let axes = dims.into_iter().zip(spacing);
    axes.filter(|(extent, _)| *extent > 1)
        .map(|(_, h)| 2.0 / (h * h))
}

#[cfg(test)]
mod tests {
    use super::StableSteps;

    fn steps(time_step: f64, dims: [usize; 3], h: [f64; 3]) -> (usize, f64) {
        let steps = StableSteps::new(time_step, dims, h).expect("splittable");
        (steps.count, steps.dt)
    }

    #[test]
    fn a_stable_step_is_kept_and_a_long_one_is_split() {
        assert_eq!(steps(0.0625, [9; 3], [1.0; 3]), (1, 0.0625));
        // Bound 1/24 at 0.5 mm: two parts. Together they are the requested time.
        assert_eq!(steps(0.0625, [9; 3], [0.5; 3]), (2, 0.03125));
        let (count, dt) = steps(0.0625, [9; 3], [0.4, 0.3, 0.3]);
        let bound = 0.5 / (1.0 / 0.16 + 2.0 / 0.09);
        assert!(dt <= bound && (dt * count as f64 - 0.0625).abs() < 1e-15);
        assert!(
            0.0625 / (count - 1) as f64 > bound,
            "no more parts than needed"
        );
    }

    #[test]
    fn an_axis_with_one_voxel_does_not_limit_the_step() {
        assert_eq!(steps(0.25, [1, 9, 9], [0.01, 1.0, 1.0]), (1, 0.25));
    }

    #[test]
    fn curvature_flow_allows_a_longer_step() {
        let parts = |time_step, dims, h| {
            let steps = StableSteps::for_curvature_flow(time_step, dims, h);
            steps.expect("splittable").count
        };
        assert_eq!(parts(0.25, [9; 3], [1.0; 3]), 1);
        assert_eq!(parts(0.2501, [9; 3], [1.0; 3]), 2);
        // Diffusion within the image plane remains: 1/(2·(1/0.25 + 1/0.25)).
        assert_eq!(parts(0.0625, [9; 3], [3.0, 0.5, 0.5]), 1);
        assert_eq!(parts(0.063, [9; 3], [3.0, 0.5, 0.5]), 2);
        // Along a single line of voxels every level set is flat.
        assert_eq!(parts(10.0, [1, 1, 9], [1.0; 3]), 1);
        // A spacing of zero or NaN is still an error.
        for h in [[0.0; 3], [0.0, 1.0, 1.0], [1.0, f64::NAN, 1.0]] {
            assert!(StableSteps::for_curvature_flow(0.1, [9; 3], h).is_err());
        }
    }

    #[test]
    fn unusable_steps_are_errors() {
        for bad in [f64::NAN, f64::INFINITY, -0.1] {
            assert!(StableSteps::new(bad, [9; 3], [1.0; 3]).is_err());
        }
        // A micrometre grid read as millimetres.
        assert!(StableSteps::new(0.0625, [9; 3], [0.001; 3]).is_err());
        assert!(StableSteps::new(0.0625, [9; 3], [0.0; 3]).is_err());
    }
}
