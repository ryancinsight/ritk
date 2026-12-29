//! The least-squares problem of the NODDI fit, inside the model's physical limits.
//!
//! Free water enters the signal linearly. For any neurite density, dispersion and
//! axis its best share in `[0, 1]` therefore has a closed form, and the solver only
//! searches over the other four parameters. Fitting without the limits and clamping
//! the result instead returns the parameters of a model that does not exist, such
//! as one with a negative share of free water.

use coeus_optim::{LeastSquaresProblem, ProblemError};

use super::watson::Watson;
use super::{dot3, odi_to_kappa};

/// Neurite density, dispersion index, and two offsets of the axis.
pub(super) const PARAMETERS: usize = 4;

/// Limits of the neurite density and of the dispersion index, beyond which the
/// bundle is a line or uniform.
const LIMITS: [[f64; 2]; 2] = [[0.0, 1.0], [0.005, 0.995]];

/// One diffusion-weighted measurement.
pub(super) struct Sample {
    pub(super) gradient: [f64; 3],
    pub(super) b_d_parallel: f64,
    /// Signal of free water, as a share of `S₀`.
    pub(super) water: f64,
    /// Measured signal, as a share of `S₀`.
    pub(super) signal: f64,
}

/// Fits the neurite density, the dispersion index, and an axis `μ₀ + α·e₁ + β·e₂`,
/// which has no pole near the start.
///
/// A trial beyond a limit is evaluated at the limit. A parameter there is held, by
/// a Jacobian column of zeros, while the misfit pushes it outwards, so the solver
/// goes on in the others.
pub(super) struct NoddiProblem {
    samples: Vec<Sample>,
    /// The starting axis `μ₀` and two unit vectors across it.
    frame: [[f64; 3]; 3],
}

/// Physical parameters without free water.
pub(super) struct Tissue {
    pub(super) f_intra: f64,
    pub(super) odi: f64,
    pub(super) axis: [f64; 3],
}

impl NoddiProblem {
    /// `axis` is the unit vector to search around.
    pub(super) fn new(samples: Vec<Sample>, axis: [f64; 3]) -> Self {
        let smallest = (0..3).fold(0, |best, i| {
            if axis[i].abs() < axis[best].abs() {
                i
            } else {
                best
            }
        });
        let mut helper = [0.0; 3];
        helper[smallest] = 1.0;
        let first = unit(cross(axis, helper));
        Self {
            samples,
            frame: [axis, first, cross(axis, first)],
        }
    }

    /// The parameters with the limited ones moved to their limits.
    pub(super) fn limited(parameters: &[f64]) -> [f64; PARAMETERS] {
        let mut limited: [f64; PARAMETERS] = std::array::from_fn(|i| parameters[i]);
        for (value, [low, high]) in limited.iter_mut().zip(LIMITS) {
            *value = value.clamp(low, high);
        }
        limited
    }

    pub(super) fn tissue(&self, parameters: &[f64]) -> Tissue {
        let [f_intra, odi, ..] = Self::limited(parameters);
        Tissue {
            f_intra,
            odi,
            axis: unit(self.offset_axis(parameters)),
        }
    }

    fn offset_axis(&self, parameters: &[f64]) -> [f64; 3] {
        let [axis, first, second] = self.frame;
        std::array::from_fn(|i| axis[i] + parameters[2] * first[i] + parameters[3] * second[i])
    }

    /// Share of free water that fits best with these tissue signals, before it is
    /// limited to `[0, 1]`.
    fn unlimited_water(&self, tissue: &[f64]) -> f64 {
        let (mut slope, mut curvature) = (0.0, 0.0);
        for (sample, tissue) in self.samples.iter().zip(tissue) {
            let difference = sample.water - tissue;
            slope += difference * (sample.signal - tissue);
            curvature += difference * difference;
        }
        if curvature > 0.0 {
            slope / curvature
        } else {
            0.0
        }
    }

    fn signals(&self, watson: &Watson, f_intra: f64) -> Vec<f64> {
        let signal = |sample: &Sample| {
            let sticks = watson.sticks(sample.b_d_parallel, sample.gradient);
            let hindered = watson.hindered(sample.b_d_parallel, sample.gradient, f_intra);
            f_intra * sticks + (1.0 - f_intra) * hindered
        };
        self.samples.iter().map(signal).collect()
    }

    /// Best share of free water at the given parameters.
    pub(super) fn free_water(&self, parameters: &[f64]) -> f64 {
        let tissue = self.tissue(parameters);
        let watson = Watson::new(tissue.axis, odi_to_kappa(tissue.odi));
        self.unlimited_water(&self.signals(&watson, tissue.f_intra))
            .clamp(0.0, 1.0)
    }

    /// Parameters to start from: the best of 20 pairs of neurite density and
    /// dispersion along the starting axis.
    pub(super) fn start(&self) -> [f64; PARAMETERS] {
        let mut best = (f64::INFINITY, [0.0; 2]);
        for odi in [0.03, 0.12, 0.3, 0.7] {
            let watson = Watson::new(self.frame[0], odi_to_kappa(odi));
            let sticks: Vec<_> = self
                .samples
                .iter()
                .map(|sample| watson.sticks(sample.b_d_parallel, sample.gradient))
                .collect();
            for f_intra in [0.15, 0.35, 0.55, 0.75, 0.95] {
                let tissue: Vec<_> = self
                    .samples
                    .iter()
                    .zip(&sticks)
                    .map(|(sample, sticks)| {
                        let hindered =
                            watson.hindered(sample.b_d_parallel, sample.gradient, f_intra);
                        f_intra * sticks + (1.0 - f_intra) * hindered
                    })
                    .collect();
                let water = self.unlimited_water(&tissue).clamp(0.0, 1.0);
                let misfit = |(sample, tissue): (&Sample, &f64)| {
                    (tissue + water * (sample.water - tissue) - sample.signal).powi(2)
                };
                let cost = self.samples.iter().zip(&tissue).map(misfit).sum::<f64>();
                if cost < best.0 {
                    best = (cost, [f_intra, odi]);
                }
            }
        }
        let [f_intra, odi] = best.1;
        [f_intra, odi, 0.0, 0.0]
    }
}

impl LeastSquaresProblem<f64> for NoddiProblem {
    fn residual_count(&self) -> usize {
        self.samples.len()
    }

    fn parameter_count(&self) -> usize {
        PARAMETERS
    }

    fn residuals(&self, parameters: &[f64], residuals: &mut [f64]) -> Result<(), ProblemError> {
        let Tissue { f_intra, odi, axis } = self.tissue(parameters);
        let tissue = self.signals(&Watson::new(axis, odi_to_kappa(odi)), f_intra);
        let water = self.unlimited_water(&tissue).clamp(0.0, 1.0);
        for ((slot, sample), tissue) in residuals.iter_mut().zip(&self.samples).zip(tissue) {
            *slot = tissue + water * (sample.water - tissue) - sample.signal;
        }
        Ok(())
    }

    fn jacobian(&self, parameters: &[f64], jacobian: &mut [f64]) -> Result<(), ProblemError> {
        let Tissue { f_intra, odi, axis } = self.tissue(parameters);
        let kappa = odi_to_kappa(odi);
        let watson = Watson::new(axis, kappa);
        let kappa_by_odi = -std::f64::consts::FRAC_PI_2 * (1.0 + kappa * kappa);
        let offset = self.offset_axis(parameters);
        let length = dot3(offset, offset).sqrt();

        let mut tissue = Vec::with_capacity(self.samples.len());
        for (row, sample) in jacobian.chunks_exact_mut(PARAMETERS).zip(&self.samples) {
            let signal = watson.tissue(sample.b_d_parallel, sample.gradient, f_intra);
            row[0] = signal.by_f_intra;
            row[1] = signal.by_kappa * kappa_by_odi;
            let along = dot3(sample.gradient, axis);
            for (entry, side) in row[2..].iter_mut().zip(&self.frame[1..]) {
                let turn = dot3(sample.gradient, *side) - along * dot3(axis, *side);
                *entry = signal.by_along * turn / length;
            }
            tissue.push(signal.value);
        }

        // residual r = t + f·d − y with d = w − t. Where f is free it keeps ⟨r, d⟩ = 0,
        // which gives f' = (⟨r, t'⟩ − (1 − f)·⟨t', d⟩) / ⟨d, d⟩. At a limit f' = 0.
        let water = self.unlimited_water(&tissue);
        let limited = water.clamp(0.0, 1.0);
        let (mut water_slope, mut curvature) = ([0.0; PARAMETERS], 0.0);
        if water == limited {
            let rows = jacobian.chunks_exact(PARAMETERS);
            for ((row, sample), tissue) in rows.zip(&self.samples).zip(&tissue) {
                let difference = sample.water - tissue;
                let residual = tissue + water * difference - sample.signal;
                curvature += difference * difference;
                for (sum, entry) in water_slope.iter_mut().zip(row) {
                    *sum += entry * (residual - (1.0 - water) * difference);
                }
            }
            if curvature > 0.0 {
                water_slope.iter_mut().for_each(|sum| *sum /= curvature);
            }
        }
        let mut gradient = [0.0; PARAMETERS];
        let rows = jacobian.chunks_exact_mut(PARAMETERS);
        for ((row, sample), tissue) in rows.zip(&self.samples).zip(&tissue) {
            let difference = sample.water - tissue;
            let residual = tissue + limited * difference - sample.signal;
            for ((entry, water_slope), sum) in row.iter_mut().zip(water_slope).zip(&mut gradient) {
                *entry = (1.0 - limited) * *entry + water_slope * difference;
                *sum += *entry * residual;
            }
        }
        for (index, [low, high]) in LIMITS.into_iter().enumerate() {
            let outwards = (parameters[index] <= low && gradient[index] > 0.0)
                || (parameters[index] >= high && gradient[index] < 0.0);
            if outwards {
                let column = jacobian.iter_mut().skip(index).step_by(PARAMETERS);
                column.for_each(|entry| *entry = 0.0);
            }
        }
        Ok(())
    }
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| {
        let (j, k) = ((i + 1) % 3, (i + 2) % 3);
        a[j] * b[k] - a[k] * b[j]
    })
}

fn unit(vector: [f64; 3]) -> [f64; 3] {
    let length = dot3(vector, vector).sqrt();
    vector.map(|component| component / length)
}
