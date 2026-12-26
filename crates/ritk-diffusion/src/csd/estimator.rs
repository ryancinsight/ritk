//! Tournier, Calamante & Connelly (2007): spherical deconvolution with a soft
//! constraint on the fODF amplitude.

use apollo_sht::RealSphericalHarmonicBasis;
use leto::{Array1, Array2};
use leto_ops::{cholesky_decompose, CholeskyDecomposition};
use ritk_diffusion_scheme::{GradientFrame, GradientScheme};

use super::{CsdConfig, CsdError, FodField, ResponseFunction};

/// Directions of the hemisphere on which the amplitude is constrained. The basis
/// is even, so the other hemisphere follows.
const CONSTRAINT_DIRECTIONS: usize = 300;

/// `τ`: amplitudes below this share of the mean initial amplitude are penalised.
const THRESHOLD_FRACTION: f64 = 0.1;

/// Degree that the initial estimate is truncated to.
const INITIAL_DEGREE: usize = 4;

/// Most re-solves, reached only when the set of penalised directions cycles.
const MAX_ITERATIONS: usize = 50;

/// Everything of a constrained deconvolution that does not depend on the signal.
///
/// Preparing it once and calling [`Self::estimate`] per voxel avoids rebuilding
/// the design and constraint matrices, which cost more than the solve.
///
/// # Method
///
/// With the deconvolution matrix `A` and the signal `y = S/S₀`:
///
/// 1. The unconstrained solution of `min ‖A f − y‖`, cut off above degree 4, is
///    the initial fODF. The threshold is a tenth of its mean amplitude.
/// 2. Directions `u` with an amplitude `F(u) = h(u)ᵀ f` below the threshold are
///    penalised: `min ‖A f − y‖² + λ² Σ (h(u)ᵀ f)²`.
/// 3. Step 2 repeats until the set of penalised directions no longer changes.
///
/// The penalty is soft, so small negative amplitudes can remain. The start and the
/// threshold are DIPY's. `λ = n · κ₀ Y₀₀ / 300` for `n` measurements balances both
/// sums whatever the length of the acquisition; in place of `n`, DIPY has the
/// number of coefficients and MRtrix3 a constant 50. MRtrix3 also has a default
/// threshold of zero and a further penalty on the norm of `f`.
#[derive(Debug, Clone)]
pub struct CsdEstimator {
    b0_indices: Vec<usize>,
    dwi_indices: Vec<usize>,
    acquisitions: usize,
    basis: RealSphericalHarmonicBasis,
    frame: GradientFrame,
    max_iterations: usize,
    /// `A`, row by measurement, and `λ h(u)`, row by direction.
    deconvolution: Vec<f64>,
    constraint: Vec<f64>,
    /// `AᵀA` and its factor.
    normal: Vec<f64>,
    unconstrained: CholeskyDecomposition<f64>,
    /// `λ` times the amplitude of `Y₀₀`.
    mean_amplitude: f64,
}

impl CsdEstimator {
    /// Prepare the estimate for one acquisition and response.
    ///
    /// # Errors
    ///
    /// Returns a typed error for missing b0 or weighted samples, a response of too
    /// low a degree, fewer weighted samples than coefficients, or directions that
    /// do not determine every coefficient.
    pub fn new(
        scheme: &GradientScheme,
        response: &ResponseFunction,
        config: &CsdConfig,
    ) -> Result<Self, CsdError> {
        let b0_indices = scheme.b0_indices(config.b0_threshold());
        let dwi_indices = scheme.dwi_indices(config.b0_threshold());
        if b0_indices.is_empty() {
            return Err(CsdError::NoB0Volumes);
        }
        if dwi_indices.is_empty() {
            return Err(CsdError::NoDwiDirections);
        }
        let response_l_max = response.l_max();
        if response_l_max < config.l_max() {
            return Err(CsdError::ResponseDegreeTooLow {
                response_l_max,
                config_l_max: config.l_max(),
            });
        }
        let basis = RealSphericalHarmonicBasis::new(config.l_max())?;
        let coefficient_count = basis.num_coefficients();
        if dwi_indices.len() < coefficient_count {
            return Err(CsdError::Underdetermined {
                direction_count: dwi_indices.len(),
                coefficient_count,
            });
        }

        let directions: Vec<_> = dwi_indices
            .iter()
            .map(|&index| scheme.directions()[index].direction().to_array())
            .collect();
        let mut deconvolution = values(&basis.design_matrix(&directions)?);
        for row in deconvolution.chunks_exact_mut(coefficient_count) {
            for (index, value) in row.iter_mut().enumerate() {
                *value *= response_factor(response, degree(&basis, index));
            }
        }
        let y00 = 0.25 * std::f64::consts::FRAC_2_SQRT_PI;
        let weight = dwi_indices.len() as f64 * response_factor(response, 0) * y00
            / CONSTRAINT_DIRECTIONS as f64;
        let hemisphere = fibonacci_hemisphere(CONSTRAINT_DIRECTIONS);
        let mut constraint = values(&basis.design_matrix(&hemisphere)?);
        constraint.iter_mut().for_each(|value| *value *= weight);

        let mut normal = vec![0.0; coefficient_count * coefficient_count];
        for row in deconvolution.chunks_exact(coefficient_count) {
            add_outer(&mut normal, row, 1.0);
        }
        Ok(Self {
            unconstrained: factor(&normal)?,
            b0_indices,
            dwi_indices,
            acquisitions: scheme.len(),
            basis,
            frame: scheme.frame(),
            max_iterations: config.nnls_config().max_iterations.clamp(1, MAX_ITERATIONS),
            deconvolution,
            constraint,
            normal,
            mean_amplitude: weight * y00,
        })
    }

    /// Estimate the fODF of one voxel from its signals in acquisition order.
    ///
    /// # Errors
    ///
    /// Returns a typed error for a count mismatch, a non-finite signal, or a mean
    /// b0 signal that is not positive.
    pub fn estimate(&self, signals: &[f64]) -> Result<FodField, CsdError> {
        check_signals(signals, self.acquisitions)?;
        let baseline_signal =
            self.b0_indices.iter().map(|&i| signals[i]).sum::<f64>() / self.b0_indices.len() as f64;
        if !baseline_signal.is_finite() || baseline_signal <= 0.0 {
            return Err(CsdError::InvalidBaseline {
                value: baseline_signal,
            });
        }

        let count = self.basis.num_coefficients();
        let attenuation = self
            .dwi_indices
            .iter()
            .map(|&i| signals[i] / baseline_signal);
        let attenuation: Vec<f64> = attenuation.collect();
        // Aᵀ y
        let mut projected = vec![0.0; count];
        for (row, y) in self.deconvolution.chunks_exact(count).zip(&attenuation) {
            for (sum, a) in projected.iter_mut().zip(row) {
                *sum += a * y;
            }
        }
        let projected = Array1::from_vec(count, projected).map_err(solver)?;

        let mut fod = solve(&self.unconstrained, &projected)?;
        for (index, value) in fod.iter_mut().enumerate() {
            if degree(&self.basis, index) > INITIAL_DEGREE {
                *value = 0.0;
            }
        }
        let threshold = THRESHOLD_FRACTION * fod[0] * self.mean_amplitude;

        // AᵀA + λ² Σ h hᵀ over the penalised directions. Few of them change from
        // one solve to the next, so their rows are added and taken out again.
        let mut normal = self.normal.clone();
        let mut penalised = vec![false; CONSTRAINT_DIRECTIONS];
        let mut iterations = 0;
        let mut converged = false;
        while iterations < self.max_iterations {
            let mut changed = iterations == 0;
            for (row, penalised) in self.constraint.chunks_exact(count).zip(&mut penalised) {
                let below = dot(row, &fod) < threshold;
                if below != *penalised {
                    changed = true;
                    *penalised = below;
                    add_outer(&mut normal, row, if below { 1.0 } else { -1.0 });
                }
            }
            if !changed {
                converged = true;
                break;
            }
            fod = solve(&factor(&normal)?, &projected)?;
            iterations += 1;
        }

        let rows = self.deconvolution.chunks_exact(count).zip(&attenuation);
        let residual: f64 = rows.map(|(row, y)| (dot(row, &fod) - y).powi(2)).sum();
        Ok(FodField {
            coefficients: fod.into_boxed_slice(),
            basis: self.basis.clone(),
            baseline_signal,
            residual_norm: residual.sqrt(),
            nnls_iterations: iterations,
            nnls_converged: converged,
            frame: self.frame,
        })
    }
}

/// One finite signal per acquisition.
pub(super) fn check_signals(signals: &[f64], acquisition_count: usize) -> Result<(), CsdError> {
    if signals.len() != acquisition_count {
        return Err(CsdError::SignalLengthMismatch {
            signal_count: signals.len(),
            acquisition_count,
        });
    }
    match signals.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        Some((index, &value)) => Err(CsdError::NonFiniteSignal { index, value }),
        None => Ok(()),
    }
}

/// `κ_l = 4π/(2l+1) · r_l`, the factor that the convolution applies to every
/// coefficient of degree `l` (Funk–Hecke).
///
/// The rotational harmonics `r_l` are the Legendre coefficients
/// `(2l+1)/2 ∫ R(θ) P_l(cos θ) sin θ dθ` of the response, scaled so `r₀ = 1`.
fn response_factor(response: &ResponseFunction, degree: usize) -> f64 {
    4.0 * std::f64::consts::PI / (2.0 * degree as f64 + 1.0) * response.harmonics()[degree / 2]
}

fn degree(basis: &RealSphericalHarmonicBasis, index: usize) -> usize {
    basis
        .index_to_lm(index)
        .expect("invariant: the index enumerates the basis")
        .0
}

/// `n` nearly uniform unit directions with `z > 0`, on a Fibonacci spiral.
pub(super) fn fibonacci_hemisphere(n: usize) -> Vec<[f64; 3]> {
    let golden_angle = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    (0..n)
        .map(|i| {
            let z = 1.0 - (i as f64 + 0.5) / n as f64;
            let radius = (1.0 - z * z).sqrt();
            let (sin, cos) = (golden_angle * i as f64).sin_cos();
            [radius * cos, radius * sin, z]
        })
        .collect()
}

fn values(matrix: &Array2<f64>) -> Vec<f64> {
    matrix.iter().copied().collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// Add `sign · row rowᵀ` to the lower triangle of a square matrix, which is all that the
/// factorization reads.
fn add_outer(matrix: &mut [f64], row: &[f64], sign: f64) {
    for (i, line) in matrix.chunks_exact_mut(row.len()).enumerate() {
        let factor = sign * row[i];
        for (sum, value) in line[..=i].iter_mut().zip(row) {
            *sum += factor * value;
        }
    }
}

fn factor(normal: &[f64]) -> Result<CholeskyDecomposition<f64>, CsdError> {
    let count = normal.len().isqrt();
    let matrix = Array2::from_shape_vec([count, count], normal.to_vec()).map_err(solver)?;
    cholesky_decompose(&matrix.view()).map_err(solver)
}

fn solve(
    factor: &CholeskyDecomposition<f64>,
    projected: &Array1<f64>,
) -> Result<Vec<f64>, CsdError> {
    let solution = factor.solve(&projected.view()).map_err(solver)?;
    Ok(solution.iter().copied().collect())
}

fn solver(error: impl std::fmt::Display) -> CsdError {
    CsdError::NnlsFailed(error.to_string())
}
