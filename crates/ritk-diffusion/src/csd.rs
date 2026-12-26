//! Constrained spherical deconvolution (CSD) — non-negative fibre ODF.
//!
//! Tournier et al. (2007) formulated the diffusion signal as the spherical
//! convolution of a fibre orientation distribution (fODF) with an axially
//! symmetric response function.  The deconvolution is ill-posed without a
//! constraint, so the fODF is forced non-negative via Lawson–Hanson NNLS.
//!
//! In the real spherical-harmonic basis the convolution becomes a diagonal
//! rescaling of each degree block:
//!
//! ```text
//! s_lm  =  √(4π/(2l+1)) · r_l · f_lm
//! ```
//!
//! where `r_l` are the rotational harmonics of the single-fibre response.
//! RITK assembles the matrix `B_resp = B · diag(κ_l)` and enforces
//! **fODF amplitude** non-negativity `F(u) = Σ f_lm Y_lm(u) ≥ 0` over a dense
//! Fibonacci hemisphere of 300 directions via the iterative active-set penalty
//! scheme of Tournier et al. (2007) (#1220), rather than constraining SH
//! coefficients `f_lm ≥ 0` (which rules out valid off-z fibres because even-order
//! SH coefficients such as `f_20 ∝ P₂(cos θ)` are negative for `θ > 54.7°`).
//!
//! [Tournier et al. (2007)](https://doi.org/10.1016/j.neuroimage.2007.02.016)
//!
//! # Response function
//!
//! A [`ResponseFunction`] is defined by its rotational harmonics `r_l` for
//! `l = 0, 2, …, l_max`.  The convenience constructor
//! [`ResponseFunction::from_tensor`] computes them from an axially symmetric
//! diffusion tensor (parallel / perpendicular diffusivity) at a given
//! b-value by numerical projection onto the Legendre polynomials.
//!
//! # Relation to analytical Q-ball
//!
//! | Property | [`super::odf`] (analytical Q-ball) | CSD |
//! |----------|-----------------------------------|---------|
//! | Solver | Laplace-Beltrami-regularized least-squares | Lawson–Hanson NNLS |
//! | Output | Q-ball ODF (can be negative) | fODF (guaranteed non-negative) |
//! | Response | Implicit (Funk–Radon of signal SH) | Explicit (rotational harmonics `r_l`) |
//! | Purpose | Orientation distribution | Fibre orientation density |

use aequitas::systems::si::quantities::MassDiffusivity;
use apollo_sht::{real_spherical_harmonic, RealShError, RealSphericalHarmonicBasis};
use leto::{Array1, Array2};
use leto_ops::NnlsConfig;
use ritk_diffusion_scheme::{
    diffusivity_from_mm2_per_s, DiffusionWeighting, GradientFrame, GradientScheme,
};

mod estimator;
pub use estimator::CsdEstimator;

// ── Error ─────────────────────────────────────────────────────────────────────

/// Failure while configuring, estimating, or evaluating a fibre ODF via CSD.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum CsdError {
    /// The signal count and acquisition count differ.
    #[error("signal count {signal_count} does not match acquisition count {acquisition_count}")]
    SignalLengthMismatch {
        /// Number of supplied signals.
        signal_count: usize,
        /// Number of scheme entries.
        acquisition_count: usize,
    },
    /// A signal sample is NaN or infinite.
    #[error("signal at acquisition index {index} is not finite: {value}")]
    NonFiniteSignal {
        /// Acquisition-order index.
        index: usize,
        /// Invalid signal value.
        value: f64,
    },
    /// No samples fall at or below the configured b0 threshold.
    #[error("gradient scheme has no unweighted reference volumes")]
    NoB0Volumes,
    /// No samples exceed the configured b0 threshold.
    #[error("gradient scheme has no diffusion-weighted volumes")]
    NoDwiDirections,
    /// Mean b0 signal is not finite and strictly positive.
    #[error("baseline signal S0 must be finite and positive, got {value}")]
    InvalidBaseline {
        /// Computed baseline value.
        value: f64,
    },
    /// The number of weighted directions cannot identify all coefficients.
    #[error(
        "{direction_count} diffusion-weighted directions cannot identify {coefficient_count} spherical-harmonic coefficients"
    )]
    Underdetermined {
        /// Weighted measurement count.
        direction_count: usize,
        /// Requested coefficient count.
        coefficient_count: usize,
    },
    /// The response function degree is too low for the requested basis.
    #[error("response function l_max is {response_l_max}; must be at least {config_l_max}")]
    ResponseDegreeTooLow {
        /// Maximum degree covered by the response.
        response_l_max: usize,
        /// Requested basis degree.
        config_l_max: usize,
    },
    /// The zero-degree rotational harmonic must be unity.
    #[error("r_0 must be 1.0, got {value}")]
    InvalidR0 {
        /// Non-unity `r_0` value.
        value: f64,
    },
    /// Evaluation angles or direction violate the finite domain.
    #[error("invalid fODF evaluation direction: {0}")]
    InvalidEvaluation(String),
    /// Spherical grid dimensions are empty or overflow their element count.
    #[error("invalid spherical grid {theta_samples}x{phi_samples}: {reason}")]
    InvalidGrid {
        /// Polar sample count.
        theta_samples: usize,
        /// Azimuthal sample count.
        phi_samples: usize,
        /// Violated size invariant.
        reason: &'static str,
    },
    /// Apollo rejected the even-degree basis configuration.
    #[error("spherical-harmonic basis error: {0}")]
    Basis(#[from] RealShError),
    /// The NNLS solver failed.
    #[error("NNLS solve failed: {0}")]
    NnlsFailed(String),
    /// Every spatial dimension of a fODF volume must be positive.
    #[error("fODF volume shape [{nx}, {ny}, {nz}] has a zero dimension")]
    VolumeShapeEmpty {
        /// X dimension.
        nx: usize,
        /// Y dimension.
        ny: usize,
        /// Z dimension.
        nz: usize,
    },
    /// The coefficient count does not match `nx × ny × nz × nc`.
    #[error("expected {expected} fODF coefficients for shape {nx}×{ny}×{nz}×{nc}, got {actual}")]
    VolumeCoefficientCountMismatch {
        /// Expected length.
        expected: usize,
        /// Actual length.
        actual: usize,
        /// X dimension.
        nx: usize,
        /// Y dimension.
        ny: usize,
        /// Z dimension.
        nz: usize,
        /// Coefficients per voxel.
        nc: usize,
    },
    /// Voxel spacing must be finite and positive.
    #[error("voxel spacing [{sx}, {sy}, {sz}] must be finite and positive")]
    VolumeSpacingInvalid {
        /// X spacing.
        sx: f64,
        /// Y spacing.
        sy: f64,
        /// Z spacing.
        sz: f64,
    },
    /// Volume origin must be finite.
    #[error("volume origin [{ox}, {oy}, {oz}] must be finite")]
    VolumeOriginInvalid {
        /// X origin.
        ox: f64,
        /// Y origin.
        oy: f64,
        /// Z origin.
        oz: f64,
    },
}

// ── Response Function ─────────────────────────────────────────────────────────

/// Axially symmetric single-fibre response function.
///
/// The rotational harmonics `r_l` are the SH coefficients of the signal
/// produced by a perfectly aligned fibre when projected onto the Legendre
/// polynomials `P_l(cos θ)`.  `r_0` is always 1.0 (the response is
/// normalised to unit baseline signal).
#[derive(Debug, Clone)]
pub struct ResponseFunction {
    /// Rotational harmonics `r_0, r_2, r_4, …, r_{l_max}`.
    harmonics: Box<[f64]>,
    /// Corresponding degrees.
    degrees: Box<[usize]>,
}

impl ResponseFunction {
    /// Construct from precomputed rotational harmonics.
    ///
    /// `harmonics` must be `[r_0, r_2, r_4, …, r_{l_max}]` with `r_0 == 1.0`.
    /// Each entry corresponds to one even SH degree.
    ///
    /// # Errors
    ///
    /// Returns [`CsdError::InvalidR0`] if the first harmonic is not 1.0.
    pub fn new(harmonics: Vec<f64>) -> Result<Self, CsdError> {
        if harmonics.is_empty() {
            return Err(CsdError::InvalidR0 { value: f64::NAN });
        }
        if harmonics.iter().any(|value| !value.is_finite()) {
            return Err(CsdError::InvalidR0 { value: f64::NAN });
        }
        if (harmonics[0] - 1.0).abs() > 1e-12 {
            return Err(CsdError::InvalidR0 {
                value: harmonics[0],
            });
        }
        let degrees: Box<[usize]> = (0..harmonics.len()).map(|i| i * 2).collect();
        Ok(Self {
            harmonics: harmonics.into_boxed_slice(),
            degrees,
        })
    }

    /// Compute rotational harmonics from a typed axially symmetric tensor.
    ///
    /// Samples `exp(-b · (ad cos²θ + rd sin²θ))` through
    /// [`DiffusionWeighting::attenuation_exponent`] in canonical SI units,
    /// rejecting `b ↔ D` swaps at compile time.
    ///
    /// ```compile_fail
    /// use ritk_diffusion::csd::ResponseFunction;
    /// use ritk_diffusion_scheme::{diffusivity_from_mm2_per_s, DiffusionWeighting};
    ///
    /// let b = DiffusionWeighting::from_seconds_per_square_millimeter(1_000.0).unwrap();
    /// let ad = diffusivity_from_mm2_per_s(1.7e-3);
    /// let rd = diffusivity_from_mm2_per_s(0.3e-3);
    /// let _ = ResponseFunction::from_typed_tensor(ad, b, rd, 8);
    /// ```
    pub fn from_typed_tensor(
        weighting: DiffusionWeighting,
        ad: MassDiffusivity<f64>,
        rd: MassDiffusivity<f64>,
        l_max: usize,
    ) -> Result<Self, CsdError> {
        RealSphericalHarmonicBasis::new(l_max)?;

        let b_ad = *weighting.attenuation_exponent(ad).as_base();
        let b_rd = *weighting.attenuation_exponent(rd).as_base();

        const N_THETA: usize = 512;
        let mut harmonics = Vec::with_capacity(l_max / 2 + 1);
        let mut r0_value = 0.0;

        for degree in (0..=l_max).step_by(2) {
            let mut integral = 0.0;
            for i in 0..N_THETA {
                let theta = std::f64::consts::PI * (i as f64 + 0.5) / N_THETA as f64;
                let cos_theta = theta.cos();
                let sin_theta = theta.sin();
                let signal = (-(b_ad * cos_theta * cos_theta + b_rd * sin_theta * sin_theta)).exp();
                let legendre = legendre_p(degree, cos_theta);
                integral += signal * legendre * sin_theta;
            }
            integral *= std::f64::consts::PI / N_THETA as f64;
            // Normalisation factor for the Legendre series of an axially
            // symmetric function: r_l = (2l+1)/2 · ∫ R(θ) P_l(cos θ) sin θ dθ.
            let r_l = (2.0 * degree as f64 + 1.0) / 2.0 * integral;
            harmonics.push(r_l);
            if degree == 0 {
                r0_value = r_l;
            }
        }

        // Normalise so r_0 == 1.0.
        for r in &mut harmonics {
            *r /= r0_value;
        }

        Self::new(harmonics)
    }

    /// Compute rotational harmonics from an axially symmetric diffusion tensor.
    ///
    /// Samples the signal profile `exp(-b · (ad cos²θ + rd sin²θ))` on a dense
    /// polar grid and projects each even degree onto the Legendre polynomial
    /// `P_l(cos θ)` via numerical quadrature.
    ///
    /// `ad` and `rd` are the axial and radial diffusivities in mm²/s.
    /// `b_value` is the shell b-value in s/mm².
    /// `l_max` is the maximum even SH degree.
    ///
    /// The response is normalised so that `r_0 = 1.0`.
    pub fn from_tensor(b_value: f64, ad: f64, rd: f64, l_max: usize) -> Result<Self, CsdError> {
        let weighting = DiffusionWeighting::from_seconds_per_square_millimeter(b_value)
            .map_err(|error| CsdError::InvalidEvaluation(error.to_string()))?;
        Self::from_typed_tensor(
            weighting,
            diffusivity_from_mm2_per_s(ad),
            diffusivity_from_mm2_per_s(rd),
            l_max,
        )
    }

    /// Rotational harmonics `r_0, r_2, r_4, …`.
    #[must_use]
    pub fn harmonics(&self) -> &[f64] {
        &self.harmonics
    }

    /// Even degrees corresponding to each harmonic.
    #[must_use]
    pub fn degrees(&self) -> &[usize] {
        &self.degrees
    }

    /// The maximum even degree.
    #[must_use]
    pub fn l_max(&self) -> usize {
        self.degrees.last().copied().unwrap_or(0)
    }

    /// Number of rotational harmonics.
    #[must_use]
    pub fn len(&self) -> usize {
        self.harmonics.len()
    }

    /// True when no harmonics are stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.harmonics.is_empty()
    }
}

/// Evaluate the Legendre polynomial `P_n(x)` via the Bonnet recurrence.
fn legendre_p(n: usize, x: f64) -> f64 {
    if n == 0 {
        return 1.0;
    }
    if n == 1 {
        return x;
    }
    let mut p_prev = 1.0;
    let mut p_curr = x;
    for k in 2..=n {
        let p_next = ((2 * k - 1) as f64 * x * p_curr - (k - 1) as f64 * p_prev) / k as f64;
        p_prev = p_curr;
        p_curr = p_next;
    }
    p_curr
}

// ── Configuration ─────────────────────────────────────────────────────────────

/// Validated CSD configuration.
#[derive(Debug, Clone)]
pub struct CsdConfig {
    l_max: usize,
    b0_threshold: DiffusionWeighting,
    nnls_config: NnlsConfig,
}

impl CsdConfig {
    /// Construct a CSD configuration.
    ///
    /// `l_max` must be even and at least two.  `b0_threshold` classifies
    /// reference and weighted volumes.
    ///
    /// # Errors
    ///
    /// Returns [`CsdError::Basis`] for an invalid degree.
    pub fn new(
        l_max: usize,
        b0_threshold: DiffusionWeighting,
        nnls_config: NnlsConfig,
    ) -> Result<Self, CsdError> {
        RealSphericalHarmonicBasis::new(l_max)?;
        Ok(Self {
            l_max,
            b0_threshold,
            nnls_config,
        })
    }

    /// Maximum even spherical-harmonic degree.
    #[must_use]
    pub const fn l_max(&self) -> usize {
        self.l_max
    }

    /// Threshold separating b0 and weighted acquisitions.
    #[must_use]
    pub const fn b0_threshold(&self) -> DiffusionWeighting {
        self.b0_threshold
    }

    /// NNLS convergence parameters.
    #[must_use]
    pub const fn nnls_config(&self) -> &NnlsConfig {
        &self.nnls_config
    }
}

impl Default for CsdConfig {
    fn default() -> Self {
        Self {
            l_max: 8,
            b0_threshold: DiffusionWeighting::from_seconds_per_square_millimeter(50.0)
                .expect("invariant: default b0 threshold is finite and nonnegative"),
            nnls_config: NnlsConfig::default(),
        }
    }
}

/// A peak direction extracted from an fODF, with its amplitude.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FodPeak {
    /// Unit Cartesian direction of the peak, in the field's coordinate frame.
    pub direction: [f64; 3],
    /// fODF amplitude at this peak.
    pub amplitude: f64,
}

impl FodPeak {
    /// Azimuthal angle `φ ∈ [0, 2π)` from the +x axis.
    #[must_use]
    pub fn phi(&self) -> f64 {
        self.direction[1].atan2(self.direction[0])
    }

    /// Polar angle `θ ∈ [0, π]` from the +z axis.
    #[must_use]
    pub fn theta(&self) -> f64 {
        self.direction[2].clamp(-1.0, 1.0).acos()
    }
}

// ── Contiguous fODF Grid ──────────────────────────────────────────────────────

/// Contiguous fODF samples on an equiangular spherical grid.
#[derive(Debug, Clone, PartialEq)]
pub struct SphericalFodGrid {
    shape: [usize; 2],
    values: Box<[f64]>,
}

impl SphericalFodGrid {
    // Only azimuth is periodic. Wrapping usize first gives usize::MAX % width
    // at column zero, which is not the last column for general widths.
    fn neighbours(&self, index: usize) -> impl Iterator<Item = usize> {
        let [height, width] = self.shape;
        let (row, col) = (index / width, index % width);
        let left = if col == 0 { width - 1 } else { col - 1 };
        let right = if col + 1 == width { 0 } else { col + 1 };
        let columns = [col, left, right];
        (row.saturating_sub(1)..=(row + 1).min(height - 1))
            .flat_map(move |r| columns.into_iter().take(width).map(move |c| r * width + c))
            .filter(move |&other| other != index)
    }

    // Visit the entire equal-valued component before deciding. A local
    // tie-break alone can accept a shelf that leads to a higher sample.
    fn peak_sample(
        &self,
        start: usize,
        seen: &mut [bool],
        pending: &mut Vec<usize>,
    ) -> Option<usize> {
        if seen[start] {
            return None;
        }
        let value = self.values[start];
        let mut lower = false;
        let mut higher = false;
        let mut best = start;
        pending.push(start);
        seen[start] = true;
        while let Some(i) = pending.pop() {
            for j in self.neighbours(i) {
                let other = self.values[j];
                if other == value {
                    if !seen[j] {
                        seen[j] = true;
                        // Opposite plateaus should select the same axis, even when
                        // a coarse cell exceeds the angular deduplication radius.
                        if self.axis_key(j) < self.axis_key(best) {
                            best = j;
                        }
                        pending.push(j);
                    }
                } else if other < value {
                    lower = true;
                } else {
                    higher = true;
                }
            }
        }
        (lower && !higher).then_some(best)
    }

    // Give antipodal samples a shared key. Odd widths have no exact
    // antipode, so use the nearest half-turn for the tie-break only.
    fn axis_key(&self, i: usize) -> usize {
        i.min(Self::opposite(self.shape, i))
    }

    fn opposite([height, width]: [usize; 2], i: usize) -> usize {
        let opposite_row = height - 1 - i / width;
        let opposite_col = (i % width + width / 2) % width;
        opposite_row * width + opposite_col
    }

    /// Grid shape `[theta_samples, phi_samples]`.
    #[must_use]
    pub const fn shape(&self) -> [usize; 2] {
        self.shape
    }

    /// Row-major fODF values with phi varying fastest.
    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.values
    }
}

// ── Fibre ODF Field ───────────────────────────────────────────────────────────

/// Estimated fibre orientation distribution at one voxel via CSD.
///
/// All coefficients are guaranteed non-negative by the NNLS solver.
#[derive(Debug, Clone)]
pub struct FodField {
    coefficients: Box<[f64]>,
    basis: RealSphericalHarmonicBasis,
    baseline_signal: f64,
    residual_norm: f64,
    nnls_iterations: usize,
    nnls_converged: bool,
    frame: GradientFrame,
}

impl FodField {
    /// Non-negative fODF coefficients in Apollo's degree-major even-order basis.
    #[must_use]
    pub fn coefficients(&self) -> &[f64] {
        &self.coefficients
    }

    /// Maximum spherical-harmonic degree.
    #[must_use]
    pub fn l_max(&self) -> usize {
        self.basis.l_max()
    }

    /// Mean signal over b0 acquisitions.
    #[must_use]
    pub const fn baseline_signal(&self) -> f64 {
        self.baseline_signal
    }

    /// ‖B_resp · f − S/S₀‖₂ after NNLS convergence or iteration limit.
    #[must_use]
    pub const fn residual_norm(&self) -> f64 {
        self.residual_norm
    }

    /// Number of NNLS active-set iterations.
    #[must_use]
    pub const fn nnls_iterations(&self) -> usize {
        self.nnls_iterations
    }

    /// True if the NNLS convergence tolerance was met.
    #[must_use]
    pub const fn nnls_converged(&self) -> bool {
        self.nnls_converged
    }

    /// Coordinate frame used by evaluation directions and ODF peaks.
    #[must_use]
    pub const fn frame(&self) -> GradientFrame {
        self.frame
    }

    /// Evaluate at polar angle `theta` and azimuth `phi`, in radians.
    ///
    /// # Errors
    ///
    /// Returns [`CsdError::InvalidEvaluation`] unless `theta` is finite in
    /// `[0, pi]` and `phi` is finite.
    pub fn evaluate(&self, theta: f64, phi: f64) -> Result<f64, CsdError> {
        if !theta.is_finite() || !(0.0..=std::f64::consts::PI).contains(&theta) {
            return Err(CsdError::InvalidEvaluation(format!(
                "theta must be in [0, pi], got {theta}"
            )));
        }
        if !phi.is_finite() {
            return Err(CsdError::InvalidEvaluation(format!(
                "phi must be finite, got {phi}"
            )));
        }
        Ok(self.evaluate_unchecked(theta, phi))
    }

    /// Evaluate at a finite unit Cartesian direction in [`Self::frame`].
    ///
    /// # Errors
    ///
    /// Returns [`CsdError::InvalidEvaluation`] when a component is non-finite
    /// or the norm differs from one by more than `1e-6`.
    pub fn evaluate_at_direction(&self, direction: [f64; 3]) -> Result<f64, CsdError> {
        if direction.iter().any(|value| !value.is_finite()) {
            return Err(CsdError::InvalidEvaluation(format!(
                "direction is not finite: {direction:?}"
            )));
        }
        let norm = direction
            .iter()
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt();
        if (norm - 1.0).abs() > 1.0e-6 {
            return Err(CsdError::InvalidEvaluation(format!(
                "direction must be unit length, norm is {norm}"
            )));
        }
        let theta = direction[2].clamp(-1.0, 1.0).acos();
        let phi = direction[1].atan2(direction[0]);
        Ok(self.evaluate_unchecked(theta, phi))
    }

    /// Evaluate a contiguous equiangular spherical grid.
    ///
    /// # Errors
    ///
    /// Returns [`CsdError::InvalidGrid`] for an empty dimension, element-count
    /// overflow, or allocation failure.
    pub fn evaluate_on_grid(
        &self,
        theta_samples: usize,
        phi_samples: usize,
    ) -> Result<SphericalFodGrid, CsdError> {
        self.sample_grid(theta_samples, phi_samples, false)
    }

    fn sample_grid(
        &self,
        theta_samples: usize,
        phi_samples: usize,
        mirror_axes: bool,
    ) -> Result<SphericalFodGrid, CsdError> {
        if theta_samples == 0 || phi_samples == 0 {
            return Err(CsdError::InvalidGrid {
                theta_samples,
                phi_samples,
                reason: "both dimensions must be nonzero",
            });
        }
        let count = theta_samples
            .checked_mul(phi_samples)
            .ok_or(CsdError::InvalidGrid {
                theta_samples,
                phi_samples,
                reason: "element count overflows usize",
            })?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(count)
            .map_err(|_| CsdError::InvalidGrid {
                theta_samples,
                phi_samples,
                reason: "allocation failed",
            })?;
        // Even degrees give f(d) = f(-d). For even widths the first half
        // of the flattened grid contains exactly one sample per axis,
        // including half of the equator on odd-height grids. Mirroring
        // prevents roundoff from breaking ties differently at opposite
        // ends of a fibre. Preserve direct evaluation on the public grid.
        let mirror = mirror_axes && phi_samples.is_multiple_of(2);
        let samples = if mirror { count / 2 } else { count };
        for theta_index in 0..samples.div_ceil(phi_samples) {
            let theta = std::f64::consts::PI * (theta_index as f64 + 0.5) / theta_samples as f64;
            for phi_index in 0..phi_samples.min(samples - values.len()) {
                let phi = std::f64::consts::TAU * phi_index as f64 / phi_samples as f64;
                values.push(self.evaluate_unchecked(theta, phi));
            }
        }
        if mirror {
            for i in samples..count {
                let other = SphericalFodGrid::opposite([theta_samples, phi_samples], i);
                values.push(values[other]);
            }
        }
        Ok(SphericalFodGrid {
            shape: [theta_samples, phi_samples],
            values: values.into_boxed_slice(),
        })
    }

    fn evaluate_unchecked(&self, theta: f64, phi: f64) -> f64 {
        let theta = apollo_sht::PolarAngle::from_radians(theta);
        let phi = apollo_sht::Azimuth::from_radians(phi);
        self.basis
            .iter_lm()
            .zip(self.coefficients.iter())
            .map(|((_, degree, order), coefficient)| {
                coefficient
                    * real_spherical_harmonic(degree, order, theta, phi)
                        .expect("invariant: SH evaluation with pre-validated basis")
            })
            .sum()
    }

    /// Extract local maxima (peaks) from the fODF via a spherical grid search.
    ///
    /// Samples the fODF on a dense equiangular `theta×phi` grid, then returns
    /// one sample per connected maximum at or above the relative floor.
    /// Equal neighbours share a peak only if the component has a lower
    /// neighbour and no higher neighbour. A constant grid has no direction.
    /// Peaks are sorted by descending amplitude,
    /// with one peak per fibre axis: `d` and `−d` are the same orientation of
    /// the antipodally symmetric fODF and are reported once, with arbitrary sign.
    ///
    /// `grid_theta` and `grid_phi` control the search resolution.
    /// `relative_threshold` discards peaks whose amplitude is below
    /// `relative_threshold × max(fODF)`; 0.1 is a reasonable default.
    ///
    /// # Errors
    ///
    /// Returns [`CsdError::InvalidGrid`] when the grid dimensions are invalid
    /// or the allocation fails.
    pub fn find_peaks(
        &self,
        grid_theta: usize,
        grid_phi: usize,
        relative_threshold: f64,
    ) -> Result<Vec<FodPeak>, CsdError> {
        let grid = self.sample_grid(grid_theta, grid_phi, true)?;
        let values = grid.values();
        let [n_theta, n_phi] = grid.shape();
        let max_value = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let floor = max_value * relative_threshold;

        let index = |ti: usize, pi: usize| -> usize { ti * n_phi + pi };
        let mut peaks = Vec::new();
        let mut seen = vec![false; values.len()];
        let mut pending = Vec::new();

        for ti in 0..n_theta {
            for pi in 0..n_phi {
                let value = values[index(ti, pi)];
                if value < floor {
                    continue;
                }
                let Some(sample) = grid.peak_sample(index(ti, pi), &mut seen, &mut pending) else {
                    continue;
                };
                let (row, col) = (sample / n_phi, sample % n_phi);
                let theta = std::f64::consts::PI * (row as f64 + 0.5) / n_theta as f64;
                let phi = std::f64::consts::TAU * col as f64 / n_phi as f64;
                let sin_theta = theta.sin();
                peaks.push(FodPeak {
                    direction: [sin_theta * phi.cos(), sin_theta * phi.sin(), theta.cos()],
                    amplitude: value,
                });
            }
        }

        peaks.sort_by(|a, b| {
            b.amplitude
                .partial_cmp(&a.amplitude)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        // Deduplicate axially: keep the highest-amplitude peak when several
        // grid points represent the same fibre orientation. Two cases merge:
        // pole samples, where the φ-periodic grid maps one direction to many
        // φ values, and antipodal pairs. The basis holds only even degrees, so
        // Y_lm(−d) = (−1)^l Y_lm(d) = Y_lm(d) and f(−d) = f(d): the sample
        // nearest −d is a maximum whenever the one nearest d is, and a signed
        // dot (−1 for that pair) would report every fibre twice (#1603). A
        // fibre is an axis, so compare |d·e| as MRtrix `sh2peaks` and DIPY
        // `peak_directions` do. The first (highest-amplitude, then grid-order)
        // representative of each axis is kept, so its sign is arbitrary.
        const DEDUP_DOT: f64 = 0.996; // cos(≈5°)
        let mut kept: Vec<FodPeak> = Vec::with_capacity(peaks.len());
        for peak in peaks {
            if kept.iter().any(|existing| {
                (existing.direction[0] * peak.direction[0]
                    + existing.direction[1] * peak.direction[1]
                    + existing.direction[2] * peak.direction[2])
                    .abs()
                    > DEDUP_DOT
            }) {
                continue;
            }
            kept.push(peak);
        }
        Ok(kept)
    }

    /// Construct an fODF field from externally computed coefficients.
    ///
    /// This is used for spatial interpolation in whole-brain tractography:
    /// trilinear interpolation produces a new coefficient vector at an
    /// off-grid position, and this constructor wraps it for peak finding.
    ///
    /// The diagnostics fields (`baseline_signal`, `residual_norm`,
    /// `nnls_iterations`, `nnls_converged`) are not used by peak extraction
    /// or evaluation and may carry placeholder values.
    pub fn from_coefficients(
        coefficients: Box<[f64]>,
        basis: RealSphericalHarmonicBasis,
        baseline_signal: f64,
        residual_norm: f64,
        nnls_iterations: usize,
        nnls_converged: bool,
        frame: GradientFrame,
    ) -> Self {
        Self {
            coefficients,
            basis,
            baseline_signal,
            residual_norm,
            nnls_iterations,
            nnls_converged,
            frame,
        }
    }
}

// ── Estimation ────────────────────────────────────────────────────────────────

/// Estimate a fibre ODF from one voxel's signals via amplitude-constrained CSD.
///
/// The response function's rotational harmonics `r_l` are combined with the
/// Apollo real SH design matrix to form the deconvolution matrix
/// `B_resp = B · diag(κ_l)`. Non-negativity is enforced on the **fODF amplitude**
/// `H · f ≥ 0` over a dense hemisphere of directions using Tournier et al. (2007)
/// iterative least-squares penalisation of negative lobes (#1220).
///
/// # Errors
///
/// Returns a typed error for count mismatch, non-finite signals, missing b0
/// or weighted samples, response/basis degree mismatch, invalid baseline,
/// underdetermined system, or a failed least-squares solve.
pub fn estimate_fod(
    scheme: &GradientScheme,
    signals: &[f64],
    response: &ResponseFunction,
    config: &CsdConfig,
) -> Result<FodField, CsdError> {
    // ── Validation ────────────────────────────────────────────────────────
    if signals.len() != scheme.len() {
        return Err(CsdError::SignalLengthMismatch {
            signal_count: signals.len(),
            acquisition_count: scheme.len(),
        });
    }
    if let Some((index, value)) = signals
        .iter()
        .copied()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        return Err(CsdError::NonFiniteSignal { index, value });
    }

    let b0_indices = scheme.b0_indices(config.b0_threshold());
    let dwi_indices = scheme.dwi_indices(config.b0_threshold());
    if b0_indices.is_empty() {
        return Err(CsdError::NoB0Volumes);
    }
    if dwi_indices.is_empty() {
        return Err(CsdError::NoDwiDirections);
    }

    let baseline_signal =
        b0_indices.iter().map(|index| signals[*index]).sum::<f64>() / b0_indices.len() as f64;
    if !baseline_signal.is_finite() || baseline_signal <= 0.0 {
        return Err(CsdError::InvalidBaseline {
            value: baseline_signal,
        });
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

    // ── Build deconvolution matrix ────────────────────────────────────────
    let directions = dwi_indices
        .iter()
        .map(|index| scheme.directions()[*index].direction().to_array())
        .collect::<Vec<_>>();
    let normalized = dwi_indices
        .iter()
        .map(|index| signals[*index] / baseline_signal)
        .collect::<Vec<_>>();
    let design = basis.design_matrix(&directions)?;

    let deconv = build_deconvolution_matrix(&design, &basis, response);

    // ── Amplitude-constrained CSD solve (Tournier et al. 2007, #1220) ─────
    // Constrain fODF amplitude F(u) = H·f ≥ 0 over a dense hemisphere rather
    // than constraining SH coefficients f_lm ≥ 0 (which forbids off-z fibres).
    let solved = solve_amplitude_constrained_csd(&deconv, &normalized, &basis, config.nnls_config)?;

    Ok(FodField {
        coefficients: solved.coefficients,
        basis,
        baseline_signal,
        residual_norm: solved.residual_norm,
        nnls_iterations: solved.iterations,
        nnls_converged: solved.converged,
        frame: scheme.frame(),
    })
}

struct CsdSolveOutput {
    coefficients: Box<[f64]>,
    residual_norm: f64,
    iterations: usize,
    converged: bool,
}

/// Generate `n` nearly uniform unit directions on the upper hemisphere
/// (`z >= 0`) using a Fibonacci spiral. Because the CSD basis holds only even
/// SH degrees, `F(-u) = F(u)` and one hemisphere covers the full sphere.
fn fibonacci_hemisphere(n: usize) -> Vec<[f64; 3]> {
    let golden_angle = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    let mut dirs = Vec::with_capacity(n);
    for i in 0..n {
        let z = 1.0 - (i as f64 + 0.5) / n as f64;
        let r = (1.0 - z * z).max(0.0).sqrt();
        let phi = golden_angle * i as f64;
        dirs.push([r * phi.cos(), r * phi.sin(), z]);
    }
    dirs
}

/// Iteratively solve `min ‖B_resp · f − y‖₂` with Tournier et al. (2007)
/// negative-amplitude penalty rows `λ · H[k, :] · f = 0` for every hemisphere
/// direction `u_k` whose amplitude falls below `τ · mean(F)`.
fn solve_amplitude_constrained_csd(
    deconv: &Array2<f64>,
    rhs_vec: &[f64],
    basis: &RealSphericalHarmonicBasis,
    nnls_config: NnlsConfig,
) -> Result<CsdSolveOutput, CsdError> {
    const N_CONSTRAINT_DIRS: usize = 300;
    const TAU_FRACTION: f64 = 0.1;
    // Penalty scale matching MRtrix3's unit-amplitude regularisation weight.
    const LAMBDA: f64 = 1.0;

    let [n_meas, n_coeffs] = deconv.shape();
    let hemi_dirs = fibonacci_hemisphere(N_CONSTRAINT_DIRS);
    let h_mat = basis.design_matrix(&hemi_dirs)?;

    let rhs = Array1::from_vec(n_meas, rhs_vec.to_vec())
        .map_err(|error| CsdError::NnlsFailed(error.to_string()))?;

    // Initial unconstrained least-squares estimate.
    let mut f = leto_ops::solve_least_squares(&deconv.view(), &rhs.view())
        .map_err(|error| CsdError::NnlsFailed(error.to_string()))?;

    let max_iters = nnls_config.max_iterations.clamp(1, 50);
    let mut prev_active: Vec<usize> = Vec::new();
    let mut active: Vec<usize> = Vec::with_capacity(N_CONSTRAINT_DIRS);
    let mut amps = vec![0.0_f64; N_CONSTRAINT_DIRS];
    let mut iterations = 1_usize;
    let mut converged = false;

    for iter in 1..=max_iters {
        iterations = iter;
        let mut amp_sum = 0.0_f64;
        for (k, amp) in amps.iter_mut().enumerate() {
            let mut sum = 0.0_f64;
            for j in 0..n_coeffs {
                sum += h_mat[[k, j]] * f[j];
            }
            *amp = sum;
            amp_sum += sum;
        }
        let mean_amp = amp_sum / N_CONSTRAINT_DIRS as f64;
        let threshold = TAU_FRACTION * mean_amp.max(0.0);

        active.clear();
        for (k, &amp) in amps.iter().enumerate() {
            if amp < threshold {
                active.push(k);
            }
        }

        if active == prev_active {
            converged = true;
            break;
        }
        prev_active.clone_from(&active);

        if active.is_empty() {
            converged = true;
            break;
        }

        let n_rows = n_meas + active.len();
        let mut aug = Array2::zeros([n_rows, n_coeffs]);
        let mut aug_rhs = vec![0.0_f64; n_rows];
        for i in 0..n_meas {
            for j in 0..n_coeffs {
                aug[[i, j]] = deconv[[i, j]];
            }
            aug_rhs[i] = rhs_vec[i];
        }
        for (offset, &k) in active.iter().enumerate() {
            let row = n_meas + offset;
            for j in 0..n_coeffs {
                aug[[row, j]] = LAMBDA * h_mat[[k, j]];
            }
            // aug_rhs[row] is already 0.0.
        }
        let aug_rhs_arr = Array1::from_vec(n_rows, aug_rhs)
            .map_err(|error| CsdError::NnlsFailed(error.to_string()))?;
        f = leto_ops::solve_least_squares(&aug.view(), &aug_rhs_arr.view())
            .map_err(|error| CsdError::NnlsFailed(error.to_string()))?;
    }

    // True data residual norm ‖B_resp · f − y‖₂ (excluding penalty rows).
    let mut res_sq = 0.0_f64;
    for (i, &target) in rhs_vec.iter().enumerate().take(n_meas) {
        let mut pred = 0.0_f64;
        for j in 0..n_coeffs {
            pred += deconv[[i, j]] * f[j];
        }
        let diff = pred - target;
        res_sq += diff * diff;
    }

    let coefficients = f.iter().copied().collect::<Vec<_>>().into_boxed_slice();
    Ok(CsdSolveOutput {
        coefficients,
        residual_norm: res_sq.sqrt(),
        iterations,
        converged,
    })
}

/// Build `B_resp = B · diag(κ_l)` where `κ_{l} = 4π/(2l+1) · r_l`.
///
/// The rotational harmonics `r_l` are Legendre coefficients
/// `c_l = (2l+1)/2 ∫ R(θ) P_l(cos θ) sin θ dθ`, normalised so `c_0 = 1`.
/// In the spherical convolution `s_lm = √(4π/(2l+1)) · R_l⁰ · f_lm` expressed
/// with Legendre instead of SH coefficients, the factor becomes
/// `4π/(2l+1)`.  The same `κ_l` is applied to every coefficient of degree
/// `l` (all allowed orders `m = -l, …, l`).
fn build_deconvolution_matrix(
    design: &Array2<f64>,
    basis: &RealSphericalHarmonicBasis,
    response: &ResponseFunction,
) -> Array2<f64> {
    let [n_measurements, n_coeffs] = design.shape();
    let response_lookup: Vec<f64> = (0..n_coeffs)
        .map(|idx| {
            let (degree, _) = basis.index_to_lm(idx).expect("index within basis range");
            let response_index = degree / 2;
            let r_l = response.harmonics()[response_index];
            // κ_l = 4π/(2l+1) · r_l  (Legendre-coefficient convention).
            4.0 * std::f64::consts::PI / (2.0 * degree as f64 + 1.0) * r_l
        })
        .collect();

    let mut deconv = Array2::zeros([n_measurements, n_coeffs]);
    for i in 0..n_measurements {
        for j in 0..n_coeffs {
            deconv[[i, j]] = design[[i, j]] * response_lookup[j];
        }
    }
    deconv
}

// ── FOD Volume (whole-brain tractography) ─────────────────────────────────────

/// A 3-D volume of fODF coefficients on a regular grid.
///
/// Stores one coefficient vector per voxel in z-major (slice-first) order.
/// Supports trilinear interpolation for sub-voxel direction queries during
/// whole-brain tractography via [`FodVolume::direction_at`].
///
/// # Axis order
///
/// Every array here is in physical **x, y, z** order — `shape` is
/// `[nx, ny, nz]`, `spacing` is `[sx, sy, sz]`, `origin` is `[ox, oy, oz]` —
/// matching the `(px, py, pz)` of the physical points this type is queried
/// with. Storage is z-slowest, so `nx` is correctly the innermost stride.
///
/// This is the opposite order from `Image::shape()`, which is
/// `[depth, row, column]`, slowest first. **Passing `image.shape()` here
/// compiles and silently transposes the volume**, because both are
/// `[usize; 3]`; reverse it at the call site.
///
/// [`crate::maps::DtiVolume`] uses the `Image` order instead, because it is
/// queried with voxel indices rather than physical points. Neither order is
/// arbitrary: each matches the frame its own queries arrive in.
///
/// # Orientation
///
/// This type carries no direction cosines, and its index/physical mapping is
/// the axis-aligned affine `point = origin + spacing (.) index`. That is a
/// property of the type's contract,
/// not an unstated assumption about some upstream image: a `FodVolume` *defines*
/// the frame its own queries are answered in, and every coordinate that crosses
/// its API — the physical points passed to [`FodVolume::direction_at`], the
/// peak directions it returns, and the streamline points a tractography pass
/// accumulates from them — is expressed in that same frame. Nothing here reads
/// an `Image`, so there is no direction matrix in scope to drop.
///
/// The consequence is a requirement on whoever eventually builds one from an
/// obliquely acquired DWI series: the caller owns the resampling or the
/// rotation into this frame, and must rotate the emitted directions back if it
/// needs them in the scanner frame. Adding a direction matrix here — rather
/// than at that boundary — is the change to make if a volume-level CSD pipeline
/// is introduced.
#[derive(Debug, Clone)]
pub struct FodVolume {
    /// Flat coefficient array: `[z][y][x][coefficient_index]`.
    coefficients: Box<[f64]>,
    /// Grid dimensions `[nx, ny, nz]`.
    shape: [usize; 3],
    /// Voxel size in physical units (mm), `[sx, sy, sz]`.
    spacing: [f64; 3],
    /// Physical position of the first voxel centre `[ox, oy, oz]`.
    origin: [f64; 3],
    /// Shared even-order real SH basis for peak extraction.
    basis: RealSphericalHarmonicBasis,
    /// Coordinate frame for direction queries.
    frame: GradientFrame,
}

impl FodVolume {
    /// Construct a volume from a flat coefficient array.
    ///
    /// `coefficients` must have exactly `nx × ny × nz × nc` elements where
    /// `nc` is the number of coefficients in `basis`.  Spacing must be finite
    /// and positive; origin must be finite.
    ///
    /// # Errors
    ///
    /// Returns a typed [`CsdError`] for a mismatched coefficient count, zero
    /// dimension, or invalid spacing / origin.
    pub fn new(
        coefficients: Box<[f64]>,
        shape: [usize; 3],
        spacing: [f64; 3],
        origin: [f64; 3],
        basis: RealSphericalHarmonicBasis,
        frame: GradientFrame,
    ) -> Result<Self, CsdError> {
        let [nx, ny, nz] = shape;
        if nx == 0 || ny == 0 || nz == 0 {
            return Err(CsdError::VolumeShapeEmpty { nx, ny, nz });
        }
        let nc = basis.num_coefficients();
        let expected = nx
            .checked_mul(ny)
            .and_then(|v| v.checked_mul(nz))
            .and_then(|v| v.checked_mul(nc))
            .ok_or(CsdError::VolumeCoefficientCountMismatch {
                expected: 0,
                actual: coefficients.len(),
                nx,
                ny,
                nz,
                nc,
            })?;
        if coefficients.len() != expected {
            return Err(CsdError::VolumeCoefficientCountMismatch {
                expected,
                actual: coefficients.len(),
                nx,
                ny,
                nz,
                nc,
            });
        }
        let [sx, sy, sz] = spacing;
        if !sx.is_finite()
            || sx <= 0.0
            || !sy.is_finite()
            || sy <= 0.0
            || !sz.is_finite()
            || sz <= 0.0
        {
            return Err(CsdError::VolumeSpacingInvalid { sx, sy, sz });
        }
        let [ox, oy, oz] = origin;
        if !ox.is_finite() || !oy.is_finite() || !oz.is_finite() {
            return Err(CsdError::VolumeOriginInvalid { ox, oy, oz });
        }
        Ok(Self {
            coefficients,
            shape,
            spacing,
            origin,
            basis,
            frame,
        })
    }

    /// Number of SH coefficients per voxel.
    #[must_use]
    pub fn coefficient_count(&self) -> usize {
        self.basis.num_coefficients()
    }

    /// Grid dimensions `[nx, ny, nz]`.
    #[must_use]
    pub const fn shape(&self) -> [usize; 3] {
        self.shape
    }

    /// Voxel spacing in physical units `[sx, sy, sz]`.
    #[must_use]
    pub const fn spacing(&self) -> [f64; 3] {
        self.spacing
    }

    /// Origin of the first voxel centre `[ox, oy, oz]`.
    #[must_use]
    pub const fn origin(&self) -> [f64; 3] {
        self.origin
    }

    /// Coordinate frame for direction queries.
    #[must_use]
    pub const fn frame(&self) -> GradientFrame {
        self.frame
    }

    /// Convert physical coordinates to continuous voxel indices.
    ///
    /// The mapping is the axis-aligned affine `(point - origin) ./ spacing`,
    /// with no direction-cosine term, because a [`FodVolume`] carries no
    /// direction: it defines its own frame and both the points it is queried
    /// with and the directions it returns live in that frame. See the type's
    /// *Orientation* section for what that requires of a caller holding an
    /// oblique acquisition.
    ///
    /// Returns `None` when any component of `point` is non-finite.
    fn world_to_voxel(&self, point: &ritk_spatial::Point<3>) -> Option<[f64; 3]> {
        let [px, py, pz] = point.to_array();
        if !px.is_finite() || !py.is_finite() || !pz.is_finite() {
            return None;
        }
        let [ox, oy, oz] = self.origin;
        let [sx, sy, sz] = self.spacing;
        Some([(px - ox) / sx, (py - oy) / sy, (pz - oz) / sz])
    }

    /// Trilinear interpolation of fODF coefficients at a physical point.
    ///
    /// Returns `None` when the point maps to a continuous voxel index outside
    /// `[-0.5, shape[i] - 0.5)` for any axis — i.e., when the interpolation
    /// stencil extends beyond the grid.
    pub fn interpolate_coefficients_at(&self, point: &ritk_spatial::Point<3>) -> Option<Vec<f64>> {
        let [fx, fy, fz] = self.world_to_voxel(point)?;
        let [nx, ny, nz] = self.shape;

        // Reject points whose stencil would reach outside the grid.
        if fx < -0.5 || fx >= nx as f64 - 0.5 {
            return None;
        }
        if fy < -0.5 || fy >= ny as f64 - 0.5 {
            return None;
        }
        if fz < -0.5 || fz >= nz as f64 - 0.5 {
            return None;
        }

        // Clamp continuous voxel coordinates so that floor and floor+1 are
        // valid indices for the interpolation stencil.  Near-boundary points
        // within the half-voxel margin degenerate to nearest-neighbour
        // (wx = 0.0) rather than extrapolating outside the grid.
        let fx = fx.clamp(0.0, (nx - 1) as f64);
        let fy = fy.clamp(0.0, (ny - 1) as f64);
        let fz = fz.clamp(0.0, (nz - 1) as f64);
        let ix = fx.floor() as usize;
        let iy = fy.floor() as usize;
        let iz = fz.floor() as usize;
        let ix1 = (ix + 1).min(nx - 1);
        let iy1 = (iy + 1).min(ny - 1);
        let iz1 = (iz + 1).min(nz - 1);

        let wx = fx - ix as f64;
        let wy = fy - iy as f64;
        let wz = fz - iz as f64;

        let nc = self.coefficient_count();
        let nxy = nx * ny * nc;
        let nxnc = nx * nc;

        let idx = |z: usize, y: usize, x: usize| -> usize { z * nxy + y * nxnc + x * nc };

        let mut result = vec![0.0; nc];
        for (c, value) in result.iter_mut().enumerate() {
            let v000 = self.coefficients[idx(iz, iy, ix) + c];
            let v100 = self.coefficients[idx(iz, iy, ix1) + c];
            let v010 = self.coefficients[idx(iz, iy1, ix) + c];
            let v110 = self.coefficients[idx(iz, iy1, ix1) + c];
            let v001 = self.coefficients[idx(iz1, iy, ix) + c];
            let v101 = self.coefficients[idx(iz1, iy, ix1) + c];
            let v011 = self.coefficients[idx(iz1, iy1, ix) + c];
            let v111 = self.coefficients[idx(iz1, iy1, ix1) + c];

            *value = (1.0 - wx) * (1.0 - wy) * (1.0 - wz) * v000
                + wx * (1.0 - wy) * (1.0 - wz) * v100
                + (1.0 - wx) * wy * (1.0 - wz) * v010
                + wx * wy * (1.0 - wz) * v110
                + (1.0 - wx) * (1.0 - wy) * wz * v001
                + wx * (1.0 - wy) * wz * v101
                + (1.0 - wx) * wy * wz * v011
                + wx * wy * wz * v111;
        }
        Some(result)
    }

    /// Interpolate the fODF at a physical point and extract the strongest
    /// peak direction.
    ///
    /// Performs trilinear coefficient interpolation followed by a
    /// spherical-grid peak search on the interpolated fODF.  Returns `None`
    /// outside the volume or when no peak meets the relative-amplitude
    /// threshold.
    ///
    /// # Panics
    ///
    /// Panics internally if the interpolated coefficient count does not match
    /// the basis — this is an invariant violation, not a recoverable error.
    pub fn direction_at(
        &self,
        point: &ritk_spatial::Point<3>,
        grid_theta: usize,
        grid_phi: usize,
        relative_threshold: f64,
    ) -> Option<ritk_spatial::Vector<3>> {
        let coefficients = self.interpolate_coefficients_at(point)?;
        let coefficients: Box<[f64]> = coefficients.into_boxed_slice();
        assert_eq!(
            coefficients.len(),
            self.basis.num_coefficients(),
            "interpolated coefficient count must match basis"
        );
        let field = FodField::from_coefficients(
            coefficients,
            self.basis.clone(),
            1.0,   // baseline_signal — not consumed by find_peaks
            0.0,   // residual_norm
            0,     // nnls_iterations
            false, // nnls_converged
            self.frame,
        );
        let peaks = field
            .find_peaks(grid_theta, grid_phi, relative_threshold)
            .ok()?;
        peaks
            .first()
            .map(|peak| ritk_spatial::Vector::new(peak.direction))
    }
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_peaks;
