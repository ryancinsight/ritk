//! Scheme-only structural rank and practical conditioning for tensor DKI.

use coeus_optim::least_squares::diagnose_design;
use ritk_diffusion_scheme::{DiffusionWeighting, GradientScheme};

use super::{KtiError, PARAMETER_COUNT, W_ELEMENTS};

/// Relative b-value span at or below which scanner variations are one shell.
pub const SHELL_RELATIVE_SPAN: f64 = 0.02;
/// Relative numerical singular-value cutoff for the dimensionless design.
pub const RANK_RELATIVE_TOLERANCE: f64 = 1e-9;
/// Conservative maximum condition number (not a statistical confidence bound).
pub const MAX_CONDITION_NUMBER: f64 = 1e2;

/// DKI eligibility, independent of voxel signal or solver convergence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DkiEligibility {
    /// Adequate b-span, full numerical column rank, acceptable conditioning.
    Eligible,
    /// Effective single nonzero shell, including scanner b-value jitter.
    SingleShell,
    /// Fewer than 21 independent columns.
    RankDeficient,
    /// Full rank but excessive sensitivity in the stated parameter scaling.
    IllConditioned,
}

/// Acquisition-only diagnostics. Null condition means deficient column rank.
///
/// The b-value ratio and all columns are dimensionless: with
/// `t = b/b_max` the columns are `-t q(g)` and `t² m(g)`, using
/// square roots of the tensor multiplicities (orthonormal symmetric-tensor
/// coordinates). Coefficients absorb `b_max D` and `b_max² MD² W / 6`
/// times the corresponding square root of multiplicity. This invertible
/// reparameterization when MD > 0 removes dependence on the physical units
/// and the orthonormal basis preserves the singular spectrum under rotation.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct DkiSchemeDiagnostics {
    /// Number of baseline acquisitions at or below the supplied threshold.
    pub baseline_count: usize,
    /// Reference volumes with positive weighting. Their attenuation can bias S0.
    pub nonzero_baseline_count: usize,
    /// Number of DWI acquisitions above the supplied threshold.
    pub weighted_count: usize,
    /// Numerical rank of the normalized 21-column design.
    pub rank: usize,
    /// `sigma_max / sigma_min` if numerically full column rank.
    pub condition_number: Option<f64>,
    /// Relative span `1 - b_min/b_max` of weighted acquisitions.
    pub relative_b_span: f64,
    /// b0 threshold in scanner-facing s/mm².
    pub b0_threshold_s_per_mm2: f64,
    /// Relative singular-value threshold used for rank.
    pub rank_relative_tolerance: f64,
    /// Maximum relative b-span still treated as one effective shell.
    pub shell_relative_span_limit: f64,
    /// Maximum admitted dimensionless condition number.
    pub condition_number_limit: f64,
    /// Analysis eligibility, not a convergence or physiological-quality claim.
    pub eligibility: DkiEligibility,
}

/// Diagnose a gradient scheme without fitting any voxel.
///
/// # Errors
/// Missing baseline/weighted acquisitions, or failure of the numerical backend.
pub fn diagnose_dki_scheme(
    scheme: &GradientScheme,
    b0_threshold: DiffusionWeighting,
) -> Result<DkiSchemeDiagnostics, KtiError> {
    let baseline = scheme.b0_indices(b0_threshold);
    let baseline_count = baseline.len();
    let nonzero_baseline_count = baseline
        .iter()
        .filter(|&&i| !scheme.directions()[i].weighting().is_unweighted())
        .count();
    let dwi = scheme.dwi_indices(b0_threshold);
    if baseline_count == 0 {
        return Err(KtiError::NoB0Volumes);
    }
    let mut weightings = dwi.iter().map(|&i| scheme.directions()[i].weighting());
    let Some(first) = weightings.next() else {
        return Err(KtiError::NoDwiDirections);
    };
    let (b_min, b_max) = weightings.fold((first, first), |(lo, hi), b| {
        (if b < lo { b } else { lo }, if b > hi { b } else { hi })
    });
    let minimum_ratio = b_min
        .ratio_to(b_max)
        .ok_or(KtiError::DesignFailed("invalid weighting ratio".into()))?;
    let relative_b_span = 1.0 - minimum_ratio;
    let size = dwi
        .len()
        .checked_mul(PARAMETER_COUNT)
        .ok_or_else(|| KtiError::DesignFailed("design dimensions overflow".into()))?;
    let mut design = Vec::with_capacity(size);
    for &i in &dwi {
        let entry = &scheme.directions()[i];
        let t = entry
            .weighting()
            .ratio_to(b_max)
            .ok_or_else(|| KtiError::DesignFailed("invalid weighting ratio".into()))?;
        let [x, y, z] = entry.direction().to_array();
        design.extend([
            -t * x * x,
            -t * y * y,
            -t * z * z,
            -std::f64::consts::SQRT_2 * t * x * y,
            -std::f64::consts::SQRT_2 * t * x * z,
            -std::f64::consts::SQRT_2 * t * y * z,
        ]);
        design.extend(
            W_ELEMENTS
                .iter()
                .map(|w| t * t * w.monomial(x, y, z) / f64::from(w.multiplicity).sqrt()),
        );
    }
    let report = diagnose_design(dwi.len(), PARAMETER_COUNT, design, RANK_RELATIVE_TOLERANCE)
        .map_err(|error| KtiError::DesignFailed(error.to_string()))?;
    // Compare ratios directly. Subtracting 0.98 from one rounds just above 0.02.
    let eligibility = if minimum_ratio >= 1.0 - SHELL_RELATIVE_SPAN {
        DkiEligibility::SingleShell
    } else if report.rank != PARAMETER_COUNT {
        DkiEligibility::RankDeficient
    } else if report
        .condition_number
        .is_none_or(|k| k > MAX_CONDITION_NUMBER)
    {
        DkiEligibility::IllConditioned
    } else {
        DkiEligibility::Eligible
    };
    Ok(DkiSchemeDiagnostics {
        baseline_count,
        nonzero_baseline_count,
        weighted_count: dwi.len(),
        rank: report.rank,
        condition_number: report.condition_number,
        relative_b_span,
        b0_threshold_s_per_mm2: b0_threshold.seconds_per_square_millimeter(),
        rank_relative_tolerance: RANK_RELATIVE_TOLERANCE,
        shell_relative_span_limit: SHELL_RELATIVE_SPAN,
        condition_number_limit: MAX_CONDITION_NUMBER,
        eligibility,
    })
}
