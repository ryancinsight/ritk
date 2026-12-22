//! Offline rigid registration of unordered, metric surface point samples.
//!
//! For sparse synthetic phantoms and fixtures, not dense meshes, scanners,
//! similarity registration, treatment planning, or clinical pose certification.
//! Coordinates are already normalized to millimetres in two right-handed
//! Cartesian frames. The caller establishes frame identities, handedness,
//! and independent metric calibration before fitting.

mod matching;
mod search;

use gaia::infrastructure::spatial::bvh::with_bvh;
use thiserror::Error;

use crate::types::AffineTransform;

use self::matching::point_box;
use self::search::search;

/// Maximum number of supplied points in either sparse surface sample (before deduplication).
pub const MAX_SURFACE_SAMPLES: usize = 64;

/// Independent metric-scale admission, supplied by the capture/fixture owner.
///
/// Unit metadata alone is not confirmation. No scale is inferred, corrected,
/// or certified by optimizing the registration residual.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SurfaceScale {
    /// Coordinates have been independently calibrated and normalized to mm.
    ConfirmedMillimetres,
    /// Metric scale or its provenance is missing.
    Unconfirmed,
    /// Independent metrology has identified a scale discrepancy.
    KnownMismatch,
}

/// Search and acceptance parameters. Defaults are synthetic fixture examples,
/// not clinical requirements or a prescription for a different sample density.
#[derive(Debug, Clone, Copy)]
pub struct SurfaceRegistrationConfig {
    /// Maximum Euclidean distance for reciprocal sample matches (mm).
    pub match_radius_mm: f64,
    /// Minimum fraction of distinct scan samples matched.
    pub min_scan_overlap: f64,
    /// Minimum fraction of distinct reference samples matched.
    pub min_reference_overlap: f64,
    /// Maximum accepted RMS of the reciprocal matches (mm).
    pub max_rms_mm: f64,
    /// Distinct pose threshold: displacement at the scan centroid (mm).
    pub ambiguity_translation_mm: f64,
    /// Distinct pose threshold: relative rotation angle (degrees).
    pub ambiguity_rotation_deg: f64,
    /// Competing admissible poses within this RMS difference are ambiguous.
    pub ambiguity_rms_mm: f64,
    /// Competing admissible poses within this match-count difference are ambiguous.
    pub ambiguity_overlap_count: usize,
    /// Maximum number of compatible triangle hypotheses actually tested.
    pub max_hypotheses: usize,
    /// Maximum number of reciprocal-correspondence refits per hypothesis.
    pub max_refinement_iterations: usize,
}

impl Default for SurfaceRegistrationConfig {
    fn default() -> Self {
        Self {
            match_radius_mm: 0.5,
            min_scan_overlap: 0.6,
            min_reference_overlap: 0.4,
            max_rms_mm: 0.25,
            ambiguity_translation_mm: 1.0,
            ambiguity_rotation_deg: 1.0,
            ambiguity_rms_mm: 0.1,
            ambiguity_overlap_count: 1,
            max_hypotheses: 20_000,
            max_refinement_iterations: 10,
        }
    }
}

/// A fit candidate that passed the specified sample-support and ambiguity gates.
///
/// Independent held-out landmark or pose error is not inferred from these
/// diagnostics. Registration success is not certification of metric scale.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceRegistration {
    /// Proper rigid map from scan mm to reference mm, acting on column vectors.
    /// Row-major storage; translation resides at indices 3, 7 and 11.
    pub scan_to_reference: AffineTransform,
    /// Fraction of distinct scan samples in reciprocal matches.
    pub scan_overlap: f64,
    /// Fraction of distinct reference samples in reciprocal matches.
    pub reference_overlap: f64,
    /// RMS distance of reciprocal inliers, in mm.
    pub inlier_rms_mm: f64,
    /// Number of unique reciprocal matches.
    pub inlier_count: usize,
    /// Number of compatible seed hypotheses evaluated.
    pub evaluated_hypotheses: usize,
}

/// Non-success outcomes never contain an exportable transform.
#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
pub enum SurfaceRegistrationError {
    /// Invalid numerical input, configuration, or sample count.
    #[error("invalid surface samples or registration configuration")]
    InvalidInput,
    /// Independent metric calibration is required for both frames.
    #[error("metric scale not independently confirmed for both frames")]
    UnconfirmedScale,
    /// Independent calibration reports a scale discrepancy.
    #[error("independently measured scale mismatch")]
    ScaleMismatch,
    /// No candidate passed the support, rank and residual gates.
    #[error("insufficient geometrically consistent overlap")]
    InsufficientOverlap,
    /// Two admissible, distinguishable candidates have comparable support.
    #[error("ambiguous surface pose; disambiguating geometry is required")]
    Ambiguous,
    /// Search could not complete within configured/hard work limits.
    #[error("surface hypothesis search exhausted its work budget")]
    SearchExhausted,
    /// Shared rigid fitting or validation could not resolve a candidate.
    #[error("numerical failure in surface rigid fitting")]
    NumericalFailure,
}

/// Register unordered scan samples against unordered reference samples.
///
/// Both arrays are already independently calibrated, right-handed mm. This
/// is a bounded global triangle search followed by reciprocal nearest-neighbor
/// refinement, not a continuous surface-distance or global-optimality proof.
/// The search considers all compatible nondegenerate sample triangles within
/// its documented limits; a compatible pose need not exist if the two sampling
/// patterns are very different. Exact duplicate coordinates are collapsed.
///
/// No hint or orientation cue is sufficient for success. The result describes
/// the sampled point sets, not unobserved surface coverage. To persist the
/// output as a workspace edge (#1654), use the scan frame as source and the
/// reference frame as destination; do not invert it as if it were a pull map.
pub fn register_surface_samples(
    scan_mm: &[[f64; 3]],
    reference_mm: &[[f64; 3]],
    scan_scale: SurfaceScale,
    reference_scale: SurfaceScale,
    config: &SurfaceRegistrationConfig,
) -> Result<SurfaceRegistration, SurfaceRegistrationError> {
    use SurfaceRegistrationError as Error;
    if [scan_scale, reference_scale].contains(&SurfaceScale::KnownMismatch) {
        return Err(Error::ScaleMismatch);
    }
    if [scan_scale, reference_scale].contains(&SurfaceScale::Unconfirmed) {
        return Err(Error::UnconfirmedScale);
    }
    if !valid_config(config) {
        return Err(Error::InvalidInput);
    }
    let scan = canonical_samples(scan_mm)?;
    let reference = canonical_samples(reference_mm)?;
    let boxes: Vec<_> = reference.iter().copied().map(point_box).collect();
    with_bvh(&boxes, |tree, token| {
        let mut hits = Vec::new();
        search(&scan, &reference, config, |bounds, visit| {
            hits.clear();
            tree.query_overlapping(bounds, &token, &mut hits);
            for &index in &hits {
                visit(index);
            }
        })
    })
}

fn valid_config(c: &SurfaceRegistrationConfig) -> bool {
    let positive = |v: f64| v.is_finite() && v > 0.0;
    let fraction = |v: f64| positive(v) && v <= 1.0;
    positive(c.match_radius_mm)
        && (1e-6..=1e6).contains(&c.match_radius_mm)
        && fraction(c.min_scan_overlap)
        && fraction(c.min_reference_overlap)
        && positive(c.max_rms_mm)
        && c.max_rms_mm <= c.match_radius_mm
        && positive(c.ambiguity_translation_mm)
        && c.ambiguity_translation_mm <= 1e6
        && positive(c.ambiguity_rotation_deg)
        && c.ambiguity_rotation_deg <= 180.0
        && c.ambiguity_rms_mm.is_finite()
        && (0.0..=c.match_radius_mm).contains(&c.ambiguity_rms_mm)
        && c.ambiguity_overlap_count <= MAX_SURFACE_SAMPLES
        && (1..=100_000).contains(&c.max_hypotheses)
        && (1..=50).contains(&c.max_refinement_iterations)
}

fn canonical_samples(points: &[[f64; 3]]) -> Result<Vec<[f64; 3]>, SurfaceRegistrationError> {
    use SurfaceRegistrationError as Error;
    // Explicit bounds avoid overflow and loss of metric resolution in the BVH,
    // triangle distances, and the shared covariance computation.
    if points.len() > MAX_SURFACE_SAMPLES
        || points
            .iter()
            .flatten()
            .any(|v| !v.is_finite() || v.abs() > 1e6)
    {
        return Err(Error::InvalidInput);
    }
    let mut result: Vec<_> = points
        .iter()
        .map(|p| p.map(|v| if v == 0.0 { 0.0 } else { v }))
        .collect();
    result.sort_by(|a, b| {
        a[0].total_cmp(&b[0])
            .then_with(|| a[1].total_cmp(&b[1]))
            .then_with(|| a[2].total_cmp(&b[2]))
    });
    result.dedup();
    // Four distinct matches minimum avoids treating a fitted seed as evidence.
    if result.len() < 4 {
        return Err(Error::InsufficientOverlap);
    }
    Ok(result)
}
