//! Execution of parameter maps on ritk's registration engines.
//!
//! [`register`] runs a chain of parameter maps in order. Affine-family
//! maps (`TranslationTransform`, `EulerTransform`, `AffineTransform`)
//! run on the classical engine ([`ImageRegistration`]) at every
//! resolution of the map's image pyramid schedule, warm-starting each
//! finer resolution from the coarser result. `BSplineTransform` maps
//! run on [`BSplineFFDRegistration`], whose multi-level control-grid
//! refinement plays the pyramid's role.
//!
//! Between stages the moving image is re-warped by the composed
//! transform so far (through [`super::transformix()`]), so each stage
//! optimizes its own transform on top of the previous stages — the
//! elastix chaining semantics. The returned
//! [`TransformParameterMap`] holds the stage sections in application
//! order.
//!
//! Before anything runs, every map is accounted by
//! [`fidelity_report`]; a map carrying a refused parameter (outside
//! the resampling trio, which governs final resampling only) fails
//! with the parameter named, before any optimization happens.

use super::error::{ElastixError, Result};
use super::parameter_map::ParameterMap;
use super::pyramid::{downsample, pyramid_schedule, rescale_transform};
use super::section::affine_matrix;
use super::transform_map::{affine_family_section, bspline_section, TransformParameterMap};
use super::transformix;
use super::vocabulary::{fidelity_report, Disposition, FidelityReport, Stage, RESAMPLE_TRIO};
use crate::bspline_ffd::{BSplineFFDConfig, BSplineFFDRegistration, VolumeDims};
use crate::classical::engine::ClassicalConfig;
use crate::classical::{
    HistogramEstimator, ImageRegistration, IntensityRange, MutualInformationMetric,
    NmiNormalization,
};
use crate::types::AffineTransform;
use leto::Array3;

/// Per-stage execution accounting.
#[derive(Debug, Clone)]
pub struct StageReport {
    /// The stage's `Transform` value.
    pub transform: String,
    /// Fidelity accounting of the stage's parameter map.
    pub fidelity: FidelityReport,
    /// Resolutions actually run.
    pub resolutions_run: usize,
    /// Optimizer iterations actually run.
    pub iterations: usize,
    /// Final metric value reported by the engine.
    pub final_metric: f64,
    /// One entry per Daedalus solve, empty for the original engines.
    pub lbfgs: Vec<super::LbfgsLevel>,
}

/// The result of running a parameter-map chain.
#[derive(Debug, Clone)]
pub struct RegistrationOutcome {
    /// The resulting transform parameter map (the Transformix input).
    pub transform: TransformParameterMap,
    /// One report per stage map.
    pub stages: Vec<StageReport>,
}

/// Elastix's default when a map omits `MaximumNumberOfIterations`.
const DEFAULT_MAX_ITERATIONS: usize = 500;

/// Run a chain of parameter maps at unit image spacing.
pub fn register(
    fixed: &Array3<f64>,
    moving: &Array3<f64>,
    maps: &[ParameterMap],
) -> Result<RegistrationOutcome> {
    register_with_spacing(fixed, moving, maps, [1.0; 3])
}

/// Run a chain of parameter maps. `spacing_xyz` is the image spacing
/// in elastix's `(x, y, z)` axis order, used only to convert
/// `FinalGridSpacingInPhysicalUnits` into voxel units.
///
/// # Errors
///
/// Returns an error naming the parameter when any map carries a
/// refused parameter, is malformed for execution, or an engine
/// rejects the run.
pub fn register_with_spacing(
    fixed: &Array3<f64>,
    moving: &Array3<f64>,
    maps: &[ParameterMap],
    spacing_xyz: [f64; 3],
) -> Result<RegistrationOutcome> {
    if maps.is_empty() {
        return Err(ElastixError::InvalidParameter {
            parameter: "Transform".to_string(),
            reason: "no parameter maps were given".to_string(),
        });
    }
    if fixed.shape() != moving.shape() {
        return Err(crate::error::RegistrationError::DimensionMismatch(format!(
            "fixed shape {:?} != moving shape {:?}",
            fixed.shape(),
            moving.shape()
        ))
        .into());
    }
    // Gate every map before any optimization runs.
    let reports: Vec<FidelityReport> = maps.iter().map(fidelity_report).collect();
    for report in &reports {
        refuse_if_refused(report)?;
    }

    let mut sections = Vec::with_capacity(maps.len());
    let mut parsed = Vec::with_capacity(maps.len().saturating_sub(1));
    let mut stages = Vec::with_capacity(maps.len());
    let mut working_moving = std::borrow::Cow::Borrowed(moving);
    for (map, fidelity) in maps.iter().zip(reports) {
        let (section, report) = match Stage::of(map) {
            Stage::AffineFamily => run_affine_stage(fixed, &working_moving, map, fidelity)?,
            Stage::BSpline => {
                run_bspline_stage(fixed, &working_moving, map, spacing_xyz, fidelity)?
            }
        };
        // The new stage applies first in the composed transform:
        // sections are stored in application order.
        sections.insert(0, section);
        stages.push(report);
        if stages.len() < maps.len() {
            // Re-warp the original moving image by the composed
            // transform so the next stage optimizes on top of it. The
            // working image is internal: it is always resampled
            // linearly with zero fill, whatever resampling the output
            // map declares for final output.
            // Parse each completed stage once. Release the prior warp before
            // allocating the next one and keep the output metadata untouched.
            parsed.insert(0, super::section::Section::parse(&sections[0])?);
            drop(working_moving);
            working_moving = std::borrow::Cow::Owned(transformix::intermediate(moving, &parsed)?);
        }
    }
    Ok(RegistrationOutcome {
        transform: TransformParameterMap { sections },
        stages,
    })
}

/// Registration refuses while a map carries a refused parameter —
/// except the resampling trio, which governs final resampling and is
/// enforced by transformix instead.
fn refuse_if_refused(report: &FidelityReport) -> Result<()> {
    for assessment in report.refused() {
        if RESAMPLE_TRIO.contains(&assessment.name.as_str()) {
            continue;
        }
        let reason = match &assessment.disposition {
            Disposition::RefusedByName { reason } => (*reason).to_string(),
            _ => unreachable!("refused() only yields refusals"),
        };
        return Err(match assessment.values.first() {
            Some(crate::elastix::ParameterValue::Text(value)) => ElastixError::UnsupportedValue {
                parameter: assessment.name.clone(),
                value: value.clone(),
                reason,
            },
            _ => ElastixError::UnsupportedParameter {
                parameter: assessment.name.clone(),
                reason,
            },
        });
    }
    Ok(())
}

fn transform_name(map: &ParameterMap) -> Result<String> {
    map.get_text("Transform")
        .map(str::to_string)
        .ok_or_else(|| ElastixError::InvalidParameter {
            parameter: "Transform".to_string(),
            reason: "parameter map has no (Transform ...) entry".to_string(),
        })
}

fn max_iterations(map: &ParameterMap) -> usize {
    map.get_number("MaximumNumberOfIterations")
        .map_or(DEFAULT_MAX_ITERATIONS, |v| v.max(0.0) as usize)
}

// ---------------------------------------------------------------------
// Affine-family stages on the classical engine
// ---------------------------------------------------------------------

fn run_affine_stage(
    fixed: &Array3<f64>,
    moving: &Array3<f64>,
    map: &ParameterMap,
    fidelity: FidelityReport,
) -> Result<(ParameterMap, StageReport)> {
    let name = transform_name(map)?;
    let metric = build_metric(map, fixed, moving)?;
    let schedule = pyramid_schedule(map)?;
    let resolutions = schedule.len();
    let mut current = match map.get("TransformParameters") {
        Some(_) => affine_matrix(&name, map)?,
        None => AffineTransform::IDENTITY,
    };
    let mut iterations = 0usize;
    let mut final_metric = 0.0;
    let selected = super::controls::selected(map);
    let mut lbfgs = Vec::with_capacity(if selected { resolutions } else { 0 });
    for (level, factors) in schedule.iter().enumerate() {
        let reduced;
        let (fixed_r, moving_r) = if *factors == [1; 3] {
            (fixed, moving)
        } else {
            reduced = (downsample(fixed, *factors), downsample(moving, *factors));
            (&reduced.0, &reduced.1)
        };
        let initial_r = rescale_transform(current, *factors, true);
        if selected {
            let (pose, run) =
                super::lbfgs::optimize(fixed_r, moving_r, &metric, initial_r, map, level)?;
            current = rescale_transform(pose, *factors, false);
            iterations += run.iterations;
            final_metric = run.metric;
            lbfgs.push(run);
            continue;
        }
        let engine = ImageRegistration::with_config(
            ClassicalConfig {
                max_iterations: max_iterations(map),
                ..ClassicalConfig::default()
            },
            metric.clone(),
        );
        let result = match name.as_str() {
            "TranslationTransform" => {
                engine.translation_registration_mutual_info(moving_r, fixed_r, &initial_r)?
            }
            "EulerTransform" => {
                engine.rigid_registration_mutual_info(moving_r, fixed_r, &initial_r)?
            }
            _ => engine.affine_registration_mutual_info(moving_r, fixed_r, &initial_r)?,
        };
        current = rescale_transform(result.transform, *factors, false);
        iterations += result.quality.iterations;
        final_metric = result.quality.mutual_information;
    }
    let section = affine_section_from_matrix(&name, &current, fixed.shape(), map);
    Ok((
        section,
        StageReport {
            transform: name,
            fidelity,
            resolutions_run: resolutions,
            iterations,
            final_metric,
            lbfgs,
        },
    ))
}

fn build_metric(
    map: &ParameterMap,
    fixed: &Array3<f64>,
    moving: &Array3<f64>,
) -> Result<MutualInformationMetric> {
    let name = map
        .get_text("Metric")
        .unwrap_or("AdvancedMattesMutualInformation");
    let bins =
        map.get_number("NumberOfHistogramBins").map_or(
            32,
            |v| {
                if v >= 2.0 {
                    v as usize
                } else {
                    2
                }
            },
        );
    let fixed_range = data_range(fixed, "fixed")?;
    let moving_range = data_range(moving, "moving")?;
    let (normalization, estimator) = match name {
        "NormalizedMutualInformation" => {
            (NmiNormalization::MeanEntropy, HistogramEstimator::Discrete)
        }
        _ => (
            NmiNormalization::Unnormalized,
            HistogramEstimator::MattesCubicBSpline,
        ),
    };
    MutualInformationMetric::with_ranges(bins, fixed_range, moving_range, normalization, estimator)
        .map_err(|e| ElastixError::InvalidParameter {
            parameter: "NumberOfHistogramBins".to_string(),
            reason: e.to_string(),
        })
}

fn data_range(volume: &Array3<f64>, which: &str) -> Result<IntensityRange> {
    let (mut min, mut max) = (f64::INFINITY, f64::NEG_INFINITY);
    for &value in volume.iter() {
        if value.is_finite() {
            min = min.min(value);
            max = max.max(value);
        }
    }
    if !min.is_finite() || max <= min {
        // Constant or empty volume: widen so the histogram is defined.
        min = min.min(0.0);
        max = if max > min { max } else { min + 1.0 };
    }
    IntensityRange::try_new(min, max).map_err(|e| ElastixError::InvalidParameter {
        parameter: "Metric".to_string(),
        reason: format!("{which} image intensity range: {e}"),
    })
}

/// Build the output section for an affine-family stage from the
/// engine's result matrix, expressing the translation about the fixed
/// image's centre, as elastix writes it.
fn affine_section_from_matrix(
    name: &str,
    matrix: &AffineTransform,
    fixed_shape: [usize; 3],
    source: &ParameterMap,
) -> ParameterMap {
    let m = matrix.0;
    let a = [[m[0], m[1], m[2]], [m[4], m[5], m[6]], [m[8], m[9], m[10]]];
    let t_prime = [m[3], m[7], m[11]];
    let center = [
        (fixed_shape[2] - 1) as f64 / 2.0,
        (fixed_shape[1] - 1) as f64 / 2.0,
        (fixed_shape[0] - 1) as f64 / 2.0,
    ];
    // Stored translation about the centre: t = t' + A·c − c.
    let t = [
        t_prime[0] + a[0][0] * center[0] + a[0][1] * center[1] + a[0][2] * center[2] - center[0],
        t_prime[1] + a[1][0] * center[0] + a[1][1] * center[1] + a[1][2] * center[2] - center[1],
        t_prime[2] + a[2][0] * center[0] + a[2][1] * center[1] + a[2][2] * center[2] - center[2],
    ];
    match name {
        "TranslationTransform" => affine_family_section(name, &t_prime, None, source),
        "EulerTransform" => {
            let (ax, ay, az) = euler_angles(&a);
            affine_family_section(name, &[ax, ay, az, t[0], t[1], t[2]], Some(center), source)
        }
        _ => {
            let mut params = Vec::with_capacity(12);
            for row in a {
                params.extend(row);
            }
            params.extend(t);
            affine_family_section(name, &params, Some(center), source)
        }
    }
}

/// Extract ITK Euler angles (`M = Rz · Ry · Rx`) from a rotation matrix.
fn euler_angles(a: &[[f64; 3]; 3]) -> (f64, f64, f64) {
    let ay = (-a[2][0]).clamp(-1.0, 1.0).asin();
    let ax = a[2][1].atan2(a[2][2]);
    let az = a[1][0].atan2(a[0][0]);
    (ax, ay, az)
}

// ---------------------------------------------------------------------
// B-spline stages on the FFD engine
// ---------------------------------------------------------------------

fn run_bspline_stage(
    fixed: &Array3<f64>,
    moving: &Array3<f64>,
    map: &ParameterMap,
    spacing_xyz: [f64; 3],
    fidelity: FidelityReport,
) -> Result<(ParameterMap, StageReport)> {
    if map.contains("TransformParameters") {
        return Err(ElastixError::UnsupportedParameter {
            parameter: "TransformParameters".to_string(),
            reason: "B-spline stages cannot take initial TransformParameters in this slice; pass the initial transform as a preceding affine stage".to_string(),
        });
    }
    let name = transform_name(map)?;
    let resolutions = map
        .get_number("NumberOfResolutions")
        .map_or(1, |v| (v.max(1.0)) as usize);
    let final_spacing = final_grid_spacing_voxels(map, spacing_xyz)?;
    let schedule = grid_spacing_schedule(map, resolutions)?;
    let initial_spacing = [
        final_spacing[0] * schedule[0],
        final_spacing[1] * schedule[1],
        final_spacing[2] * schedule[2],
    ];
    let shape = fixed.shape();
    let config = BSplineFFDConfig {
        // FFD axes are [z, y, x]; elastix parameters are (x, y, z).
        // The FFD engine's control spacing is a whole number of
        // voxels; a fractional request is refused, not rounded.
        initial_control_spacing: [
            whole_voxel_spacing(initial_spacing[2])?,
            whole_voxel_spacing(initial_spacing[1])?,
            whole_voxel_spacing(initial_spacing[0])?,
        ],
        num_levels: resolutions,
        max_iterations_per_level: max_iterations(map),
        ..BSplineFFDConfig::default()
    };
    let fixed_f32: Vec<f32> = fixed.iter().map(|&v| v as f32).collect();
    let moving_f32: Vec<f32> = moving.iter().map(|&v| v as f32).collect();
    let result = BSplineFFDRegistration::register(
        &fixed_f32,
        &moving_f32,
        VolumeDims::new(shape),
        [spacing_xyz[2], spacing_xyz[1], spacing_xyz[0]],
        &config,
    )?;
    let (cp_z, cp_y, cp_x) = result.control_points;
    let widen = |v: &[f32]| v.iter().map(|&x| f64::from(x)).collect::<Vec<f64>>();
    let grid = result.control_grid_dims.as_array();
    let spacing_finest = result.control_spacing;
    let section = bspline_section(
        [widen(&cp_x), widen(&cp_y), widen(&cp_z)],
        [grid[2], grid[1], grid[0]],
        [spacing_finest[2], spacing_finest[1], spacing_finest[0]],
        [0.0; 3],
        map,
    );
    Ok((
        section,
        StageReport {
            transform: name,
            fidelity,
            resolutions_run: resolutions,
            iterations: result.num_iterations,
            final_metric: result.final_metric,
            lbfgs: Vec::new(),
        },
    ))
}

/// The FFD engine takes its control spacing in whole voxels.
fn whole_voxel_spacing(value: f64) -> Result<usize> {
    let rounded = value.round();
    if (value - rounded).abs() > 1e-9 || rounded < 1.0 {
        return Err(ElastixError::InvalidParameter {
            parameter: "FinalGridSpacingInPhysicalUnits".to_string(),
            reason: format!(
                "initial control spacing {value} is not a whole number of voxels; the FFD engine's control spacing is integral"
            ),
        });
    }
    Ok(rounded as usize)
}

/// The final control-grid spacing in voxel units, `(x, y, z)` order:
/// from `FinalGridSpacingInVoxels` when present, else from
/// `FinalGridSpacingInPhysicalUnits` (elastix default 10.0) divided by
/// the image spacing.
fn final_grid_spacing_voxels(map: &ParameterMap, spacing_xyz: [f64; 3]) -> Result<[f64; 3]> {
    if let Some(values) = map.get_numbers("FinalGridSpacingInVoxels") {
        return per_axis(&values, "FinalGridSpacingInVoxels");
    }
    let physical = match map.get_numbers("FinalGridSpacingInPhysicalUnits") {
        Some(values) => per_axis(&values, "FinalGridSpacingInPhysicalUnits")?,
        None => [10.0; 3],
    };
    Ok([
        physical[0] / spacing_xyz[0],
        physical[1] / spacing_xyz[1],
        physical[2] / spacing_xyz[2],
    ])
}

/// A scalar-or-3-vector parameter as a per-axis `(x, y, z)` triple.
fn per_axis(values: &[f64], name: &str) -> Result<[f64; 3]> {
    match values {
        [v] => Ok([*v, *v, *v]),
        [x, y, z] => Ok([*x, *y, *z]),
        _ => Err(ElastixError::InvalidParameter {
            parameter: name.to_string(),
            reason: format!("expected 1 or 3 values, got {}", values.len()),
        }),
    }
}

/// Per-axis first entries of `GridSpacingSchedule` (the multipliers of
/// the final spacing at the coarsest resolution).
fn grid_spacing_schedule(map: &ParameterMap, resolutions: usize) -> Result<[f64; 3]> {
    let Some(values) = map.get_numbers("GridSpacingSchedule") else {
        // No schedule: the FFD ladder halves from 2^(R-1).
        let first = (1u32 << (resolutions - 1)) as f64;
        return Ok([first; 3]);
    };
    if values.len() == resolutions {
        return Ok([values[0]; 3]);
    }
    if resolutions > 0 && values.len() == 3 * resolutions {
        return Ok([values[0], values[1], values[2]]);
    }
    Err(ElastixError::InvalidParameter {
        parameter: "GridSpacingSchedule".to_string(),
        reason: format!(
            "schedule has {} values for {resolutions} resolutions (expected {resolutions} or {})",
            values.len(),
            3 * resolutions
        ),
    })
}
