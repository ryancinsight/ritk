//! One interpretation for fidelity and execution, including resolution schedules.
use super::{Disposition, ParameterMap, ParameterValue};
use daedalus::wolfe::{LbfgsConfig, Search, SearchOptions};

pub(super) fn selected(map: &ParameterMap) -> bool {
    map.get_text("Optimizer") == Some("QuasiNewtonLBFGS")
}

pub(super) fn supported(map: &ParameterMap) -> bool {
    matches!(
        map.get_text("Transform"),
        Some("TranslationTransform" | "AffineTransform")
    ) && map.get("Transform").is_some_and(|v| v.len() == 1)
        && map.get("Metric").is_none_or(|v| {
            v.len() == 1 && v[0].as_text() == Some("AdvancedMattesMutualInformation")
        })
}

fn refusal(reason: &'static str) -> Disposition {
    Disposition::RefusedByName { reason }
}
fn ignored(reason: &'static str) -> Disposition {
    Disposition::RecognizedNotApplied { reason }
}

fn levels(map: &ParameterMap) -> usize {
    map.get_number("NumberOfResolutions").map_or_else(
        || {
            map.get("ImagePyramidSchedule")
                .or_else(|| map.get("FixedImagePyramidSchedule"))
                .map_or(1, |v| v.len() / 3)
        },
        |v| v as usize,
    )
}

fn at(map: &ParameterMap, key: &str, i: usize, default: f64) -> f64 {
    map.get(key)
        .and_then(|v| v.get(if v.len() == 1 { 0 } else { i }))
        .and_then(ParameterValue::as_number)
        .unwrap_or(default)
}

pub(super) fn classify(
    map: &ParameterMap,
    selected: bool,
    name: &str,
    values: &[ParameterValue],
) -> Option<Disposition> {
    if !selected {
        return match name {
            "LBFGSUpdateAccuracy"
            | "StepLength"
            | "MaximumNumberOfLineSearchIterations"
            | "LineSearchGradientTolerance"
            | "LineSearchValueTolerance"
            | "StopIfWolfeNotSatisfied"
            | "GenerateLineSearchIterations" => {
                Some(ignored("only meaningful for the L-BFGS path here"))
            }
            _ => None,
        };
    }
    classify_selected(map, name, values)
}

fn classify_selected(
    map: &ParameterMap,
    name: &str,
    values: &[ParameterValue],
) -> Option<Disposition> {
    let n = levels(map);
    let single = values.len() == 1;
    let scalar = |min: f64, max: f64| {
        single
            && values[0]
                .as_number()
                .is_some_and(|v| v.fract() == 0. && (min..=max).contains(&v))
    };
    let valid = match name {
        "NumberOfResolutions" => scalar(1., 64.),
        "NumberOfHistogramBins" => scalar(5., 4096.),
        "ImagePyramidSchedule" | "FixedImagePyramidSchedule" | "MovingImagePyramidSchedule" => {
            (1..=64).contains(&n)
                && values.len() == 3 * n
                && values.iter().all(|v| {
                    v.as_number()
                        .is_some_and(|x| x.fract() == 0. && (1.0..=65536.).contains(&x))
                })
                && (name == "ImagePyramidSchedule"
                    || (!map.contains("ImagePyramidSchedule")
                        && map.get("FixedImagePyramidSchedule")
                            == map.get("MovingImagePyramidSchedule")))
        }
        "Metric" | "Transform" | "Interpolator" if !single => false,
        "CenterOfRotationPoint"
            if !map.contains("TransformParameters")
                || map.get_text("Transform") == Some("TranslationTransform") =>
        {
            return Some(ignored("only used to decode an initial affine matrix"))
        }
        "CenterOfRotationPoint" | "TransformParameters" => {
            let expected = if name == "CenterOfRotationPoint"
                || map.get_text("Transform") == Some("TranslationTransform")
            {
                3
            } else {
                12
            };
            values.len() == expected
                && values
                    .iter()
                    .all(|v| v.as_number().is_some_and(f64::is_finite))
        }
        "GridSize"
        | "GridIndex"
        | "GridSpacing"
        | "GridDirection"
        | "GridOrigin"
        | "BSplineTransformSplineOrder" => return Some(ignored("not an affine parameter")),
        "BSplineInterpolationOrder"
            if map.get_text("Interpolator") != Some("BSplineInterpolator") =>
        {
            return Some(ignored("no B-spline interpolator selected"))
        }
        "BSplineInterpolationOrder" => scalar(1., 1.),
        "GenerateLineSearchIterations" => {
            return Some(ignored("only accepted outer steps are counted"))
        }
        "StopIfWolfeNotSatisfied" => {
            (single || values.len() == n)
                && !values.is_empty()
                && values.iter().all(|v| v.as_text() == Some("true"))
        }
        "MaximumNumberOfIterations"
        | "MaximumNumberOfLineSearchIterations"
        | "StepLength"
        | "LBFGSUpdateAccuracy"
        | "LineSearchGradientTolerance"
        | "LineSearchValueTolerance"
        | "GradientMagnitudeTolerance" => {
            (1..=64).contains(&n)
                && (single || values.len() == n)
                && values.iter().all(|v| {
                    v.as_number().is_some_and(|x| {
                        x.is_finite()
                            && match name {
                                "MaximumNumberOfIterations" => {
                                    x.fract() == 0. && (0.0..=1_000_000.).contains(&x)
                                }
                                "MaximumNumberOfLineSearchIterations" => {
                                    x.fract() == 0. && (1.0..=1024.).contains(&x)
                                }
                                "LBFGSUpdateAccuracy" => {
                                    x.fract() == 0. && (0.0..=1024.).contains(&x)
                                }
                                "GradientMagnitudeTolerance" => x >= 0.,
                                "StepLength" => x >= 1e-20,
                                _ => x > 0. && x < 1.,
                            }
                    })
                })
                && (!matches!(
                    name,
                    "LineSearchValueTolerance" | "LineSearchGradientTolerance"
                ) || (0..n).all(|i| {
                    at(map, "LineSearchValueTolerance", i, 1e-4)
                        < at(map, "LineSearchGradientTolerance", i, 0.9)
                }))
        }
        _ => return None,
    };
    Some(if valid {
        Disposition::Applied
    } else {
        refusal("unsupported L-BFGS value or schedule; check type, bounds, resolution count and Wolfe ordering")
    })
}

pub(super) fn controls(map: &ParameterMap, i: usize) -> (LbfgsConfig<f64>, SearchOptions<f64>) {
    let get = |key, default| at(map, key, i, default);
    (
        LbfgsConfig {
            max_iterations: get("MaximumNumberOfIterations", 100.) as usize,
            history_size: get("LBFGSUpdateAccuracy", 5.) as usize,
            armijo_constant: get("LineSearchValueTolerance", 1e-4),
            wolfe_curvature: get("LineSearchGradientTolerance", 0.9),
            gradient_tolerance: get("GradientMagnitudeTolerance", 1e-6),
            step_tolerance: 0.,
            cost_tolerance: 0.,
            ..Default::default()
        },
        SearchOptions {
            search: Search::StrongWolfe,
            max_trials: get("MaximumNumberOfLineSearchIterations", 20.) as usize,
            initial_step: get("StepLength", 1.),
            relative_gradient: true,
        },
    )
}
