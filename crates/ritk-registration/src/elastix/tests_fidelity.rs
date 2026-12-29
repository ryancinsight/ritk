//! Fidelity-accounting tests (acceptance item 1 of ritk #1859): every
//! parameter of the model-zoo-style fixtures is either applied or
//! named in the report — nothing is silently dropped.

use super::{fidelity_report, Disposition, ParameterMap};
use std::collections::BTreeMap;

const AFFINE_FIXTURE: &str = include_str!("fixtures/parameters_affine.txt");
const BSPLINE_FIXTURE: &str = include_str!("fixtures/parameters_bspline.txt");

fn by_name(fixture: &str) -> BTreeMap<String, Disposition> {
    let map = ParameterMap::parse(fixture).expect("fixture parses");
    let report = fidelity_report(&map);
    assert_eq!(
        report.assessments.len(),
        map.len(),
        "every entry must be accounted for exactly once"
    );
    report
        .assessments
        .iter()
        .map(|a| (a.name.clone(), a.disposition.clone()))
        .collect()
}

fn refused_names(fixture: &str) -> Vec<String> {
    let map = ParameterMap::parse(fixture).expect("fixture parses");
    fidelity_report(&map)
        .refused()
        .map(|a| a.name.clone())
        .collect()
}

#[test]
fn affine_fixture_accounting() {
    let report = by_name(AFFINE_FIXTURE);
    assert!(matches!(
        report["Optimizer"],
        Disposition::RecognizedNotApplied { .. }
    ));
    // Applied: the parameters execution genuinely consumes.
    for name in [
        "Transform",
        "Metric",
        "HowToCombineTransforms",
        "NumberOfResolutions",
        "MaximumNumberOfIterations",
        "ImagePyramidSchedule",
        "NumberOfHistogramBins",
        "FinalBSplineInterpolationOrder",
        "DefaultPixelValue",
    ] {
        assert_eq!(report[name], Disposition::Applied, "{name} must be applied");
    }
    // Refused by name: B-spline sampling (registration and final
    // resampling) is above the trilinear path in this slice.
    assert_eq!(
        refused_names(AFFINE_FIXTURE),
        ["Interpolator", "ResampleInterpolator"]
    );
    // Recognized but not applied: sampler, optimizer details, output.
    for name in [
        "ImageSampler",
        "NumberOfSpatialSamples",
        "SP_a",
        "AutomaticTransformInitialization",
        "WriteResultImage",
        "FixedImagePyramid",
        "ErodeMask",
    ] {
        assert!(
            matches!(report[name], Disposition::RecognizedNotApplied { .. }),
            "{name} must be recognized-not-applied, got {:?}",
            report[name]
        );
    }
}

#[test]
fn bspline_fixture_accounting() {
    let report = by_name(BSPLINE_FIXTURE);
    assert!(matches!(
        report["Optimizer"],
        Disposition::RecognizedNotApplied { .. }
    ));
    for name in [
        "Transform",
        "HowToCombineTransforms",
        "NumberOfResolutions",
        "MaximumNumberOfIterations",
        "FinalGridSpacingInPhysicalUnits",
        "GridSpacingSchedule",
        "NumberOfHistogramBins",
        "DefaultPixelValue",
    ] {
        assert_eq!(report[name], Disposition::Applied, "{name} must be applied");
    }
    // The headline honest result: the model-zoo B-spline file names
    // Mattes MI, which the NCC-driven FFD engine cannot run — refused
    // by name, alongside the two B-spline interpolators.
    assert_eq!(
        refused_names(BSPLINE_FIXTURE),
        ["Interpolator", "ResampleInterpolator", "Metric"]
    );
    // The pyramid schedule is not consumed by the FFD engine.
    assert!(matches!(
        report["ImagePyramidSchedule"],
        Disposition::RecognizedNotApplied { .. }
    ));
}

#[test]
fn non_halving_grid_schedule_is_recognized_not_applied() {
    // A 2.5 -> 1.0 schedule does not follow the halving ladder the FFD
    // engine refines by: only its first entry can be honoured.
    let map = ParameterMap::parse(
        "(Transform \"BSplineTransform\") (NumberOfResolutions 2) (GridSpacingSchedule 2.5 1.0)",
    )
    .expect("parses");
    let report = fidelity_report(&map);
    let assessment = report
        .assessments
        .iter()
        .find(|a| a.name == "GridSpacingSchedule")
        .expect("assessed");
    assert!(matches!(
        assessment.disposition,
        Disposition::RecognizedNotApplied { .. }
    ));
}

#[test]
fn unknown_parameters_are_refused_by_name_not_dropped() {
    let map =
        ParameterMap::parse("(Transform \"AffineTransform\") (FrobnicateLevel 3)").expect("parses");
    let report = fidelity_report(&map);
    assert_eq!(
        report.assessments.len(),
        2,
        "the unknown entry stays in the accounting"
    );
    let refusal = report.first_refusal().expect("a refusal is recorded");
    assert_eq!(refusal.name, "FrobnicateLevel");
}

#[test]
fn unsupported_component_values_are_refused_by_name() {
    for (text, name) in [
        ("(Transform \"SimilarityTransform\")", "Transform"),
        (
            "(Transform \"AffineTransform\") (Optimizer \"Simplex\")",
            "Optimizer",
        ),
        (
            "(Transform \"AffineTransform\") (Metric \"AdvancedKappaStatistic\")",
            "Metric",
        ),
        (
            "(Transform \"AffineTransform\") (Interpolator \"NearestNeighborInterpolator\")",
            "Interpolator",
        ),
    ] {
        let map = ParameterMap::parse(text).expect("parses");
        let report = fidelity_report(&map);
        let refusal = report.first_refusal().expect("a refusal is recorded");
        assert_eq!(refusal.name, name, "for {text}");
    }
}
