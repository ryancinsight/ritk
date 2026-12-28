//! Execution tests (acceptance item 2 of ritk #1859): registrations
//! driven from parsed parameter maps recover known transforms, and
//! refused maps fail by name before anything runs.

use super::{register, register_with_spacing, transformix, ParameterMap, TransformParameterMap};
use crate::classical::spatial::resample_linear;
use crate::types::AffineTransform;
use leto::Array3;

fn blob_volume(shape: [usize; 3]) -> Array3<f64> {
    let (cz, cy, cx) = (
        (shape[0] - 1) as f64 / 2.0,
        (shape[1] - 1) as f64 / 2.0,
        (shape[2] - 1) as f64 / 2.0,
    );
    Array3::from_vec(
        shape,
        (0..shape[0] * shape[1] * shape[2])
            .map(|i| {
                let (z, y, x) = (
                    (i / (shape[1] * shape[2])) as f64,
                    ((i / shape[2]) % shape[1]) as f64,
                    (i % shape[2]) as f64,
                );
                let d1 = (x - cx).powi(2) + (y - cy).powi(2) + (z - cz).powi(2);
                let d2 = (x - cx - 3.0).powi(2) + (y - cy + 2.0).powi(2) + (z - cz - 1.0).powi(2);
                100.0 * (-d1 / 18.0).exp() + 50.0 * (-d2 / 8.0).exp()
            })
            .collect(),
    )
    .expect("shape matches")
}

/// Shift a volume by whole voxels with zero fill: `out(p) = v(p - s)`.
fn shifted(volume: &Array3<f64>, shift_xyz: [i32; 3]) -> Array3<f64> {
    let [nz, ny, nx] = volume.shape();
    Array3::from_vec(
        volume.shape(),
        (0..nz * ny * nx)
            .map(|i| {
                let (z, y, x) = (i / (ny * nx), (i / nx) % ny, i % nx);
                let (sx, sy, sz) = (
                    x as i32 - shift_xyz[0],
                    y as i32 - shift_xyz[1],
                    z as i32 - shift_xyz[2],
                );
                if (0..nx as i32).contains(&sx)
                    && (0..ny as i32).contains(&sy)
                    && (0..nz as i32).contains(&sz)
                {
                    volume
                        .get([sz as usize, sy as usize, sx as usize])
                        .copied()
                        .unwrap_or(0.0)
                } else {
                    0.0
                }
            })
            .collect(),
    )
    .expect("shape matches")
}

fn mean_abs_diff(a: &Array3<f64>, b: &Array3<f64>) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .sum::<f64>()
        / a.len() as f64
}

const TRANSLATION_MAP: &str = "\
(Transform \"TranslationTransform\")
(Metric \"AdvancedMattesMutualInformation\")
(Optimizer \"AdaptiveStochasticGradientDescent\")
(NumberOfResolutions 1)
(ImagePyramidSchedule 1 1 1)
(MaximumNumberOfIterations 250)
(NumberOfHistogramBins 32)
(Interpolator \"LinearInterpolator\")
(ResampleInterpolator \"FinalLinearInterpolator\")
(DefaultPixelValue 0)
";

#[test]
fn translation_registration_from_a_parameter_map() {
    let fixed = blob_volume([20, 20, 20]);
    // Content shifted by (2, -1, 1): the sampling map is +(2, -1, 1).
    let moving = shifted(&fixed, [2, -1, 1]);
    let map = ParameterMap::parse(TRANSLATION_MAP).expect("parses");
    let outcome = register(&fixed, &moving, &[map]).expect("registers");
    assert_eq!(outcome.stages.len(), 1);
    assert_eq!(outcome.stages[0].resolutions_run, 1);
    assert!(outcome.stages[0].iterations > 0);

    let section = &outcome.transform.sections[0];
    assert_eq!(section.get_text("Transform"), Some("TranslationTransform"));
    let params = section
        .get_numbers("TransformParameters")
        .expect("parameters");
    for (got, want) in params.iter().zip([2.0, -1.0, 1.0]) {
        assert!(
            (got - want).abs() < 0.3,
            "recovered {params:?}, wanted ~(2, -1, 1)"
        );
    }
    // And the stored map warps moving onto fixed.
    let warped = transformix(&moving, &outcome.transform).expect("applies");
    assert!(mean_abs_diff(&warped, &fixed) < 1.0);
}

#[test]
fn two_resolution_affine_registration_from_a_parameter_map() {
    let fixed = blob_volume([20, 20, 20]);
    // Generating transform: rotation 0.12 rad about z plus a
    // translation, about the image centre c = (9.5, 9.5, 9.5).
    let (sin, cos) = (0.12f64.sin(), 0.12f64.cos());
    let c = [9.5, 9.5, 9.5];
    let t = [1.5, -1.0, 0.5];
    // T(x) = A(x - c) + c + t  =>  stored t' = c + t - A c.
    let a = [[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]];
    let t_prime = [
        c[0] + t[0] - (a[0][0] * c[0] + a[0][1] * c[1] + a[0][2] * c[2]),
        c[1] + t[1] - (a[1][0] * c[0] + a[1][1] * c[1] + a[1][2] * c[2]),
        c[2] + t[2] - (a[2][0] * c[0] + a[2][1] * c[1] + a[2][2] * c[2]),
    ];
    let generating = AffineTransform::new([
        a[0][0], a[0][1], a[0][2], t_prime[0], a[1][0], a[1][1], a[1][2], t_prime[1], a[2][0],
        a[2][1], a[2][2], t_prime[2], 0.0, 0.0, 0.0, 1.0,
    ]);
    let moving = resample_linear(&fixed, &Array3::zeros(fixed.shape()), &generating)
        .expect("generates the moving image");

    let map = ParameterMap::parse(
        "\
(Transform \"AffineTransform\")
(Metric \"AdvancedMattesMutualInformation\")
(Optimizer \"AdaptiveStochasticGradientDescent\")
(NumberOfResolutions 2)
(ImagePyramidSchedule 2 2 2 1 1 1)
(MaximumNumberOfIterations 800)
(NumberOfHistogramBins 32)
(Interpolator \"LinearInterpolator\")
(ResampleInterpolator \"FinalLinearInterpolator\")
(DefaultPixelValue 0)
",
    )
    .expect("parses");
    let outcome = register(&fixed, &moving, &[map]).expect("registers");
    assert_eq!(outcome.stages[0].resolutions_run, 2);

    // The recovered map composed with the generating transform is the
    // identity on sample points: T_rec ~= G^-1.
    let probes = [
        [9.5, 9.5, 9.5],
        [5.0, 6.0, 7.0],
        [14.0, 12.0, 8.0],
        [9.5, 3.0, 15.0],
    ];
    let mapped = super::transformix_points(&probes, &outcome.transform).expect("applies");
    let g = generating.0;
    for (point, q) in probes.iter().zip(&mapped) {
        let back = [
            g[0] * q[0] + g[1] * q[1] + g[2] * q[2] + g[3],
            g[4] * q[0] + g[5] * q[1] + g[6] * q[2] + g[7],
            g[8] * q[0] + g[9] * q[1] + g[10] * q[2] + g[11],
        ];
        for axis in 0..3 {
            // Half a voxel: the pattern search's practical precision
            // on a smooth MI landscape at the volume edge.
            assert!(
                (back[axis] - point[axis]).abs() < 0.5,
                "probe {point:?} round-trips to {back:?}"
            );
        }
    }
    let warped = transformix(&moving, &outcome.transform).expect("applies");
    assert!(mean_abs_diff(&warped, &fixed) < 2.0);
}

const BSPLINE_MAP: &str = "\
(Transform \"BSplineTransform\")
(BSplineTransformSplineOrder 3)
(Metric \"AdvancedNormalizedCorrelation\")
(Optimizer \"AdaptiveStochasticGradientDescent\")
(NumberOfResolutions 1)
(FinalGridSpacingInVoxels 8)
(MaximumNumberOfIterations 250)
(Interpolator \"LinearInterpolator\")
(ResampleInterpolator \"FinalLinearInterpolator\")
(DefaultPixelValue 0)
";

#[test]
fn bspline_registration_from_a_parameter_map() {
    let fixed = blob_volume([16, 16, 16]);
    let moving = resample_linear(
        &fixed,
        &Array3::zeros(fixed.shape()),
        &AffineTransform::new([
            1.0, 0.0, 0.0, 1.5, 0.0, 1.0, 0.0, 0.5, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ]),
    )
    .expect("generates the moving image");
    let map = ParameterMap::parse(BSPLINE_MAP).expect("parses");
    let outcome = register(&fixed, &moving, &[map]).expect("registers");
    let section = &outcome.transform.sections[0];
    assert_eq!(section.get_text("Transform"), Some("BSplineTransform"));
    assert_eq!(section.get_numbers("GridSize"), Some(vec![5.0, 5.0, 5.0]));
    assert_eq!(
        section.get_numbers("TransformParameters").map(|v| v.len()),
        Some(3 * 125)
    );
    let warped = transformix(&moving, &outcome.transform).expect("applies");
    assert!(
        mean_abs_diff(&warped, &fixed) < mean_abs_diff(&moving, &fixed),
        "the B-spline stage must improve the alignment"
    );
}

#[test]
fn physical_grid_spacing_converts_through_image_spacing() {
    let fixed = blob_volume([16, 16, 16]);
    let moving = fixed.clone();
    let map = ParameterMap::parse(
        "\
(Transform \"BSplineTransform\")
(Metric \"AdvancedNormalizedCorrelation\")
(Optimizer \"AdaptiveStochasticGradientDescent\")
(NumberOfResolutions 1)
(FinalGridSpacingInPhysicalUnits 16.0)
(MaximumNumberOfIterations 5)
",
    )
    .expect("parses");
    let outcome =
        register_with_spacing(&fixed, &moving, &[map], [2.0, 2.0, 2.0]).expect("registers");
    assert_eq!(
        outcome.transform.sections[0].get_numbers("GridSize"),
        Some(vec![5.0, 5.0, 5.0]),
        "16 physical units at spacing 2 is an 8-voxel grid"
    );
    // A fractional voxel spacing is refused, not rounded.
    let err = register_with_spacing(
        &fixed,
        &moving,
        &[ParameterMap::parse(
            "\
(Transform \"BSplineTransform\")
(Metric \"AdvancedNormalizedCorrelation\")
(Optimizer \"AdaptiveStochasticGradientDescent\")
(NumberOfResolutions 1)
(FinalGridSpacingInPhysicalUnits 10.0)
(MaximumNumberOfIterations 5)
",
        )
        .expect("parses")],
        [3.0, 3.0, 3.0],
    )
    .expect_err("unsupported or malformed input must fail");
    assert!(err.to_string().contains("FinalGridSpacing"), "{err}");
}

#[test]
fn refused_maps_fail_by_name_before_running() {
    let fixed = blob_volume([12, 12, 12]);
    let moving = fixed.clone();

    // A metric the affine-family stage cannot run.
    let map = ParameterMap::parse(
        "(Transform \"AffineTransform\") (Metric \"AdvancedMeanSquares\") (Optimizer \"AdaptiveStochasticGradientDescent\")",
    )
    .expect("parses");
    let err =
        register(&fixed, &moving, &[map]).expect_err("unsupported or malformed input must fail");
    assert!(err.to_string().contains("AdvancedMeanSquares"), "{err}");

    // An optimizer outside the wired set.
    let map = ParameterMap::parse("(Transform \"AffineTransform\") (Optimizer \"Simplex\")")
        .expect("parses");
    let err =
        register(&fixed, &moving, &[map]).expect_err("unsupported or malformed input must fail");
    assert!(err.to_string().contains("Simplex"), "{err}");

    // The model-zoo B-spline fixture names Mattes MI, which the FFD
    // engine cannot optimize (and an order-3 B-spline interpolator):
    // registration refuses it by name — the fidelity tests pin the
    // full refused set.
    let fixture =
        ParameterMap::parse(include_str!("fixtures/parameters_bspline.txt")).expect("parses");
    let err = register(&fixed, &moving, &[fixture])
        .expect_err("unsupported or malformed input must fail");
    let message = err.to_string();
    assert!(
        message.contains("Metric") || message.contains("Interpolator"),
        "{message}"
    );

    // An unknown parameter is refused by name, not dropped.
    let map = ParameterMap::parse("(Transform \"TranslationTransform\") (FrobnicateLevel 3)")
        .expect("parses");
    let err =
        register(&fixed, &moving, &[map]).expect_err("unsupported or malformed input must fail");
    assert!(err.to_string().contains("FrobnicateLevel"), "{err}");
}

#[test]
fn chained_affine_then_bspline_stages_compose() {
    let fixed = blob_volume([16, 16, 16]);
    let moving = shifted(&fixed, [2, 0, 0]);
    let affine = ParameterMap::parse(TRANSLATION_MAP).expect("parses");
    let bspline = ParameterMap::parse(BSPLINE_MAP).expect("parses");
    let outcome = register(&fixed, &moving, &[affine, bspline]).expect("registers");
    assert_eq!(outcome.stages.len(), 2);
    assert_eq!(outcome.transform.sections.len(), 2);
    // Sections are stored in application order: the B-spline stage,
    // registered second, applies to points first.
    assert_eq!(
        outcome.transform.sections[0].get_text("Transform"),
        Some("BSplineTransform")
    );
    assert_eq!(
        outcome.transform.sections[1].get_text("Transform"),
        Some("TranslationTransform")
    );
    let warped = transformix(&moving, &outcome.transform).expect("applies");
    assert!(mean_abs_diff(&warped, &fixed) < 1.0);
    // The stored map survives a text round-trip unchanged.
    let text = outcome.transform.to_elastix_string();
    let reparsed = TransformParameterMap::parse(&text).expect("reparses");
    assert_eq!(reparsed, outcome.transform);
}

#[test]
fn invalid_ffd_level_counts_fail_before_ladder_construction() {
    let image = blob_volume([8; 3]);
    for count in ["0", "1.5", "33", "1e20"] {
        let map = ParameterMap::parse(&format!(
            "(Transform BSplineTransform)(NumberOfResolutions {count})"
        ))
        .expect("valid syntax");
        let err = register(&image, &image, &[map]).expect_err("invalid FFD level count");
        assert!(err.to_string().contains("NumberOfResolutions"));
    }
}
