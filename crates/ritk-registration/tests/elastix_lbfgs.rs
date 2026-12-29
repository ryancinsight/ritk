//! Independent analytic phantom. Reference transforms from single-threaded
//! elastix 5.3.1, itk-elastix 0.25.4 (see scripts/elastix_lbfgs_reference.py).
use leto::Array3;
use ritk_registration::elastix::{
    fidelity_report, register, transformix_points, Disposition, LbfgsStop, ParameterMap,
    TransformParameterMap,
};

fn phantom(n: usize, moving: bool, affine: bool) -> Array3<f64> {
    // Inverse of the synthetic linear map, calculated independently with NumPy.
    let inverse = [
        [
            0.9792282541193802,
            -0.039572693274405275,
            0.0007836176886020848,
        ],
        [
            0.029679519955803958,
            1.0091036784973346,
            -0.01998225105935316,
        ],
        [
            -0.00029385663322578176,
            -0.009991125529676582,
            0.9902968539708846,
        ],
    ];
    let c = (n - 1) as f64 / 2.;
    let data = (0..n * n * n)
        .map(|i| {
            let mut p = [i % n, i / n % n, i / n / n].map(|v| v as f64 - c);
            if moving {
                p = [p[0] - 1.5, p[1] + 1., p[2] - 0.75];
                if affine {
                    p = inverse.map(|r| r[0] * p[0] + r[1] * p[1] + r[2] * p[2]);
                }
            }
            let v = [
                (-6., 3., -5., 3., 100.),
                (5., -6., 2., 3., 85.),
                (4., 6., 6., 2., 110.),
                (-4., -4., 5., 2.5, 75.),
                (6., 2., -5., 2., 60.),
            ]
            .into_iter()
            .map(|(x, y, z, s, a)| {
                a * (-((p[0] - x).powi(2) + (p[1] - y).powi(2) + (p[2] - z).powi(2)) / (2. * s * s))
                    .exp()
            })
            .sum::<f64>();
            f64::from(v as f32)
        })
        .collect();
    Array3::from_vec([n; 3], data).expect("shape")
}

fn map(affine: bool) -> ParameterMap {
    let kind = if affine {
        "AffineTransform"
    } else {
        "TranslationTransform"
    };
    ParameterMap::parse(&format!(
        r#"
        (Transform "{kind}") (Optimizer "QuasiNewtonLBFGS")
        (Metric "AdvancedMattesMutualInformation") (NumberOfHistogramBins 32)
        (Interpolator "LinearInterpolator") (ResampleInterpolator "FinalLinearInterpolator")
        (NumberOfResolutions 1) (ImagePyramidSchedule 1 1 1) (ImageSampler "Full")
        (LBFGSUpdateAccuracy 5) (MaximumNumberOfIterations 100)
        (AutomaticScalesEstimation "true") (AutomaticTransformInitialization "false")
        (NewSamplesEveryIteration "false") (WriteResultImage "false")
        (Registration "MultiResolutionRegistration") (Resampler "DefaultResampler")
    "#
    ))
    .expect("valid input")
}

#[test]
fn compare_to_elastix_and_known_geometry() {
    let fixed = phantom(32, false, false);
    for affine in [false, true] {
        let moving = phantom(32, true, affine);
        let out = register(&fixed, &moving, &[map(affine)]).expect("registration");
        let stage = &out.stages[0];
        assert_eq!(stage.lbfgs.len(), 1);
        assert!(stage.iterations > 0 && stage.iterations <= 100 && stage.final_metric > 0.);
        assert!(stage.lbfgs[0].evaluations <= 1 + 20 * (stage.iterations + 1));
        let serialized = out.transform.to_elastix_string();
        let parsed = TransformParameterMap::parse(&serialized).expect("round trip");
        let samples = [
            [0., 0., 0.],
            [8., -6., 3.],
            [-6., 7., 7.],
            [3., 5., -7.],
            [-8., -7., -5.],
        ];
        let points = samples.map(|p| p.map(|v| v + 15.5));
        let result = transformix_points(&points, &parsed).expect("apply");
        let truth = [[1.02, 0.04, 0.], [-0.03, 0.99, 0.02], [0., 0.01, 1.01]];
        let reference = [
            [1.0011184573, 0.0359158000, 0.0066464435],
            [-0.0312495175, 0.9708510884, 0.0160251380],
            [0.0066563780, 0.0075470560, 0.9899523970],
        ];
        for (p, q) in samples.iter().zip(&result) {
            for i in 0..3 {
                let apply = |a: [[f64; 3]; 3], t: [f64; 3]| {
                    15.5 + t[i]
                        + if affine {
                            a[i][0] * p[0] + a[i][1] * p[1] + a[i][2] * p[2]
                        } else {
                            p[i]
                        }
                };
                let target = apply(truth, [1.5, -1., 0.75]);
                let oracle = apply(
                    reference,
                    if affine {
                        [1.4927780041, -0.9922770736, 0.7489584172]
                    } else {
                        [1.5000050379, -1.0097568943, 0.7418121449]
                    },
                );
                let tol = if affine { 0.2 } else { 0.05 };
                assert!(
                    (q[i] - target).abs() < tol && (q[i] - oracle).abs() < tol,
                    "{serialized} point {p:?} got {q:?} axis {i} truth {target} oracle {oracle}"
                );
            }
        }
    }
}

#[test]
fn fixture_keeps_unrelated_refusals_then_executes() {
    let mut input = ParameterMap::parse(include_str!(
        "../src/elastix/fixtures/parameters_affine.txt"
    ))
    .expect("fixture");
    input.set("Optimizer", vec!["QuasiNewtonLBFGS".into()]);
    let report = fidelity_report(&input);
    assert_eq!(report.assessments.len(), 33);
    assert_eq!(report.applied_count(), 10);
    assert_eq!(
        report
            .refused()
            .map(|a| a.name.as_str())
            .collect::<Vec<_>>(),
        ["Interpolator", "ResampleInterpolator"]
    );
    assert!(report
        .assessments
        .iter()
        .any(|a| a.name == "Optimizer" && a.disposition == Disposition::Applied));
    let fixed = phantom(32, false, false);
    let moving = phantom(32, true, true);
    assert!(register(&fixed, &moving, &[input.clone()])
        .expect_err("interpolation")
        .to_string()
        .contains("Interpolator"));
    input.set("Interpolator", vec!["LinearInterpolator".into()]);
    input.set(
        "ResampleInterpolator",
        vec!["FinalLinearInterpolator".into()],
    );
    input.set("FinalBSplineInterpolationOrder", vec![1.0.into()]);
    let out = register(&fixed, &moving, &[input]).expect("supported subset");
    assert_eq!(out.stages[0].lbfgs.len(), 2);
    assert!(out.stages[0].iterations > 0);
    assert_eq!(out.stages[0].fidelity.refused_count(), 0);
    assert_eq!(out.stages[0].fidelity.applied_count(), 12);
    let center = transformix_points(&[[15.5; 3]], &out.transform).expect("center");
    for (got, want) in center[0].iter().zip([17., 14.5, 16.25]) {
        assert!((got - want).abs() < 0.05);
    }
    let params = out.transform.sections[0]
        .get_numbers("TransformParameters")
        .expect("affine");
    assert!((params[1] - 0.04).abs() < 0.015 && (params[3] + 0.03).abs() < 0.015);
}

#[test]
fn reject_unsafe_controls_and_unsupported_objectives_before_evaluation() {
    let invalid = Array3::from_vec([1; 3], vec![f64::NAN]).expect("shape");
    for key in [
        "(LBFGSUpdateAccuracy -1)",
        "(LBFGSUpdateAccuracy 1.5)",
        "(LBFGSUpdateAccuracy 1e20)",
        "(StepLength 0)",
        "(GradientMagnitudeTolerance -1)",
        "(NumberOfResolutions 0)",
        "(MaximumNumberOfIterations 2 4)",
        "(MaximumNumberOfLineSearchIterations 0)",
        "(StepLength 1)(StepLength 2)",
        "(LineSearchValueTolerance 0.9)(LineSearchGradientTolerance 0.1)",
        "(StopIfWolfeNotSatisfied false)",
        "(Metric NormalizedMutualInformation)",
        "(Metric AdvancedMattesMutualInformation AdvancedMattesMutualInformation)",
    ] {
        let bad = ParameterMap::parse(&format!(
            "(Transform AffineTransform)(Optimizer QuasiNewtonLBFGS){key}"
        ))
        .expect("syntax");
        let report = fidelity_report(&bad);
        let name = &report.first_refusal().expect("refused").name;
        let err = register(&invalid, &invalid, &[map(false), bad]).expect_err("gate");
        assert!(err.to_string().contains(name), "{key}: {err}");
    }
    for transform in ["EulerTransform", "BSplineTransform"] {
        let mut bad = map(true);
        bad.set("Transform", vec![transform.into()]);
        assert!(fidelity_report(&bad)
            .refused()
            .any(|a| a.name == "Optimizer"));
    }
}

#[test]
fn schedules_warm_start_and_rejected_trials() {
    let fixed = phantom(24, false, false);
    let moving = phantom(24, true, false);
    let m = ParameterMap::parse(
        "(Transform TranslationTransform)(Optimizer QuasiNewtonLBFGS)
        (TransformParameters 1 -1 0.5)(NumberOfResolutions 2)(ImagePyramidSchedule 2 2 2 1 1 1)
        (MaximumNumberOfIterations 0 3)(StepLength 1 10000)(MaximumNumberOfLineSearchIterations 1)
        (LBFGSUpdateAccuracy 0 5)(GradientMagnitudeTolerance 0)",
    )
    .expect("syntax");
    let out = register(&fixed, &moving, &[m]).expect("stalled");
    let levels = &out.stages[0].lbfgs;
    assert_eq!((levels[0].evaluations, levels[1].evaluations), (1, 2));
    assert_eq!(levels[1].stop, LbfgsStop::LineSearchStalled);
    assert_eq!(
        out.transform.sections[0]
            .get_numbers("TransformParameters")
            .expect("pose"),
        [1., -1., 0.5]
    );
}

#[test]
fn tolerance_and_budget_are_solver_inputs() {
    let fixed = phantom(32, false, false);
    let moving = phantom(32, true, false);
    let mut input = map(false);
    input.set("MaximumNumberOfIterations", vec![1.0.into()]);
    input.set("GradientMagnitudeTolerance", vec![0.0.into()]);
    input.set("LineSearchValueTolerance", vec![0.0001.into()]);
    input.set("LineSearchGradientTolerance", vec![0.9.into()]);
    input.set("StopIfWolfeNotSatisfied", vec!["true".into()]);
    let out = register(&fixed, &moving, std::slice::from_ref(&input)).expect("limited");
    assert_eq!(out.stages[0].iterations, 1);
    input.set("GradientMagnitudeTolerance", vec![1000.0.into()]);
    let out = register(&fixed, &moving, &[input]).expect("already stationary to tolerance");
    assert_eq!(
        (out.stages[0].iterations, out.stages[0].lbfgs[0].evaluations),
        (0, 1)
    );
}

#[test]
fn three_stage_chain_keeps_output_settings_separate_from_internal_warps() {
    let image = phantom(16, false, false);
    let maps = ["1 0 0", "0 1 0", "0 0 1"].map(|t| {
        ParameterMap::parse(&format!(
            "(Transform TranslationTransform)(Optimizer QuasiNewtonLBFGS)
             (TransformParameters {t})(MaximumNumberOfIterations 0)
             (ResampleInterpolator FinalNearestNeighborInterpolator)(DefaultPixelValue -7)"
        ))
        .expect("valid")
    });
    let out = register(&image, &image, &maps).expect("three chained stages");
    let mapped = transformix_points(&[[4., 5., 6.]], &out.transform).expect("map points");
    assert_eq!(mapped, [[5., 6., 7.]]);
    for section in &out.transform.sections {
        assert_eq!(
            section.get_text("ResampleInterpolator"),
            Some("FinalNearestNeighborInterpolator")
        );
        assert_eq!(section.get_number("DefaultPixelValue"), Some(-7.));
    }
}
