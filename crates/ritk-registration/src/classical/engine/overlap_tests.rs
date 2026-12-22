use super::*;
use crate::types::AffineTransform;
use leto::Array3;

fn volume(dims: [usize; 3]) -> Array3<f64> {
    Array3::from_vec(
        dims,
        (0..dims.iter().product::<usize>())
            .map(|i| ((17 * i + i * i) % 97) as f64)
            .collect(),
    )
    .expect("volume")
}

#[test]
fn half_open_support_includes_real_zeros_and_replicates_the_edge() {
    let fixed = Array3::from_vec([1, 1, 4], vec![0.0, 1.0, 2.0, 3.0]).expect("fixed");
    let moving = Array3::from_vec([1, 1, 3], vec![0.0, 2.0, 4.0]).expect("moving");
    let metric = MutualInformationMetric::default();
    let mut pose = AffineTransform::IDENTITY;
    pose.0[3] = -0.5;
    let score = metric
        .evaluate_transform(&fixed, &moving, &pose)
        .expect("support");
    assert_eq!(score.valid_samples, 3);
    let frozen = MutualInformationMetric::with_ranges(
        32,
        IntensityRange::try_new(0.0, 3.0).expect("fixed"),
        IntensityRange::try_new(0.0, 4.0).expect("moving"),
        NmiNormalization::Unnormalized,
        HistogramEstimator::MattesCubicBSpline,
    )
    .expect("metric");
    let expected = frozen
        .compute_masked_samples(&[0.0, 1.0, 2.0], &[0.0, 1.0, 3.0], None)
        .expect("reference");
    assert_eq!(score.value, expected);
    pose.0[3] = 0.5;
    assert_eq!(
        metric
            .evaluate_transform(&fixed, &moving, &pose)
            .expect("support")
            .valid_samples,
        2
    );
    pose.0[3] = 2.5;
    assert!(metric.evaluate_transform(&fixed, &moving, &pose).is_err());
}

#[test]
fn all_affine_columns_match_central_differences_on_stable_support() {
    let fixed = volume([5, 6, 7]);
    let moving = volume([6, 7, 8]);
    let mut pose = AffineTransform::IDENTITY;
    pose.0[3] = 0.21;
    pose.0[7] = 0.34;
    pose.0[11] = 0.17;
    let range = IntensityRange::try_new(-1.0, 100.0).expect("range");
    for normalization in [
        NmiNormalization::Unnormalized,
        NmiNormalization::MeanEntropy,
        NmiNormalization::JointEntropy,
    ] {
        let metric = MutualInformationMetric::with_ranges(
            16,
            range,
            range,
            normalization,
            HistogramEstimator::MattesCubicBSpline,
        )
        .expect("metric");
        let (score, analytic) = metric
            .value_and_transform_derivative(&fixed, &moving, &pose)
            .expect("gradient");
        assert_eq!(score.valid_samples, 210);
        let h = 1e-6;
        for (i, derivative) in analytic.iter().enumerate() {
            let at = |step: f64| {
                let mut trial = pose;
                trial.0[i] += step;
                metric
                    .evaluate_transform(&fixed, &moving, &trial)
                    .expect("trial")
                    .value
            };
            let fd = (at(h) - at(-h)) / (2.0 * h);
            assert!(
                (fd - derivative).abs() < 1e-7,
                "{normalization:?} {i}: {fd} vs {derivative}"
            );
        }
    }
}

#[test]
fn rejected_samples_have_zero_derivative_and_no_histogram_mass() {
    let range = IntensityRange::try_new(0.0, 1.0).expect("range");
    let metric = MutualInformationMetric::with_ranges(
        16,
        range,
        range,
        NmiNormalization::Unnormalized,
        HistogramEstimator::MattesCubicBSpline,
    )
    .expect("metric")
    .excluding_out_of_range();
    let mut d = [f64::NAN; 5];
    let score = metric
        .value_and_moving_derivative(
            &[-1.0, 0.0, 0.5, 1.0, 0.25],
            &[0.5, 0.0, 0.4, 1.0, 1.01],
            None,
            &mut d,
        )
        .expect("selected");
    assert_eq!([d[0], d[4]], [0.0; 2]);
    assert_eq!(
        score,
        metric
            .compute_masked_samples(&[0.0, 0.5, 1.0], &[0.0, 0.4, 1.0], None)
            .expect("selected")
    );
}

#[test]
fn source_mask_excludes_invalid_interpolation_corners_and_empty_trials() {
    let fixed = volume([2, 3, 4]);
    let mut values = fixed.as_slice().expect("data").to_vec();
    values[1] = f64::NAN;
    let moving = Array3::from_vec([2, 3, 4], values).expect("moving");
    let metric = MutualInformationMetric::default();
    let mut mask = [true; 24];
    mask[1] = false;
    let mut objective =
        metric::Objective::new(&metric, &fixed, &moving, Some(&mask)).expect("valid mask");
    let mut pose = AffineTransform::IDENTITY;
    assert_eq!(objective.initial(&pose).expect("integer").valid_samples, 23);
    pose.0[3] = 0.25;
    assert_eq!(
        objective.initial(&pose).expect("fractional").valid_samples,
        22
    );
    pose.0[3] = 10.0;
    assert!(objective.score(&pose).is_none());
    assert!(objective.initial(&pose).is_err());
    pose.0[3] = f64::NAN;
    assert!(objective.initial(&pose).is_err());
    assert!(metric::Objective::new(&metric, &fixed, &moving, None).is_err());
}

#[test]
fn three_drivers_reject_disjoint_starts_but_skip_disjoint_trials() {
    let fixed = volume([3, 4, 5]);
    let moving = volume([3, 4, 6]);
    let metric = MutualInformationMetric::default();
    let engine = ImageRegistration::with_config(
        ClassicalConfig {
            max_iterations: 1,
            step_multiplier: 9.0,
            ..ClassicalConfig::default()
        },
        metric.clone(),
    );
    let run = |pose: &AffineTransform| {
        [
            engine.translation_registration_mutual_info(&moving, &fixed, pose),
            engine.rigid_registration_mutual_info(&moving, &fixed, pose),
            engine.affine_registration_mutual_info(&moving, &fixed, pose),
        ]
    };
    let mut pose = AffineTransform::IDENTITY;
    pose.0[3] = 0.125;
    for result in run(&pose) {
        let result = result.expect("disjoint trials are skipped");
        let score = metric
            .evaluate_transform(&fixed, &moving, &result.transform)
            .expect("accepted transform");
        assert_eq!(result.quality.mutual_information, score.value);
        assert_eq!(result.quality.final_cost, -score.value);
        assert!(score.valid_samples >= 15);
    }
    pose.0[3] = 20.0;
    assert!(run(&pose).iter().all(Result::is_err));
}
