//! Mattes (box × cubic B-spline) estimator of the classical engine metric.

use super::*;
use crate::classical::engine::{ClassicalConfig, ImageRegistration};

fn samples(count: usize) -> (Vec<f64>, Vec<f64>) {
    let fixed: Vec<f64> = (0..count)
        .map(|i| (i as f64 * 0.618_034).fract() * 100.0)
        .collect();
    let moving = fixed
        .iter()
        .enumerate()
        .map(|(i, &f)| (f / 15.0).cos() * 40.0 + (i as f64 * 0.414_214).fract() * 10.0)
        .collect();
    (fixed, moving)
}

fn mattes(normalization: NmiNormalization) -> MutualInformationMetric {
    MutualInformationMetric::with_ranges(
        24,
        IntensityRange::try_new(0.0, 100.0).expect("fixed range"),
        IntensityRange::try_new(-45.0, 55.0).expect("moving range"),
        normalization,
        HistogramEstimator::MattesCubicBSpline,
    )
    .expect("valid metric")
}

#[test]
fn mattes_estimator_needs_padding_bins() {
    let range = IntensityRange::try_new(0.0, 1.0).expect("range");
    let error = MutualInformationMetric::with_ranges(
        4,
        range,
        range,
        NmiNormalization::MeanEntropy,
        HistogramEstimator::MattesCubicBSpline,
    )
    .expect_err("four bins leave no interior bin");
    assert!(matches!(
        error,
        RegistrationError::InvalidInput(message)
            if message == "MattesCubicBSpline mutual information requires at least 5 bins, got 4"
    ));
}

/// Analytic `∂value/∂moving[k]` against central differences for both
/// normalizations. The objective is `C²` in each moving sample, so the FD
/// error is `O(h²)`: about 1e-12 at `h = 1e-4` on a 100-unit range.
#[test]
fn moving_derivative_matches_finite_differences() {
    let (fixed, moving) = samples(400);
    let mut mask = vec![true; fixed.len()];
    mask[3] = false;
    for normalization in [
        NmiNormalization::Unnormalized,
        NmiNormalization::MeanEntropy,
        NmiNormalization::JointEntropy,
    ] {
        let metric = mattes(normalization);
        let mut derivative = vec![f64::NAN; moving.len()];
        let value = metric
            .value_and_moving_derivative(&fixed, &moving, Some(&mask), &mut derivative)
            .expect("finite samples");
        assert_eq!(
            value,
            metric
                .compute_masked_samples(&fixed, &moving, Some(&mask))
                .expect("finite samples")
        );
        assert_eq!(derivative[3], 0.0, "unselected samples have no derivative");
        let h = 1e-4;
        for k in (0..moving.len()).step_by(9).filter(|&k| mask[k]) {
            let mut probe = moving.clone();
            probe[k] += h;
            let plus = metric
                .compute_masked_samples(&fixed, &probe, Some(&mask))
                .expect("finite");
            probe[k] = moving[k] - h;
            let minus = metric
                .compute_masked_samples(&fixed, &probe, Some(&mask))
                .expect("finite");
            let fd = (plus - minus) / (2.0 * h);
            assert!(
                (derivative[k] - fd).abs() <= 1e-8 * (1.0 + fd.abs()) + 1e-10,
                "{normalization:?} sample {k}: analytic {} vs FD {fd}",
                derivative[k]
            );
        }
    }
}

/// The hill-climbing translation search converges with the Mattes estimator:
/// it recovers the known one-voxel shift exactly.
#[test]
fn translation_registration_converges_with_mattes_estimator() {
    let fixed = Array3::from_vec(
        [5, 5, 5],
        (0..125)
            .map(|index| {
                let z = index / 25;
                let y = (index / 5) % 5;
                let x = index % 5;
                f64::from((z * z + 3 * y + 7 * x) as u32)
            })
            .collect(),
    )
    .expect("valid dims");
    let shift = crate::types::AffineTransform::new([
        1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ]);
    let moving = crate::classical::spatial::apply_transform(&fixed, &shift);
    let range = IntensityRange::try_new(0.0, 60.0).expect("range");
    let metric = MutualInformationMetric::with_ranges(
        16,
        range,
        range,
        NmiNormalization::MeanEntropy,
        HistogramEstimator::MattesCubicBSpline,
    )
    .expect("valid metric");
    let initial = metric.compute(&fixed, &moving).expect("equal shapes");
    let registration = ImageRegistration::with_config(
        ClassicalConfig {
            max_iterations: 4,
            tolerance: 0.0,
            step_multiplier: 1.0,
        },
        metric,
    );
    let result = registration
        .translation_registration_mutual_info(
            &moving,
            &fixed,
            &crate::types::AffineTransform::IDENTITY,
        )
        .expect("translation registration");
    assert_eq!(result.transform.0[3], -1.0);
    assert_eq!(result.transform.0[7], 0.0);
    assert_eq!(result.transform.0[11], 0.0);
    assert!(result.quality.mutual_information > initial);
}
