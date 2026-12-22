use super::*;
use crate::classical::engine::metric::{HistogramEstimator, IntensityRange, NmiNormalization};

#[test]
fn registration_passes_fixed_and_moving_in_configured_range_order() {
    let dims = [4, 4, 4];
    let pattern: Vec<f64> = (0..64)
        .map(|i| {
            let z = i / 16;
            let y = (i / 4) % 4;
            let x = i % 4;
            (z * 11 + y * 5 + x * 3) as f64 / 57.0
        })
        .collect();
    // Fixed occupies [-1000, 1000]; moving occupies [0, 1].
    let fixed = Array3::from_vec(
        dims,
        pattern.iter().map(|&v| -1000.0 + 2000.0 * v).collect(),
    )
    .expect("valid dims");
    let moving = Array3::from_vec(dims, pattern).expect("valid dims");

    let metric = MutualInformationMetric::with_ranges(
        16,
        IntensityRange::try_new(-1000.0, 1000.0).expect("fixed range"),
        IntensityRange::try_new(0.0, 1.0).expect("moving range"),
        NmiNormalization::MeanEntropy,
        HistogramEstimator::MovingLinearPartialVolume,
    )
    .expect("valid metric");

    let expected = metric.compute(&fixed, &moving).expect("equal shapes");
    let swapped = metric.compute(&moving, &fixed).expect("equal shapes");
    assert_ne!(
        expected, swapped,
        "disjoint asymmetric ranges must distinguish (fixed, moving) from (moving, fixed)"
    );

    let registration = ImageRegistration::with_config(
        ClassicalConfig {
            max_iterations: 0,
            ..ClassicalConfig::default()
        },
        metric,
    );
    let identity = crate::types::AffineTransform::IDENTITY;
    let rigid = registration
        .rigid_registration_mutual_info(&moving, &fixed, &identity)
        .expect("rigid");
    let translation = registration
        .translation_registration_mutual_info(&moving, &fixed, &identity)
        .expect("translation");
    let affine = registration
        .affine_registration_mutual_info(&moving, &fixed, &identity)
        .expect("affine");

    assert_eq!(rigid.quality.mutual_information, expected);
    assert_eq!(translation.quality.mutual_information, expected);
    assert_eq!(affine.quality.mutual_information, expected);
}

#[test]
fn affine_registration_reduces_shear_misalignment() {
    let dims = [12, 12, 12];
    let fixed = smooth_volume(dims, [0.0; 3]);
    let shear_transform = crate::types::AffineTransform::new([
        1.0, 0.20, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ]);
    let moving = crate::classical::spatial::apply_transform(&fixed, &shear_transform);
    let metric = MutualInformationMetric::default();
    let initial_mi = metric.compute(&fixed, &moving).expect("equal shapes");

    // Preserve the original 0.10 shear search step and the nearest-generated
    // input phantom. The optimization itself samples continuously.
    let registration = ImageRegistration::with_config(
        ClassicalConfig {
            max_iterations: 20,
            tolerance: 1e-6,
            step_multiplier: 5.0,
        },
        metric,
    );
    let result = registration
        .affine_registration_mutual_info(&moving, &fixed, &crate::types::AffineTransform::IDENTITY)
        .expect("affine registration");

    let m = &result.transform.0;
    let row0_dot_row1 = m[0] * m[4] + m[1] * m[5] + m[2] * m[6];

    assert!(
        result.quality.mutual_information > initial_mi,
        "12-DOF affine registration must improve MI on a sheared volume: {initial_mi} -> {}",
        result.quality.mutual_information
    );
    assert!(
        (m[1] + 0.20).abs() < 1e-12
            && [m[0], m[5], m[10]]
                .iter()
                .all(|scale| (scale - 1.0).abs() < 1e-12),
        "12-DOF affine registration must move toward inverse xy shear (-0.20), got {:?}",
        m
    );
    assert!(
        row0_dot_row1.abs() > 0.05,
        "recovered transform must contain genuine non-orthogonal shear (dot={row0_dot_row1}), got {:?}",
        m
    );
    assert!(
        matches!(
            result.spatial,
            crate::classical::spatial::SpatialTransform::Affine { .. }
        ),
        "sheared result must be classified as Affine, got {:?}",
        result.spatial
    );
}
