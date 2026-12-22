//! Gaussian and label-Gaussian interpolation (#1612), checked against ITK's
//! `itkGaussianInterpolateImageFunction.hxx` and
//! `itkLabelImageGaussianInterpolateImageFunction.hxx`.

use crate::interpolation::{
    GaussianInterpolator, InvalidGaussianInterpolation, LabelGaussianInterpolator,
};
use aequitas::systems::si::{quantities::Length, units::Millimeter};
use coeus_core::MoiraiBackend;
use coeus_tensor::Tensor;
use ritk_core::interpolation::Interpolator;
use ritk_spatial::Spacing;

type TestBackend = MoiraiBackend;

fn mm<const D: usize>(values: [f64; D]) -> [Length; D] {
    values.map(Length::from_unit::<Millimeter>)
}

fn run<I: Interpolator<TestBackend>, const D: usize>(
    interpolator: &I,
    shape: [usize; D],
    values: &[f32],
    points: &[f32],
) -> Vec<f32> {
    let data = Tensor::<f32, TestBackend>::from_slice(shape, values).expect("valid tensor");
    let indices = Tensor::<f32, TestBackend>::from_slice([points.len() / D, D], points)
        .expect("valid tensor");
    interpolator
        .interpolate(&data, indices)
        .to_vec()
        .expect("host tensor")
}

#[test]
fn gaussian_of_constant_image_is_the_constant() {
    let spacing = Spacing::new([3.0, 1.0, 0.5]);
    let gaussian =
        GaussianInterpolator::<3>::new(mm([2.4, 0.8, 0.4]), 4.0, &spacing).expect("valid");
    let points = [0.0, 0.0, 0.0, 2.3, 1.7, 0.4, 5.0, 4.0, 3.0, -0.4, 2.0, 1.0];
    for value in run(&gaussian, [4, 5, 6], &[7.25; 120], &points) {
        assert!((value - 7.25).abs() < 1e-5, "got {value}");
    }
}

#[test]
fn gaussian_of_linear_ramp_at_voxel_centre_with_small_sigma_is_the_sample() {
    // Symmetric weights about a voxel centre leave a linear ramp unchanged.
    let shape = [5, 6, 7];
    let values: Vec<f32> = (0..210)
        .map(|i| (2 * (i % 7) + 3 * ((i / 7) % 6) + 5 * (i / 42)) as f32)
        .collect();
    let spacing = Spacing::new([3.0, 1.0, 0.5]);
    let gaussian =
        GaussianInterpolator::<3>::new(mm([0.9, 0.3, 0.15]), 3.0, &spacing).expect("valid");
    for (x, y, z) in [(3, 2, 2), (1, 1, 1), (5, 4, 3)] {
        let got = run(&gaussian, shape, &values, &[x as f32, y as f32, z as f32])[0];
        let want = (2 * x + 3 * y + 5 * z) as f32;
        assert!(
            (got - want).abs() < 1e-4,
            "at ({x},{y},{z}) got {got}, want {want}"
        );
    }
}

#[test]
fn gaussian_matches_hand_evaluated_erf_weights() {
    // sigma = 1 voxel, alpha = 1, x = 1.25: taps 0..3 with
    // w_i = erf((i + 0.5 - 1.25)/√2) - erf((i - 0.5 - 1.25)/√2).
    let w = [
        0.373_136_391_026_102_2,
        0.744_157_946_612_111,
        0.591_287_801_300_442,
    ];
    let want = (w[1] * 10.0 + w[2] * 20.0) / (w[0] + w[1] + w[2]);
    let gaussian = GaussianInterpolator::<2>::new(mm([1.0, 1.0]), 1.0, &Spacing::new([1.0, 1.0]))
        .expect("valid");
    let got = run(&gaussian, [1, 4], &[0.0, 10.0, 20.0, 30.0], &[1.25, 0.0])[0];
    assert!(
        (f64::from(got) - want).abs() < 1e-5,
        "got {got}, want {want}"
    );
}

#[test]
fn gaussian_sigma_is_physical() {
    let values: Vec<f32> = (0..20).map(|i| ((i * 7) % 11) as f32).collect();
    let points = [1.3, 2.6, 2.5, 1.0];
    let unit = GaussianInterpolator::<2>::new(mm([1.0, 1.0]), 2.0, &Spacing::new([1.0, 1.0]));
    let wide = GaussianInterpolator::<2>::new(mm([2.0, 3.0]), 2.0, &Spacing::new([2.0, 3.0]));
    let unit = run(&unit.expect("valid"), [4, 5], &values, &points);
    let wide = run(&wide.expect("valid"), [4, 5], &values, &points);
    assert_eq!(unit, wide, "sigma/spacing is what matters");
}

#[test]
fn gaussian_without_voxels_in_window_returns_background() {
    let gaussian = GaussianInterpolator::<2>::new(mm([1.0, 1.0]), 1.0, &Spacing::new([1.0, 1.0]))
        .expect("valid");
    let got = run(
        &gaussian,
        [2, 2],
        &[5.0; 4],
        &[9.0, 0.0, f32::NAN, 0.0, f32::INFINITY, 1.0],
    );
    assert_eq!(got, vec![0.0, 0.0, 0.0]);
}

#[test]
fn gaussian_rejects_non_positive_or_non_finite_parameters() {
    let spacing = Spacing::new([1.0, 2.0]);
    for (sigma, axis) in [([0.0, 1.0], 0), ([1.0, -2.0], 1), ([f64::NAN, 1.0], 0)] {
        let err = GaussianInterpolator::<2>::new(mm(sigma), 1.0, &spacing).expect_err("rejected");
        assert!(
            matches!(err, InvalidGaussianInterpolation::Sigma { axis: a, .. } if a == axis),
            "{err}"
        );
    }
    for alpha in [0.0, -1.0, f64::INFINITY] {
        let err =
            LabelGaussianInterpolator::new(mm([1.0, 1.0]), alpha, &spacing).expect_err("rejected");
        assert!(
            matches!(err, InvalidGaussianInterpolation::Alpha(_)),
            "{err}"
        );
    }
}

#[test]
fn label_gaussian_returns_majority_label_not_the_mean() {
    // 3x3 window (sigma 10 voxels, alpha 0.1 → cutoff 1): label 9 at the centre
    // and three corners, label 4 on the four edges and one corner.
    #[rustfmt::skip]
    let labels = [
        9.0, 4.0, 9.0,
        4.0, 9.0, 4.0,
        4.0, 4.0, 9.0,
    ];
    let spacing = Spacing::new([1.0, 1.0]);
    let label = LabelGaussianInterpolator::new(mm([10.0, 10.0]), 0.1, &spacing).expect("valid");
    assert_eq!(run(&label, [3, 3], &labels, &[1.0, 1.0]), vec![4.0]);
    let mean = GaussianInterpolator::<2>::new(mm([10.0, 10.0]), 0.1, &spacing).expect("valid");
    let mean = run(&mean, [3, 3], &labels, &[1.0, 1.0])[0];
    assert!(mean > 4.5 && mean < 8.5, "the mean invents a label: {mean}");
}

#[test]
fn label_gaussian_returns_labels_present_in_the_window() {
    let labels: Vec<f32> = (0..60).map(|i| ((i * 13) % 5) as f32 * 10.0).collect();
    let spacing = Spacing::new([2.0, 1.0, 1.0]);
    let label = LabelGaussianInterpolator::new(mm([2.0, 1.0, 1.0]), 1.0, &spacing).expect("valid");
    let points = [0.3, 1.6, 0.2, 4.0, 3.0, 2.0, 2.5, 2.5, 1.5, 1.0, 0.0, 1.0];
    let got = run(&label, [3, 4, 5], &labels, &points);
    for (value, point) in got.iter().zip(points.chunks_exact(3)) {
        assert!(
            labels.contains(value),
            "{value} at {point:?} is not a label"
        );
    }
    // At a voxel centre with a small sigma the voxel's own label wins.
    let near = LabelGaussianInterpolator::new(mm([0.2, 0.1, 0.1]), 1.0, &spacing).expect("valid");
    let got = run(&near, [3, 4, 5], &labels, &[4.0, 3.0, 2.0, 1.0, 2.0, 0.0]);
    assert_eq!(got, vec![labels[2 * 20 + 3 * 5 + 4], labels[2 * 5 + 1]]);
}

#[test]
fn label_gaussian_tie_goes_to_the_first_label_in_raster_order() {
    // x = 0.5 weights both voxels by erf(1/√2): ITK keeps the first maximum.
    let spacing = Spacing::new([1.0, 1.0]);
    let label = LabelGaussianInterpolator::new(mm([1.0, 1.0]), 2.0, &spacing).expect("valid");
    assert_eq!(run(&label, [1, 2], &[5.0, 8.0], &[0.5, 0.0]), vec![5.0]);
    assert_eq!(run(&label, [1, 2], &[8.0, 5.0], &[0.5, 0.0]), vec![8.0]);
}
