//! Tests for `ritk filter discrete-gaussian` (sidecar of `smoothing.rs`).
#![expect(clippy::unwrap_used, reason = "ratchet RITK-UNWRAP-1")]

use super::run_discrete_gaussian;
use crate::commands::filter::{default_args, make_test_image, FilterKind};
use ritk_filter::SpacingMode;
use tempfile::tempdir;

#[test]
fn test_filter_discrete_gaussian_creates_output() {
    let dir = tempdir().unwrap();
    let input = dir.path().join("input.nii");
    let output = dir.path().join("out.nii");

    ritk_io::write_nifti(&input, &make_test_image()).unwrap();

    let mut args = default_args(input, output.clone(), FilterKind::DiscreteGaussian);
    args.discrete.variance = 1.0;
    args.discrete.maximum_error = 0.01;
    args.discrete.spacing_mode = SpacingMode::Physical;
    run_discrete_gaussian(&args).expect("discrete-gaussian must succeed");
    let out_img = crate::commands::read_image(&output)
        .expect("discrete Gaussian output must be natively readable");
    assert_eq!(out_img.shape(), [5, 5, 5], "output shape must match input");
}

#[test]
fn test_filter_discrete_gaussian_sigma_zero_variance_is_noop_on_sum() {
    let dir = tempdir().unwrap();
    let input = dir.path().join("input.mha");
    let output = dir.path().join("out.mha");

    let image = make_test_image();
    let input_sum: f32 = image
        .data_slice()
        .expect("invariant: fixture storage is contiguous")
        .iter()
        .copied()
        .sum();
    ritk_io::write_metaimage(&input, &image).unwrap();

    let mut args = default_args(input, output.clone(), FilterKind::DiscreteGaussian);
    args.discrete.variance = 0.0;
    run_discrete_gaussian(&args).expect("zero-variance discrete Gaussian must succeed");
    let out_img =
        crate::commands::read_image(&output).expect("identity output must be natively readable");
    let output_sum: f32 = out_img
        .data_slice()
        .expect("contiguous native output")
        .iter()
        .copied()
        .sum();
    assert!(
        (input_sum - output_sum).abs() < 1e-3 * input_sum.abs().max(1.0),
        "discrete-gaussian zero variance must preserve voxel sum (input={input_sum}, output={output_sum})"
    );
}

/// A non-finite variance must be a clean error, not a panic (#1531). Before
/// this check `inf` reached `GaussianSigma::new(inf.sqrt()).expect(..)` and
/// `NaN` slipped past `variance < 0.0`; both panicked in production.
#[test]
fn test_filter_discrete_gaussian_rejects_non_finite_variance() {
    for variance in [f64::INFINITY, f64::NAN, f64::NEG_INFINITY] {
        let dir = tempdir().unwrap();
        let input = dir.path().join("input.nii");
        let output = dir.path().join("out.nii");
        ritk_io::write_nifti(&input, &make_test_image()).unwrap();

        let mut args = default_args(input, output.clone(), FilterKind::DiscreteGaussian);
        args.discrete.variance = variance;
        let err = run_discrete_gaussian(&args)
            .expect_err("non-finite variance must be rejected")
            .to_string();
        assert!(
            err.contains("--variance must be finite and >= 0"),
            "variance {variance}: unexpected error {err:?}"
        );
        assert!(!output.exists(), "variance {variance}: no output on error");
    }
}

/// A negative variance stays an error.
#[test]
fn test_filter_discrete_gaussian_rejects_negative_variance() {
    let dir = tempdir().unwrap();
    let input = dir.path().join("input.nii");
    let output = dir.path().join("out.nii");
    ritk_io::write_nifti(&input, &make_test_image()).unwrap();

    let mut args = default_args(input, output, FilterKind::DiscreteGaussian);
    args.discrete.variance = -1.0;
    assert!(run_discrete_gaussian(&args).is_err());
}
