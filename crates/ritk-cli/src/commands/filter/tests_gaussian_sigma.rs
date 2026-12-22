//! `--sigma` validation for `ritk filter gaussian` and `recursive-gaussian`
//! (sidecar of `smoothing.rs`, #1618).
#![expect(clippy::unwrap_used, reason = "ratchet RITK-UNWRAP-1")]

use super::run_gaussian;
use crate::commands::filter::spatial::run_recursive_gaussian;
use crate::commands::filter::{default_args, make_test_image, FilterKind};
use tempfile::tempdir;

/// `--sigma nan` used to take the `sigma > 0.0` false branch and write the
/// input unchanged; `inf` and negatives were silently skipped as well.
#[test]
fn gaussian_rejects_negative_and_non_finite_sigma_before_io() {
    for sigma in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0] {
        let dir = tempdir().unwrap();
        let input = dir.path().join("input.nii");
        let output = dir.path().join("out.nii");
        ritk_io::write_nifti(&input, &make_test_image()).unwrap();

        let mut args = default_args(input, output.clone(), FilterKind::Gaussian);
        args.smoothing.sigma = sigma;
        let err = run_gaussian(&args)
            .expect_err("invalid sigma must be rejected")
            .to_string();
        assert_eq!(
            err,
            format!("--sigma: smoothing sigma must be finite and >= 0 (0 disables smoothing), got {sigma}")
        );
        assert!(!output.exists(), "sigma {sigma}: no output on error");
    }
}

/// The recursive Gaussian has no identity sigma: `0` is rejected too.
#[test]
fn recursive_gaussian_rejects_invalid_sigma() {
    for sigma in [f64::NAN, f64::INFINITY, 0.0, -1.0] {
        let dir = tempdir().unwrap();
        let input = dir.path().join("input.nii");
        let output = dir.path().join("out.nii");
        ritk_io::write_nifti(&input, &make_test_image()).unwrap();

        let mut args = default_args(input, output.clone(), FilterKind::RecursiveGaussian);
        args.smoothing.sigma = sigma;
        let err = run_recursive_gaussian(&args)
            .expect_err("invalid sigma must be rejected")
            .to_string();
        assert_eq!(
            err,
            format!("--sigma: Gaussian sigma must be finite and > 0, got {sigma}")
        );
        assert!(!output.exists(), "sigma {sigma}: no output on error");
    }
}
