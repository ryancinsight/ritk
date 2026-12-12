use super::*;
use coeus_core::SequentialBackend;
use ritk_image::tensor::Tensor;

type B = SequentialBackend;

fn make_tensor_1d(vals: Vec<f32>) -> Tensor<f32, B> {
    let n = vals.len();
    let device = Default::default();
    Tensor::<f32, B>::from_slice_on([n], &vals, &device).expect("test fixture tensor build failed")
}

// ── validate_tensor ────────────────────────────────────────────────────

#[test]
fn validate_tensor_within_bounds_passes() {
    let t = make_tensor_1d(vec![0.0, 500.0, -500.0]);
    let config = ValidationConfig::default().with_value_bounds(-1e6, 1e6);
    assert!(validate_tensor(&t, &config).is_ok());
}

#[test]
fn validate_tensor_above_max_fails() {
    let t = make_tensor_1d(vec![0.0, 2e6]);
    let config = ValidationConfig::default().with_value_bounds(-1e6, 1e6);
    assert!(
        validate_tensor(&t, &config).is_err(),
        "tensor with value > max_value must fail validation"
    );
}

#[test]
fn validate_tensor_skipped_when_checks_disabled() {
    // Values well outside bounds, but check is disabled.
    let t = make_tensor_1d(vec![1e10]);
    let config = ValidationConfig::default().without_numerical_checks();
    assert!(
        validate_tensor(&t, &config).is_ok(),
        "validation must be skipped when check_numerical_stability = false"
    );
}

/// Regression for #1209: a NaN must fail the default (enabled) check even
/// though `f32::min`/`f32::max` drop it from the bounds fold.
#[test]
fn validate_tensor_rejects_nan_with_default_config() {
    let config = ValidationConfig::default();
    for vals in [vec![0.5, f32::NAN, 2.0], vec![f32::NAN; 4]] {
        assert!(
            validate_tensor(&make_tensor_1d(vals.clone()), &config).is_err(),
            "{vals:?} must fail the NaN/Inf check"
        );
    }
}

/// Regression for #1209: the NaN/Inf check must not depend on the value bounds.
#[test]
fn validate_tensor_rejects_non_finite_without_value_bounds() {
    let config = ValidationConfig {
        min_value: None,
        max_value: None,
        ..ValidationConfig::default()
    };
    for bad in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        assert!(validate_tensor(&make_tensor_1d(vec![1.0, bad]), &config).is_err());
    }
    assert!(validate_tensor(&make_tensor_1d(vec![1.0, 3e9]), &config).is_ok());
}

#[test]
fn validate_tensor_applies_each_bound_independently() {
    let upper_only = ValidationConfig {
        min_value: None,
        max_value: Some(10.0),
        ..ValidationConfig::default()
    };
    assert!(validate_tensor(&make_tensor_1d(vec![-1e9, 5.0]), &upper_only).is_ok());
    assert!(validate_tensor(&make_tensor_1d(vec![11.0]), &upper_only).is_err());
    let config = ValidationConfig {
        min_value: Some(0.0),
        max_value: None,
        ..ValidationConfig::default()
    };
    assert!(validate_tensor(&make_tensor_1d(vec![-0.5]), &config).is_err());
    assert!(validate_tensor(&make_tensor_1d(vec![1e9]), &config).is_ok());
}

// ── validate_learning_rate ─────────────────────────────────────────────

#[test]
fn validate_lr_typical_passes() {
    assert!(validate_learning_rate(1e-3).is_ok());
    assert!(validate_learning_rate(0.1).is_ok());
    assert!(validate_learning_rate(1.0).is_ok());
}

#[test]
fn validate_lr_zero_fails() {
    assert!(validate_learning_rate(0.0).is_err(), "lr = 0 must fail");
}

#[test]
fn validate_lr_negative_fails() {
    assert!(
        validate_learning_rate(-1e-4).is_err(),
        "negative lr must fail"
    );
}

#[test]
fn validate_lr_too_large_fails() {
    assert!(validate_learning_rate(11.0).is_err(), "lr > 10 must fail");
}

#[test]
fn validate_lr_too_small_fails() {
    assert!(
        validate_learning_rate(1e-11).is_err(),
        "lr < 1e-10 must fail"
    );
}

// ── validate_iterations ──────────────────────────────────────────────

#[test]
fn validate_iterations_typical_passes() {
    assert!(validate_iterations(1).is_ok());
    assert!(validate_iterations(100).is_ok());
    assert!(validate_iterations(1_000_000).is_ok());
}

#[test]
fn validate_iterations_zero_fails() {
    assert!(validate_iterations(0).is_err(), "iterations = 0 must fail");
}

#[test]
fn validate_iterations_overflow_fails() {
    assert!(
        validate_iterations(1_000_001).is_err(),
        "iterations > 1_000_000 must fail"
    );
}

// ── validate_histogram_params ─────────────────────────────────────────

#[test]
fn validate_histogram_typical_passes() {
    assert!(validate_histogram_params(32, 0.0, 255.0).is_ok());
}

#[test]
fn validate_histogram_one_bin_fails() {
    assert!(
        validate_histogram_params(1, 0.0, 1.0).is_err(),
        "num_bins = 1 must fail"
    );
}

#[test]
fn validate_histogram_too_many_bins_fails() {
    assert!(
        validate_histogram_params(1025, 0.0, 1.0).is_err(),
        "num_bins > 1024 must fail"
    );
}

#[test]
fn validate_histogram_inverted_range_fails() {
    assert!(
        validate_histogram_params(32, 1.0, 0.0).is_err(),
        "min >= max must fail"
    );
}

#[test]
fn validate_histogram_equal_bounds_fails() {
    assert!(
        validate_histogram_params(32, 5.0, 5.0).is_err(),
        "min == max must fail"
    );
}

// ── validate_lbfgs_history_size ─────────────────────────────────────────

#[test]
fn validate_lbfgs_typical_passes() {
    assert!(validate_lbfgs_history_size(5).is_ok());
    assert!(validate_lbfgs_history_size(100).is_ok());
}

#[test]
fn validate_lbfgs_zero_fails() {
    assert!(
        validate_lbfgs_history_size(0).is_err(),
        "history_size = 0 must fail"
    );
}

#[test]
fn validate_lbfgs_too_large_fails() {
    assert!(
        validate_lbfgs_history_size(101).is_err(),
        "history_size > 100 must fail"
    );
}
