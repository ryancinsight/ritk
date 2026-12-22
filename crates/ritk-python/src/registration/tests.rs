//! Geometry checks at the deformable-registration boundary (#1237).

use super::ensure_same_grid;
use super::syn::py_convert::{load_matching_inputs, to_py_pair};
use crate::image::{vec_to_image, PyImage, ScalarImage};
use ritk_image::file_axes_direction;
use ritk_spatial::{Point, Spacing};
use std::sync::Arc;

fn image(origin: [f64; 3], spacing: [f64; 3]) -> ScalarImage {
    vec_to_image(
        vec![0.0; 8],
        [2, 2, 2],
        Point::new(origin),
        Spacing::new(spacing),
        file_axes_direction(),
    )
}

fn py(image: ScalarImage) -> PyImage {
    PyImage {
        inner: Arc::new(image),
    }
}

#[test]
fn same_grid_accepts_identical_geometry() {
    let fixed = image([0.0; 3], [2.0; 3]);
    assert!(ensure_same_grid("moving image", &fixed, &image([0.0; 3], [2.0; 3])).is_ok());
}

#[test]
fn same_shape_with_a_shifted_origin_or_other_spacing_is_refused() {
    let fixed = image([0.0; 3], [2.0; 3]);
    let shifted = image([10.0, 0.0, 0.0], [2.0; 3]);
    let finer = image([0.0; 3], [1.0, 2.0, 2.0]);
    for moving in [shifted, finer] {
        // The message is a PyErr, which needs an interpreter to render.
        assert!(ensure_same_grid("moving image", &fixed, &moving).is_err());
    }
}

#[test]
fn matching_inputs_refuse_a_moving_image_on_another_grid() {
    let fixed = py(image([0.0; 3], [2.0; 3]));
    let moving = py(image([10.0, 0.0, 0.0], [2.0; 3]));
    assert!(load_matching_inputs(&fixed, &moving).is_err());
}

/// Both SyN outputs sit on the fixed index grid at the midpoint.
#[test]
fn syn_pair_labels_both_outputs_with_the_fixed_geometry() {
    let fixed = py(image([1.0, 2.0, 3.0], [2.0; 3]));
    let moving = py(image([1.0, 2.0, 3.0], [2.0; 3]));
    let inputs = load_matching_inputs(&fixed, &moving).expect("matching grids");
    let (warped_fixed, warped_moving) = to_py_pair(vec![0.0; 8], vec![1.0; 8], &inputs);
    for output in [&warped_fixed, &warped_moving] {
        assert_eq!(output.inner.origin(), fixed.inner.origin());
        assert_eq!(output.inner.spacing(), fixed.inner.spacing());
        assert_eq!(output.inner.direction(), fixed.inner.direction());
    }
}

/// The Demons `sigma_diffusion` and level-set `smoothing_sigma` arguments
/// used `GaussianSigma::new`, which turned `NaN`, `inf` and negatives into
/// "no smoothing" (#1618). `0` stays the documented way to disable it.
#[test]
fn smoothing_sigma_rejects_invalid_and_keeps_zero_as_off() {
    use super::smoothing_sigma;
    for sigma in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0] {
        assert!(
            smoothing_sigma("sigma_diffusion", sigma).is_err(),
            "{sigma}"
        );
    }
    assert!(matches!(smoothing_sigma("sigma_diffusion", 0.0), Ok(None)));
    assert!(matches!(
        smoothing_sigma("sigma_diffusion", 1.5),
        Ok(Some(sigma)) if sigma.get() == 1.5
    ));
}
