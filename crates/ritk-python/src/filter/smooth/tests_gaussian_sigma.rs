//! Recursive-Gaussian bindings validate `sigma` before any image work (#1618).
//!
//! A raw `NaN` or `0` used to reach the Deriche coefficients, so
//! `recursive_gaussian_directional` and `gradient_recursive_gaussian` returned a
//! non-finite image instead of raising.

use super::recursive_gaussian_directional;
use crate::color::gradient_recursive_gaussian;
use crate::image::{vec_to_image, PyImage};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use ritk_core::spatial::{Direction, Point, Spacing};
use std::sync::Arc;

fn image() -> PyImage {
    Python::initialize();
    PyImage {
        inner: Arc::new(vec_to_image(
            (0..27).map(|v| v as f32).collect(),
            [3, 3, 3],
            Point::new([0.0; 3]),
            Spacing::new([1.0; 3]),
            Direction::identity(),
        )),
    }
}

const INVALID: [f64; 5] = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -1.0];

#[test]
fn directional_rejects_invalid_sigma_with_value_error() {
    let image = image();
    for sigma in INVALID {
        Python::attach(|py| {
            let err = recursive_gaussian_directional(py, &image, sigma, 1, 2)
                .err()
                .unwrap_or_else(|| panic!("sigma {sigma} must be rejected"));
            assert!(
                PyErr::from(err).is_instance_of::<PyValueError>(py),
                "{sigma}"
            );
        });
    }
    Python::attach(|py| {
        assert!(recursive_gaussian_directional(py, &image, 1.0, 1, 2).is_ok());
    });
}

#[test]
fn gradient_recursive_gaussian_rejects_invalid_sigma_with_value_error() {
    let image = image();
    for sigma in INVALID {
        Python::attach(|py| {
            let err = gradient_recursive_gaussian(py, &image, sigma)
                .err()
                .unwrap_or_else(|| panic!("sigma {sigma} must be rejected"));
            assert!(
                PyErr::from(err).is_instance_of::<PyValueError>(py),
                "{sigma}"
            );
        });
    }
}
