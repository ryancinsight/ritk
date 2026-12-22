//! Histogram-based Mutual Information variants plus entropy pyfunction wrappers.
//!
//! Delegates all variants to `ritk_statistics::information`:
//! - "standard":   hard equal-width interval assignment — `mutual_information`
//! - "normalized": symmetric uncertainty 2·I/(H(A)+H(B)) ∈ `[0, 1]` — `symmetric_uncertainty`
//! - "mattes":     box (fixed) × cubic B-spline (moving) Parzen windows (Mattes 2003)
//!   — `mutual_information_mattes`
//!
//! New entrypoints:
//! - `compute_entropy`: marginal entropy H(X).
//! - `compute_joint_entropy`: joint entropy H(X,Y).
//! - `compute_symmetric_uncertainty`: SU = 2·MI/(H(X)+H(Y)) ∈ `[0, 1]`.

use anyhow::Result;
use pyo3::prelude::*;
use ritk_statistics::information::{
    joint_entropy as core_joint_entropy, marginal_entropy as core_marginal_entropy,
    mutual_information as core_mi, mutual_information_mattes as core_mi_mattes,
    symmetric_uncertainty as core_su, ParzenWindow,
};

use crate::errors::{RitkPyError, RitkResult};
use crate::image::{image_to_vec, PyImage};

/// Histogram-based MI with configurable binning strategy.
///
/// `variant` must be one of `"mattes"`, `"standard"`, `"normalized"`.
pub(super) fn mi_slices(a: &[f32], b: &[f32], num_bins: usize, variant: &str) -> Result<f64> {
    match variant {
        "mattes" => core_mi_mattes(a, b, num_bins),
        "standard" => core_mi(a, b, num_bins),
        "normalized" => core_su(a, b, num_bins),
        _ => unreachable!("variant validated before mi_slices"),
    }
}

/// Smallest `num_bins` each MI variant accepts, or `None` for an unknown variant.
///
/// Mattes needs the cubic window's minimum, `ParzenWindow::minimum_bins` (5:
/// ITK's two padding bins at each end plus one interior bin); the hard-binned
/// variants need 2.
fn variant_minimum_bins(variant: &str) -> Option<usize> {
    match variant {
        "mattes" => Some(ParzenWindow::CubicBSpline.minimum_bins()),
        "standard" | "normalized" => Some(2),
        _ => None,
    }
}

/// Marginal Shannon entropy H(X) of a single image.
///
/// # Formula
/// H(X) = −Σₖ p(k) log p(k) in nats.
/// Constant images have zero entropy. Nonfinite samples are rejected.
///
/// # Arguments
/// - `image`: 3D image.
/// - `num_bins`: histogram bins (default 64).
#[pyfunction]
#[pyo3(signature = (image, num_bins=64))]
pub fn compute_entropy(image: &PyImage, num_bins: usize) -> RitkResult<f64> {
    let (a, _) = image_to_vec(&image.inner);
    if num_bins < 2 {
        return Err(RitkPyError::value("num_bins must be >= 2"));
    }
    core_marginal_entropy(&a, num_bins).map_err(|e| RitkPyError::runtime(e.to_string()))
}

/// Joint entropy H(X,Y) between two images.
///
/// Both images must have identical shapes.
///
/// # Formula
/// H(X,Y) = −Σⱼₖ p(j,k) log p(j,k) in nats.
/// Nonfinite samples in either image are rejected.
///
/// # Arguments
/// - `num_bins`: histogram bins per axis (default 64).
#[pyfunction]
#[pyo3(signature = (fixed, moving, num_bins=64))]
pub fn compute_joint_entropy(
    fixed: &PyImage,
    moving: &PyImage,
    num_bins: usize,
) -> RitkResult<f64> {
    let (a, shape_a) = image_to_vec(&fixed.inner);
    let (b, shape_b) = image_to_vec(&moving.inner);
    if shape_a != shape_b {
        return Err(RitkPyError::value(format!(
            "shape mismatch: fixed {:?} != moving {:?}",
            shape_a, shape_b
        )));
    }
    if num_bins < 2 {
        return Err(RitkPyError::value("num_bins must be >= 2"));
    }
    core_joint_entropy(&a, &b, num_bins).map_err(|e| RitkPyError::runtime(e.to_string()))
}

/// Symmetric uncertainty SU(X,Y) = 2·I(X;Y) / (H(X) + H(Y)) ∈ \[0,1\].
///
/// Both images must have identical shapes.
///
/// # Formula (Fayyad & Irani 1993)
/// SU = 2·I(X;Y) / (H(X) + H(Y))
///
/// SU=1 iff X=Y (or X is a deterministic function of Y); SU=0 iff X and Y are independent.
///
/// # Arguments
/// - `num_bins`: histogram bins per axis (default 64).
#[pyfunction]
#[pyo3(signature = (fixed, moving, num_bins=64))]
pub fn compute_symmetric_uncertainty(
    fixed: &PyImage,
    moving: &PyImage,
    num_bins: usize,
) -> RitkResult<f64> {
    let (a, shape_a) = image_to_vec(&fixed.inner);
    let (b, shape_b) = image_to_vec(&moving.inner);
    if shape_a != shape_b {
        return Err(RitkPyError::value(format!(
            "shape mismatch: fixed {:?} != moving {:?}",
            shape_a, shape_b
        )));
    }
    if num_bins < 2 {
        return Err(RitkPyError::value("num_bins must be >= 2"));
    }
    core_su(&a, &b, num_bins).map_err(|e| RitkPyError::runtime(e.to_string()))
}

/// Mutual information between two images.
///
/// Both images must have identical shapes.
///
/// # Arguments
/// - `num_bins`: histogram bins per axis (default 64).
/// - `variant`: `"mattes"` (default), `"standard"`, or `"normalized"`.
///
/// # Formula
/// MI = H(A) + H(B) − H(A,B) in nats (except normalized, dimensionless).
/// Standard uses equal-width hard bins; Mattes uses a zero-order B-spline
/// window on `fixed` and a cubic B-spline window on `moving` (ITK layout).
///
/// # Errors
/// `ValueError` for an unknown variant, a shape mismatch, or fewer than 5
/// bins for `"mattes"` (2 for the other variants).
/// Nonfinite samples in either image are rejected.
#[pyfunction]
#[pyo3(signature = (fixed, moving, num_bins=64, variant="mattes"))]
pub fn compute_mutual_information(
    fixed: &PyImage,
    moving: &PyImage,
    num_bins: usize,
    variant: &str,
) -> RitkResult<f64> {
    let (a, shape_a) = image_to_vec(&fixed.inner);
    let (b, shape_b) = image_to_vec(&moving.inner);
    if shape_a != shape_b {
        return Err(RitkPyError::value(format!(
            "shape mismatch: fixed {:?} != moving {:?}",
            shape_a, shape_b
        )));
    }
    let Some(minimum_bins) = variant_minimum_bins(variant) else {
        return Err(RitkPyError::value(format!(
            "unknown variant '{variant}'; expected one of: mattes, standard, normalized"
        )));
    };
    if num_bins < minimum_bins {
        return Err(RitkPyError::value(format!(
            "num_bins must be >= {minimum_bins} for variant '{variant}'"
        )));
    }
    mi_slices(&a, &b, num_bins, variant).map_err(|e| RitkPyError::runtime(e.to_string()))
}

#[cfg(test)]
mod tests {
    #![expect(clippy::unwrap_used, reason = "ratchet RITK-UNWRAP-1")]
    use super::*;

    #[test]
    fn mi_self_exceeds_constant() {
        // Analytical: MI(A,A) = H(A) > 0 for non-constant A.
        // MI(A, constant) = 0 since H(constant) = 0.
        let a: Vec<f32> = (0..32).map(|x| x as f32).collect();
        let b_const: Vec<f32> = vec![5.0_f32; 32];
        let mi_self = mi_slices(&a, &a, 16, "standard").unwrap();
        let mi_const = mi_slices(&a, &b_const, 16, "standard").unwrap();
        assert!(
            mi_self > 0.0,
            "MI(A,A) must be positive for non-constant A, got {mi_self}"
        );
        assert!(
            mi_const.abs() < 1e-10,
            "MI(A,constant) must be 0, got {mi_const}"
        );
    }

    #[test]
    fn mi_normalized_variant_in_zero_one() {
        // SU = 2·I/(H(A)+H(B)) ∈ [0,1].
        let a: Vec<f32> = (0..64).map(|x| (x % 16) as f32).collect();
        let b: Vec<f32> = (0..64).map(|x| ((x + 4) % 16) as f32).collect();
        let su = mi_slices(&a, &b, 16, "normalized").unwrap();
        assert!(
            (0.0..=1.0).contains(&su),
            "symmetric uncertainty must be in [0,1], got {su}"
        );
    }

    #[test]
    fn mi_normalized_identical_is_one() {
        // SU(X,X) = 2·H(X)/(H(X)+H(X)) = 1.0.
        let a: Vec<f32> = (0..64).map(|x| (x % 8) as f32).collect();
        let su = mi_slices(&a, &a, 16, "normalized").unwrap();
        assert!((su - 1.0).abs() < 1e-9, "SU(X,X) must equal 1.0, got {su}");
    }

    #[test]
    fn variant_minimum_bins_follow_the_window_layout() {
        // Mattes: 2 padding bins at each end + 1 interior bin (ITK v4 metric).
        assert_eq!(variant_minimum_bins("mattes"), Some(5));
        assert_eq!(variant_minimum_bins("standard"), Some(2));
        assert_eq!(variant_minimum_bins("normalized"), Some(2));
        assert_eq!(variant_minimum_bins("cosine"), None);
        // The bound is the core's: 4 bins fail there and 5 succeed.
        let a: Vec<f32> = (0..64).map(|x| (x % 8) as f32).collect();
        assert!(mi_slices(&a, &a, 4, "mattes").is_err());
        assert!(mi_slices(&a, &a, 5, "mattes").is_ok());
    }

    #[test]
    fn mi_mattes_self_exceeds_zero() {
        let a: Vec<f32> = (0..64).map(|x| (x % 8) as f32).collect();
        let mi = mi_slices(&a, &a, 16, "mattes").unwrap();
        assert!(mi > 0.0, "Mattes MI(A,A) must be positive, got {mi}");
    }

    #[test]
    fn marginal_entropy_nonconstant_is_positive() {
        // H(X) > 0 for non-constant X.
        let a: Vec<f32> = (0..32).map(|x| x as f32).collect();
        let h = core_marginal_entropy(&a, 16).unwrap();
        assert!(h > 0.0, "H(X) must be positive for non-constant X, got {h}");
    }

    #[test]
    fn marginal_entropy_constant_is_zero() {
        // H(constant) = 0.
        let a = vec![5.0_f32; 32];
        let h = core_marginal_entropy(&a, 16).unwrap();
        assert!(h.abs() < 1e-10, "H(constant) must be 0, got {h}");
    }

    #[test]
    fn joint_entropy_geq_marginal_entropy() {
        // H(X,Y) ≥ H(X) always.
        let a: Vec<f32> = (0..64).map(|x| (x % 8) as f32).collect();
        let b: Vec<f32> = (0..64).map(|x| ((x / 8) % 8) as f32).collect();
        let h_xy = core_joint_entropy(&a, &b, 16).unwrap();
        let h_x = core_marginal_entropy(&a, 16).unwrap();
        assert!(
            h_xy >= h_x - 1e-9,
            "H(X,Y) must be >= H(X), got H(X,Y)={h_xy:.6}, H(X)={h_x:.6}"
        );
    }

    #[test]
    fn symmetric_uncertainty_self_is_one() {
        // SU(X,X) = 2·MI(X,X)/(H(X)+H(X)) = 1.0.
        let a: Vec<f32> = (0..64).map(|x| (x % 8) as f32).collect();
        let su = core_su(&a, &a, 16).unwrap();
        assert!((su - 1.0).abs() < 1e-9, "SU(X,X) must be 1.0, got {su}");
    }
}
