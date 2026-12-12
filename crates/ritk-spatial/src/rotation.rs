//! Extracting the rotation from a general linear transform.
//!
//! # Why this is not the upper-left 3×3
//!
//! Registration produces affine transforms. Their linear part `A` mixes
//! rotation with scale and shear, and several operations need the rotation
//! alone: reorienting diffusion gradient directions after motion correction,
//! reorienting tensors and orientation distribution functions after a warp,
//! recovering the anatomical orientation of a resampled grid.
//!
//! Using `A` directly for those is wrong in a way that produces no error. A
//! gradient direction scaled by an eddy-current shear is no longer a unit
//! vector, so it silently reweights the acquisition; a tensor rotated by `A`
//! acquires the transform's anisotropy on top of the tissue's.
//!
//! # The polar factor
//!
//! Every invertible `A` factors uniquely as `A = R S`, with `R` orthogonal and
//! `S` symmetric positive definite. `R` is the orthogonal matrix closest to `A`
//! in the Frobenius norm, which is exactly "the rotation `A` performs, with its
//! stretching removed".
//!
//! `S = (AᵀA)^{1/2}` follows from `AᵀA = SᵀRᵀR S = S²`, and `S` is recovered
//! from the symmetric eigendecomposition `AᵀA = Q Λ Qᵀ`:
//!
//! ```text
//! S⁻¹ = Q Λ^{-1/2} Qᵀ        R = A S⁻¹
//! ```
//!
//! `AᵀA` is symmetric positive definite whenever `A` is invertible, so the
//! square root is real and the decomposition is well posed. The `√λᵢ` are the
//! singular values of `A`.
//!
//! # Repeated singular values
//!
//! `S⁻¹` needs an *orthonormal* `Q`. Repeated singular values are the normal
//! case here — `AᵀA = I` for an undistorted transform, `diag(s, s, 1)` for an
//! equal in-plane scale — and a per-eigenvalue solver returns parallel or
//! wrong vectors there (#1464, leto#491), which turns `S⁻¹` rank deficient
//! and `R` into an arbitrary matrix. The decomposition therefore uses
//! [`crate::symmetric_eigen::symmetric_eigen_3x3`], which stays orthonormal on
//! degenerate spectra, and the result is then polished by Higham's Newton
//! iteration and checked: `R` is returned only if `‖RᵀR − I‖` and
//! `|det R − 1|` are both within [`ORTHONORMALITY_TOLERANCE`]. A result that
//! fails the check is an error, never a plausible-looking matrix.
//!
//! # What is rejected rather than repaired
//!
//! A reflection is refused instead of being corrected to the nearest proper
//! rotation. The Kabsch-style sign flip is right when fitting a rotation to
//! noisy point correspondences, where a reflected fit is a fitting artifact.
//! It is wrong here: a registration between two images of one subject cannot
//! legitimately reverse handedness, so `det(A) < 0` means the transform is
//! wrong, and quietly repairing it would hide the defect behind a plausible
//! result.
//!
//! # Reference
//!
//! Higham, "Computing the polar decomposition — with applications", *SIAM
//! Journal on Scientific and Statistical Computing* 7(4), 1986, §1 — the
//! existence and uniqueness of `A = R S` and the nearest-orthogonal-matrix
//! property `R` satisfies — and §3, the Newton iteration used for polishing.

use leto::FixedMatrix;

use crate::symmetric_eigen::symmetric_eigen_3x3;

/// Failure modes of rotation extraction.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum RotationExtractionError {
    /// The linear part contains a non-finite value.
    ///
    /// A failed registration can emit NaN in its transform; propagating it
    /// would poison every reoriented vector without an error.
    #[error("linear transform contains a non-finite value")]
    NonFinite,

    /// The linear part is singular or numerically rank deficient.
    ///
    /// A collapsed axis has no recoverable rotation: directions in the null
    /// space map to zero, so no orthogonal matrix reproduces `A`'s action.
    #[error(
        "linear transform is rank deficient: smallest singular value {smallest} \
         is below the rank tolerance {tolerance}"
    )]
    RankDeficient {
        /// Smallest singular value of the linear part.
        smallest: f64,
        /// Rank tolerance the value fell below.
        tolerance: f64,
    },

    /// The linear part reverses orientation.
    ///
    /// Refused rather than repaired — see the module documentation.
    #[error("linear transform reverses orientation: determinant is {determinant}")]
    OrientationReversing {
        /// Determinant of the linear part.
        determinant: f64,
    },

    /// The computed polar factor failed its post-condition.
    ///
    /// Returned instead of a matrix that is not a proper rotation, so a
    /// numerical failure can never reach a consumer such as b-vector
    /// reorientation as a silently wrong rotation.
    #[error(
        "polar factor is not a rotation: max |RᵀR − I| is {orthonormality_residual}, \
         determinant is {determinant}, tolerance is {tolerance}"
    )]
    NotARotation {
        /// Largest entry of `RᵀR − I` for the computed factor.
        orthonormality_residual: f64,
        /// Determinant of the computed factor.
        determinant: f64,
        /// Tolerance both `‖RᵀR − I‖_max` and `|det R − 1|` must meet.
        tolerance: f64,
    },
}

/// Rank tolerance scale for a 3×3 matrix, in units of the largest singular
/// value.
///
/// The standard LAPACK-style rank criterion is `max(rows, columns) · ε · σ_max`;
/// a singular value below it is indistinguishable from zero at working
/// precision. For a 3×3 that is `3 ε`.
const RANK_TOLERANCE_SCALE: f64 = 3.0 * f64::EPSILON;

/// Post-condition tolerance on the returned rotation: both the largest entry
/// of `RᵀR − I` and `|det R − 1|` must not exceed it.
///
/// A converged Newton iterate is orthogonal to a few units of rounding
/// (forming `X⁻ᵀ` and `RᵀR` each cost `O(ε)` per entry), so `64 ε ≈ 1.4·10⁻¹⁴`
/// leaves an order of magnitude of headroom while staying five orders below the
/// `10⁻⁹` that downstream gradient reorientation enforces.
pub const ORTHONORMALITY_TOLERANCE: f64 = 64.0 * f64::EPSILON;

/// Upper bound on Newton polishing steps. From the eigen candidate the
/// iteration converges quadratically, so it settles in one or two steps; the
/// bound only guarantees termination.
const MAX_POLISH_STEPS: usize = 8;

/// The rotation `R` from the polar decomposition `A = R S` of `linear`.
///
/// `linear` is row-major: `linear[row][column]`. The returned matrix is
/// orthonormal with determinant `+1`, and is the closest such matrix to
/// `linear` in the Frobenius norm.
///
/// # Errors
///
/// [`RotationExtractionError::NonFinite`] for a non-finite entry,
/// [`RotationExtractionError::RankDeficient`] when a singular value falls below
/// the rank tolerance, [`RotationExtractionError::OrientationReversing`]
/// when the determinant is negative, and
/// [`RotationExtractionError::NotARotation`] when the computed factor fails the
/// orthonormality post-condition.
///
/// # Examples
///
/// ```
/// use ritk_spatial::rotation::rotation_from_linear;
///
/// // A quarter turn about z, scaled by 2 along x and sheared.
/// let linear = [[0.0, -1.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
/// let rotation = rotation_from_linear(linear).expect("invertible");
///
/// // The scale is removed; the rotation remains.
/// assert!((rotation[0][1] + 1.0).abs() < 1e-12);
/// assert!((rotation[1][0] - 1.0).abs() < 1e-12);
/// ```
pub fn rotation_from_linear(
    linear: [[f64; 3]; 3],
) -> Result<[[f64; 3]; 3], RotationExtractionError> {
    if linear.iter().flatten().any(|value| !value.is_finite()) {
        return Err(RotationExtractionError::NonFinite);
    }

    let matrix = to_fixed(linear);
    let determinant = matrix.determinant();
    if determinant < 0.0 {
        return Err(RotationExtractionError::OrientationReversing { determinant });
    }

    // AᵀA is symmetric positive semi-definite; its eigenvalues are the squared
    // singular values of A, returned in ascending order with an orthonormal
    // basis even when they repeat.
    let gram = from_fixed(matrix.transpose() * matrix);
    let eigen = symmetric_eigen_3x3(gram);

    let largest_singular = eigen.values[2].max(0.0).sqrt();
    let smallest_singular = eigen.values[0].max(0.0).sqrt();
    let tolerance = RANK_TOLERANCE_SCALE * largest_singular;
    if smallest_singular <= tolerance {
        return Err(RotationExtractionError::RankDeficient {
            smallest: smallest_singular,
            tolerance,
        });
    }

    // S⁻¹ = Σₖ qₖ qₖᵀ / σₖ, with qₖ = eigen.vectors[k].
    let mut inverse_stretch = FixedMatrix::<f64, 3, 3>::zeros();
    for (value, vector) in eigen.values.iter().zip(eigen.vectors) {
        let inverse_singular = 1.0 / value.max(0.0).sqrt();
        for row in 0..3 {
            for column in 0..3 {
                inverse_stretch[(row, column)] += vector[row] * vector[column] * inverse_singular;
            }
        }
    }

    let rotation = polish(matrix * inverse_stretch);
    check_rotation(rotation).map(|()| from_fixed(rotation))
}

/// Newton steps of the polar iteration, projecting `candidate` onto the
/// orthogonal manifold.
///
/// Higham's iteration `X ← ½(X + X⁻ᵀ)` converges quadratically to the
/// orthogonal polar factor and is a fixed point at an exactly orthogonal `X`
/// (Higham 1986, §3). From a candidate accurate to `δ` one step delivers `δ²`,
/// so it stops as soon as a step no longer changes the iterate beyond rounding.
/// A singular iterate has no inverse and is returned as is; the post-condition
/// in `check_rotation` then rejects it rather than passing it through.
fn polish(candidate: FixedMatrix<f64, 3, 3>) -> FixedMatrix<f64, 3, 3> {
    let mut current = candidate;
    for _ in 0..MAX_POLISH_STEPS {
        let Some(inverse_transpose) = inverse_transpose(current) else {
            return current;
        };
        let mut next = FixedMatrix::<f64, 3, 3>::zeros();
        let mut change = 0.0_f64;
        for row in 0..3 {
            for column in 0..3 {
                let value = 0.5 * (current[(row, column)] + inverse_transpose[(row, column)]);
                change = change.max((value - current[(row, column)]).abs());
                next[(row, column)] = value;
            }
        }
        current = next;
        if change <= 4.0 * f64::EPSILON {
            break;
        }
    }
    current
}

/// The post-condition every returned rotation meets: `‖RᵀR − I‖_max` and
/// `|det R − 1|` both within [`ORTHONORMALITY_TOLERANCE`].
fn check_rotation(rotation: FixedMatrix<f64, 3, 3>) -> Result<(), RotationExtractionError> {
    let product = rotation.transpose() * rotation;
    let mut orthonormality_residual = 0.0_f64;
    for row in 0..3 {
        for column in 0..3 {
            let identity = if row == column { 1.0 } else { 0.0 };
            orthonormality_residual =
                orthonormality_residual.max((product[(row, column)] - identity).abs());
        }
    }
    let determinant = rotation.determinant();
    let within = orthonormality_residual <= ORTHONORMALITY_TOLERANCE
        && (determinant - 1.0).abs() <= ORTHONORMALITY_TOLERANCE;
    if within {
        Ok(())
    } else {
        Err(RotationExtractionError::NotARotation {
            orthonormality_residual,
            determinant,
            tolerance: ORTHONORMALITY_TOLERANCE,
        })
    }
}

/// `X⁻ᵀ` for a 3×3 matrix, via the closed-form adjugate.
///
/// The inverse of a 3×3 is its adjugate over its determinant, and the transpose
/// of that is the adjugate's transpose over the same determinant. This is
/// arithmetic rather than a solve, so it stays local instead of routing through
/// a decomposition.
fn inverse_transpose(matrix: FixedMatrix<f64, 3, 3>) -> Option<FixedMatrix<f64, 3, 3>> {
    let determinant = matrix.determinant();
    if determinant == 0.0 || !determinant.is_finite() {
        return None;
    }

    // Cofactor (row, column) is the signed 2×2 minor. The inverse is
    // adjugateᵀ/det, so the inverse-transpose is adjugate/det — that is, the
    // cofactor matrix itself over the determinant.
    let mut result = FixedMatrix::<f64, 3, 3>::zeros();
    for row in 0..3 {
        for column in 0..3 {
            let rows: Vec<usize> = (0..3).filter(|index| *index != row).collect();
            let columns: Vec<usize> = (0..3).filter(|index| *index != column).collect();
            let minor = matrix[(rows[0], columns[0])] * matrix[(rows[1], columns[1])]
                - matrix[(rows[0], columns[1])] * matrix[(rows[1], columns[0])];
            let sign = if (row + column) % 2 == 0 { 1.0 } else { -1.0 };
            result[(row, column)] = sign * minor / determinant;
        }
    }
    Some(result)
}

fn to_fixed(values: [[f64; 3]; 3]) -> FixedMatrix<f64, 3, 3> {
    let mut matrix = FixedMatrix::<f64, 3, 3>::zeros();
    for row in 0..3 {
        for column in 0..3 {
            matrix[(row, column)] = values[row][column];
        }
    }
    matrix
}

fn from_fixed(matrix: FixedMatrix<f64, 3, 3>) -> [[f64; 3]; 3] {
    let mut values = [[0.0; 3]; 3];
    for row in 0..3 {
        for column in 0..3 {
            values[row][column] = matrix[(row, column)];
        }
    }
    values
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_degenerate;
