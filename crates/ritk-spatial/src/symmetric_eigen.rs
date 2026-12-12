//! Closed-form eigendecomposition of a real symmetric 3×3 matrix that stays
//! orthonormal when eigenvalues repeat.
//!
//! # Why a dedicated solver
//!
//! Structure tensors, Gram matrices `AᵀA`, diffusion tensors and inertia
//! tensors are all symmetric 3×3, and their *degenerate* spectra are the common
//! case rather than the exception: a planar edge gives a rank-one structure
//! tensor (`λ₁ = λ₂ = 0`), a rotation scaled equally in-plane gives a Gram
//! matrix with a repeated largest eigenvalue, a prolate tensor repeats its two
//! smallest. Solving `(M − λI)v = 0` independently for each eigenvalue breaks
//! exactly there: `M − λI` has rank one for a double root, every row cross
//! product is rounding noise, and the "eigenvectors" come back parallel or with
//! an `O(1)` component along the simple eigenvector (ritk #1464, #1465;
//! leto#491).
//!
//! # Method
//!
//! The simple eigenvalue follows the trigonometric solution of the
//! characteristic cubic (Smith 1961; Kopp 2008 §2.1), applied to the
//! *deviatoric* matrix `B = (M − (tr M/3) I) / r` with `r = √(−p/3)`, so that
//! `B`'s spectrum is `2 cos(·)` and no quantity of order `‖M‖²` is subtracted
//! from another. Only the root of largest magnitude — the *anchor*, which is
//! always a simple root and is read where the cosine is flat — is taken from
//! the cubic. Eigenvectors and the remaining pair follow Eberly's robust
//! construction (Eberly 2014, §2–3):
//!
//! 1. The anchor's eigenvector is the longest cross product of two rows of
//!    `B − β I`. The anchor is separated from both other eigenvalues by at
//!    least `√3`, so the longest of those cross products has length at least
//!    `2√3` and is well conditioned for every input, degenerate or not.
//! 2. The other two eigenpairs are those of the 2×2 matrix
//!    `[U V]ᵀ B [U V]`, with `U, V` an orthonormal basis of the plane
//!    orthogonal to the first vector, solved by one Jacobi rotation.
//!    Orthogonality to the first vector holds by construction, and a double
//!    root stays double to `O(ε)` — deflating it from the cubic instead would
//!    split it by `O(√ε)`. When the pair is degenerate the rotation angle is
//!    arbitrary, which is correct: every unit vector of the plane is then an
//!    eigenvector.
//! 3. The third vector is the cross product of the other two.
//!
//! The result is orthonormal and right-handed to rounding for every input,
//! including identity, rank-one and `{λ, λ, μ}` spectra, and satisfies
//! `‖Mv − λv‖ = O(ε‖M‖)`. Within a degenerate eigenspace no particular basis is
//! promised, because none is distinguished: callers that need a result
//! independent of that choice should form spectral functions
//! `Σ g(λₖ) vₖvₖᵀ`, which are basis independent (Higham 2008, Def. 1.2).
//!
//! The input is scaled by its largest entry before the cubic is formed, so
//! `r³` neither overflows nor underflows and every threshold is relative.
//!
//! # References
//!
//! * Smith, O. K. (1961). Eigenvalues of a symmetric 3×3 matrix.
//!   *Communications of the ACM* 4(4):168.
//! * Kopp, J. (2008). Efficient numerical diagonalization of Hermitian 3×3
//!   matrices. *International Journal of Modern Physics C* 19(3):523–548.
//! * Eberly, D. (2014, rev. 2021). *A Robust Eigensolver for 3×3 Symmetric
//!   Matrices*. Geometric Tools.
//! * Higham, N. J. (2008). *Functions of Matrices*. SIAM.

use eunomia::RealField;

/// Eigenvalues and an orthonormal eigenbasis of a symmetric 3×3 matrix.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SymmetricEigen3<T> {
    /// Eigenvalues in ascending order: `values[0] ≤ values[1] ≤ values[2]`.
    pub values: [T; 3],
    /// `vectors[k]` is the unit eigenvector of `values[k]`. The three vectors
    /// are orthonormal and right-handed (`vectors[0] × vectors[1] = vectors[2]`).
    pub vectors: [[T; 3]; 3],
}

/// Eigendecomposition of the symmetric matrix `matrix` (row-major).
///
/// Only the upper triangle is read; the matrix is taken to be symmetric. A
/// non-finite entry produces non-finite output rather than a panic.
///
/// # Examples
///
/// ```
/// use ritk_spatial::symmetric_eigen::symmetric_eigen_3x3;
///
/// // A repeated largest eigenvalue: the case a per-eigenvalue solver breaks on.
/// let eigen = symmetric_eigen_3x3([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]]);
/// assert_eq!(eigen.values, [1.0, 2.0, 2.0]);
/// let [a, b, _] = eigen.vectors;
/// let dot: f64 = (0..3).map(|i| a[i] * b[i]).sum();
/// assert!(dot.abs() < 1e-15);
/// ```
pub fn symmetric_eigen_3x3<T: RealField>(matrix: [[T; 3]; 3]) -> SymmetricEigen3<T> {
    let zero = T::ZERO;
    let one = T::ONE;
    let identity = [[one, zero, zero], [zero, one, zero], [zero, zero, one]];

    let [[m00, m01, m02], [_, m11, m12], [_, _, m22]] = matrix;
    let upper = [m00, m01, m02, m11, m12, m22];
    if upper.iter().any(|entry| !entry.is_finite()) {
        let nan = T::NAN;
        return SymmetricEigen3 {
            values: [nan; 3],
            vectors: [[nan; 3]; 3],
        };
    }
    let scale = upper
        .into_iter()
        .fold(zero, |largest, entry| largest.max_scalar(entry.abs()));
    if scale == zero {
        return SymmetricEigen3 {
            values: [zero; 3],
            vectors: identity,
        };
    }

    // Scale into [-1, 1] and remove the trace, so the cubic is depressed by
    // construction and no large quantity is subtracted from another.
    let [a00, a01, a02, a11, a12, a22] = upper.map(|entry| entry / scale);
    let three = T::from_f64(3.0);
    let shift = (a00 + a11 + a22) / three;
    let [d00, d11, d22] = [a00 - shift, a11 - shift, a22 - shift];

    // p = I₂ of the traceless part, ≤ 0 for a symmetric matrix; rounding can
    // lift it, and the true boundary is zero.
    let p =
        (d00 * d11 + d00 * d22 + d11 * d22 - a01 * a01 - a02 * a02 - a12 * a12).min_scalar(zero);
    let radius = (-p / three).sqrt();
    let magnitude = shift.abs().max_scalar(radius);
    if radius <= magnitude * T::EPSILON {
        // Every direction is an eigenvector to working precision.
        return SymmetricEigen3 {
            values: [shift * scale; 3],
            vectors: identity,
        };
    }

    // B = D / r has spectrum {2cos θₖ}; its entries are bounded by √6.
    let b = [
        [d00 / radius, a01 / radius, a02 / radius],
        [a01 / radius, d11 / radius, a12 / radius],
        [a02 / radius, a12 / radius, d22 / radius],
    ];
    let two = T::from_f64(2.0);
    let half_determinant = (determinant(b) / two).clamp(-one, one);
    let phi = half_determinant.acos() / three;
    // phi ∈ [0, π/3]: the root at phi is in [1, 2], the root at phi + 2π/3 is
    // in [-2, -1], and the third lies in [-1, 1], so the anchor — the root of
    // largest magnitude, always simple — is one of the first two. It is read
    // where the cosine is flat, so a rounding error δ in the argument moves it
    // by O(δ) rather than O(√δ).
    let high = two * phi.cos();
    let low = two * (phi + two * T::PI / three).cos();
    let anchor_is_largest = high >= -low;
    let anchor = if anchor_is_largest { high } else { low };

    let Some(first) = simple_eigenvector(b, anchor) else {
        // Unreachable for finite input with radius > 0 (the anchor is
        // separated by ≥ √3 from both other roots); answered with the
        // isotropic basis rather than a panic.
        return SymmetricEigen3 {
            values: [shift * scale; 3],
            vectors: identity,
        };
    };

    // The other pair is the spectrum of B restricted to the plane orthogonal
    // to `first`. Solving that 2×2 directly keeps a double root double to
    // O(ε): deflating it from the cubic would split it by O(√ε).
    let (u, v) = orthonormal_complement(first);
    let bu = apply(b, u);
    let bv = apply(b, v);
    let (c00, c01, c11) = (dot(u, bu), dot(u, bv), dot(v, bv));
    let half_difference = (c00 - c11) / two;
    let mean = (c00 + c11) / two;
    let spread = (half_difference * half_difference + c01 * c01).sqrt();
    // Jacobi angle of the 2×2: (cos θ, sin θ) in (u, v) is the eigenvector of
    // the larger root. When the pair is degenerate the angle is arbitrary,
    // and so is the eigenvector — any unit vector of the plane is one.
    let angle = (two * c01).atan2(c00 - c11) / two;
    let (sin, cos) = (angle.sin(), angle.cos());
    let upper_vector = combine(cos, u, sin, v);
    // (w_lo, w_hi, first) or (first, w_lo, w_hi) is right-handed with this.
    let lower_vector = cross(upper_vector, first);

    let (ascending, vectors) = if anchor_is_largest {
        (
            [mean - spread, (mean + spread).min_scalar(anchor), anchor],
            [lower_vector, upper_vector, first],
        )
    } else {
        (
            [anchor, (mean - spread).max_scalar(anchor), mean + spread],
            [first, lower_vector, upper_vector],
        )
    };
    let values = ascending.map(|beta| (shift + radius * beta) * scale);
    SymmetricEigen3 { values, vectors }
}

/// The unit null vector of `B − βI` for a simple eigenvalue `β`: the longest
/// cross product of two of its rows.
fn simple_eigenvector<T: RealField>(b: [[T; 3]; 3], beta: T) -> Option<[T; 3]> {
    let rows = [
        [b[0][0] - beta, b[0][1], b[0][2]],
        [b[1][0], b[1][1] - beta, b[1][2]],
        [b[2][0], b[2][1], b[2][2] - beta],
    ];
    let candidates = [
        cross(rows[0], rows[1]),
        cross(rows[0], rows[2]),
        cross(rows[1], rows[2]),
    ];
    let mut best = candidates[0];
    let mut best_length = dot(best, best);
    for candidate in &candidates[1..] {
        let length = dot(*candidate, *candidate);
        if length > best_length {
            best = *candidate;
            best_length = length;
        }
    }
    if best_length.is_nan() || best_length <= T::ZERO || !best_length.is_finite() {
        return None;
    }
    Some(scale(best, T::ONE / best_length.sqrt()))
}

/// An orthonormal pair spanning the plane orthogonal to the unit vector `w`.
///
/// The helper axis is the one along `w`'s smallest component, so the first
/// cross product has squared length at least `2/3`.
fn orthonormal_complement<T: RealField>(w: [T; 3]) -> ([T; 3], [T; 3]) {
    let zero = T::ZERO;
    let one = T::ONE;
    let [x, y, z] = w.map(|component| component.abs());
    let axis = if x <= y && x <= z {
        [one, zero, zero]
    } else if y <= z {
        [zero, one, zero]
    } else {
        [zero, zero, one]
    };
    let u = cross(w, axis);
    let u = scale(u, one / dot(u, u).sqrt());
    (u, cross(w, u))
}

fn determinant<T: RealField>(m: [[T; 3]; 3]) -> T {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

fn apply<T: RealField>(m: [[T; 3]; 3], v: [T; 3]) -> [T; 3] {
    [dot(m[0], v), dot(m[1], v), dot(m[2], v)]
}

fn combine<T: RealField>(a: T, u: [T; 3], b: T, v: [T; 3]) -> [T; 3] {
    [
        a * u[0] + b * v[0],
        a * u[1] + b * v[1],
        a * u[2] + b * v[2],
    ]
}

fn cross<T: RealField>(a: [T; 3], b: [T; 3]) -> [T; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot<T: RealField>(a: [T; 3], b: [T; 3]) -> T {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn scale<T: RealField>(v: [T; 3], factor: T) -> [T; 3] {
    v.map(|component| component * factor)
}

#[cfg(test)]
mod tests;
