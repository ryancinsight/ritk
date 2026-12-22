use ritk_spatial::symmetric_eigen::symmetric_eigen_3x3;

// ── Eigendecomposition (3×3 symmetric) ────────────────────────────────────────

/// Eigenvalues and eigenvectors of a 3×3 symmetric matrix.
///
/// Eigenvalues are sorted ascending: λ₁ ≤ λ₂ ≤ λ₃.
/// `eigenvecs[k]` is the unit eigenvector of `eigenvalues[k]`; the three are
/// orthonormal and right-handed.
pub struct EigenDecomp {
    pub eigenvalues: [f64; 3],
    pub eigenvecs: [[f64; 3]; 3], // eigenvecs[k] = k-th eigenvector
}

/// Eigendecomposition of a 3×3 symmetric structure tensor.
///
/// Delegates to the shared closed-form solver
/// [`ritk_spatial::symmetric_eigen::symmetric_eigen_3x3`] (trigonometric
/// anchor root, Kopp 2008; eigenvectors by Eberly's complement construction,
/// Eberly 2014), which returns an orthonormal basis also when eigenvalues
/// repeat — the generic case for a structure tensor: an edge or ramp gives
/// `λ₁ = λ₂ = 0`, a tube `λ₂ = λ₃` (#1465). The previous per-eigenvalue cross
/// products returned parallel or non-eigen vectors there.
///
/// Input layout: `h = [J_11, J_12, J_13, J_22, J_23, J_33]`
/// (upper triangle, row-major).
///
/// ```text
/// M = | h[0] h[1] h[2] |
///     | h[1] h[3] h[4] |
///     | h[2] h[4] h[5] |
/// ```
pub fn eigen_3x3_symmetric(h: [f64; 6]) -> EigenDecomp {
    let eigen = symmetric_eigen_3x3([[h[0], h[1], h[2]], [h[1], h[3], h[4]], [h[2], h[4], h[5]]]);
    EigenDecomp {
        eigenvalues: eigen.values,
        eigenvecs: eigen.vectors,
    }
}

// ── Diffusion tensor ──────────────────────────────────────────────────────────

/// Construct the diffusion tensor D at a single voxel from the structure tensor.
///
/// Returns the 6 independent components of D in the same layout as the
/// structure tensor: [D_11, D_12, D_13, D_22, D_23, D_33].
///
/// Eigenvalue assignment (Weickert 1999), applied to each eigenvalue's distance
/// from the largest one:
///
/// ```text
/// αₖ = α + (1 − α) · (1 − exp(−C · (λ₃ − λₖ)² / (λ₃² + ε)))
/// ```
///
/// so α₁ is the coherence-direction diffusivity, α₃ = α across the dominant
/// gradient, and α₂ is large along a plane (λ₂ ≈ λ₁) and α across a tube
/// (λ₂ ≈ λ₃).
///
/// Because `αₖ` depends on `λₖ` alone, `D = Σ αₖ eₖeₖᵀ` is a spectral
/// function of the structure tensor and does not depend on which basis of a
/// degenerate eigenspace the solver returns (Higham, *Functions of Matrices*,
/// 2008, Def. 1.2). The previous intermediate weight `(λ₂ − λ₁)` gave equal
/// eigenvalues unequal weights, so an edge's tangent plane or a tube's
/// cross-section acquired an arbitrary preferred direction (#1465).
pub(crate) fn diffusion_tensor(st: [f64; 6], alpha: f64, contrast: f64) -> [f64; 6] {
    let decomp = eigen_3x3_symmetric(st);
    let largest = decomp.eigenvalues[2];
    let denominator = largest * largest + EPS;
    let weight = |lambda: f64| {
        let difference = largest - lambda;
        alpha + (1.0 - alpha) * (1.0 - (-contrast * difference * difference / denominator).exp())
    };

    // Reconstruct D = Σ αₖ·eₖ·eₖᵀ (upper triangle).
    let mut d = [0.0f64; 6];
    for (&lambda, e) in decomp.eigenvalues.iter().zip(decomp.eigenvecs) {
        let alpha_k = weight(lambda);
        d[0] += alpha_k * e[0] * e[0]; // D_11
        d[1] += alpha_k * e[0] * e[1]; // D_12
        d[2] += alpha_k * e[0] * e[2]; // D_13
        d[3] += alpha_k * e[1] * e[1]; // D_22
        d[4] += alpha_k * e[1] * e[2]; // D_23
        d[5] += alpha_k * e[2] * e[2]; // D_33
    }
    d
}

/// Numerical floor for the denominator in diffusion eigenvalue construction.
pub(crate) const EPS: f64 = 1e-20;
