use std::f64::consts::PI;

// ── Regularised Heaviside / Dirac ──────────────────────────────────────────────────

/// Regularised Heaviside function.
///
/// ```text
/// H_ε(z) = 0.5 · (1 + (2/π) · arctan(z / ε))
/// ```
///
/// Smoothly transitions from 0 to 1 across `z = 0` with width controlled
/// by ε.
#[inline]
pub(crate) fn regularised_heaviside(z: f64, eps: f64) -> f64 {
    0.5 * (1.0 + (2.0 / PI) * (z / eps).atan())
}

/// Regularised Dirac delta.
///
/// ```text
/// δ_ε(z) = (ε / π) / (ε² + z²)
/// ```
///
/// This is the derivative of [`regularised_heaviside`] with respect to `z`.
/// Positive everywhere, symmetric about `z = 0`, peak value `1 / (πε)`.
#[inline]
pub(crate) fn regularised_dirac(z: f64, eps: f64) -> f64 {
    (eps / PI) / (eps * eps + z * z)
}
