//! How much three Hessian eigenvalues look like a bright line.

use anyhow::{ensure, Result};

/// A line measure of Sato et al., on eigenvalues ordered `λ₁ ≥ λ₂ ≥ λ₃`.
///
/// A bright line has `λ₁ ≈ 0` along it and `λ₂ ≈ λ₃ ≪ 0` across it. Both forms are
/// zero unless `λ₂ < 0`, equal `|λ₃|` on an ideal line, and fall off faster for
/// `λ₁ < 0`, where the line thickens into a blob, than for `λ₁ > 0`, where its
/// brightness dips.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LineMeasure {
    /// The measure of the first 3-D line filter (1997), which ITK's
    /// `Hessian3DToVesselnessMeasureImageFilter` computes:
    ///
    /// ```text
    /// V = λ_c · exp(−λ₁² / (2(α·λ_c)²)),   λ_c = −λ₂
    /// ```
    ///
    /// with `α = alpha1` for `λ₁ ≤ 0` and `α = alpha2` for `λ₁ > 0`.
    Gaussian {
        /// Tolerance towards blobs. A smaller value suppresses them more.
        alpha1: f64,
        /// Tolerance towards dips along the line.
        alpha2: f64,
    },
    /// The generalised measure of 1998 (eq. 16):
    ///
    /// ```text
    /// V = |λ₃| · (λ₂/λ₃)^γ₂₃ · w^γ₁₂,   w = 1 + λ₁/|λ₂|     for λ₁ ≤ 0
    ///                                   w = 1 − α·λ₁/|λ₂|   for 0 < λ₁ < |λ₂|/α
    /// ```
    ///
    /// and zero for larger `λ₁`. The paper recommends both exponents at 1 with
    /// `α = 0.25` (§4.2), and a `γ₂₃` of 0.5 where cross-sections vary in shape.
    /// With both exponents at 0 the measure is `|λ₃|`.
    Generalized {
        /// `γ₂₃`: how strongly a flat cross-section counts against a line.
        gamma23: f64,
        /// `γ₁₂`: how strongly a change along the line counts against it.
        gamma12: f64,
        /// `α` in `(0, 1]`: how much less a dip counts than a blob.
        alpha: f64,
    },
}

impl Default for LineMeasure {
    /// ITK's constants: `Gaussian` with `α₁ = 0.5` and `α₂ = 2`.
    fn default() -> Self {
        Self::Gaussian {
            alpha1: 0.5,
            alpha2: 2.0,
        }
    }
}

impl LineMeasure {
    /// Check the parameters.
    ///
    /// # Errors
    ///
    /// If a Gaussian tolerance is not positive, an exponent is negative, `alpha` of
    /// the generalised form is outside `(0, 1]`, or a value is not finite.
    pub fn validate(&self) -> Result<()> {
        match *self {
            Self::Gaussian { alpha1, alpha2 } => ensure!(
                alpha1.is_finite() && alpha1 > 0.0 && alpha2.is_finite() && alpha2 > 0.0,
                "line measure tolerances must be positive, got {alpha1} and {alpha2}"
            ),
            Self::Generalized {
                gamma23,
                gamma12,
                alpha,
            } => {
                ensure!(
                    gamma23.is_finite() && gamma23 >= 0.0 && gamma12.is_finite() && gamma12 >= 0.0,
                    "line measure exponents must not be negative, got {gamma23} and {gamma12}"
                );
                ensure!(
                    alpha > 0.0 && alpha <= 1.0,
                    "alpha of the generalised line measure must lie in (0, 1], got {alpha}"
                );
            }
        }
        Ok(())
    }

    /// The measure of eigenvalues in any order, and zero if one of them is NaN.
    #[inline]
    #[must_use]
    pub fn evaluate(&self, eigenvalues: [f64; 3]) -> f64 {
        if eigenvalues.iter().any(|value| value.is_nan()) {
            return 0.0;
        }
        let [a, b, c] = eigenvalues;
        let (low, high) = (a.min(b), a.max(b));
        // λ₁ ≥ λ₂ ≥ λ₃
        let [l1, l2, l3] = [high.max(c), high.min(c).max(low), low.min(c)];
        if l2 >= 0.0 {
            return 0.0;
        }
        let across = -l2;
        match *self {
            Self::Gaussian { alpha1, alpha2 } => {
                let alpha = if l1 <= 0.0 { alpha1 } else { alpha2 };
                across * (-0.5 * (l1 / (alpha * across)).powi(2)).exp()
            }
            Self::Generalized {
                gamma23,
                gamma12,
                alpha,
            } => {
                let slope = if l1 <= 0.0 { 1.0 } else { -alpha };
                let along = 1.0 + slope * l1 / across;
                if along <= 0.0 {
                    return 0.0;
                }
                -l3 * (l2 / l3).powf(gamma23) * along.powf(gamma12)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::LineMeasure;

    /// `itk.Hessian3DToVesselnessMeasureImageFilter` 5.4.8 on randomly rotated
    /// tensors with these eigenvalues.
    #[test]
    fn the_default_matches_itk() {
        for (eigenvalues, expected) in [
            ([0.0, -4.0, -4.0], 4.0),
            ([-4.0, -4.0, -4.0], 0.5413411329),
            ([-4.0, -2.0, -4.0], 2.426122639),
            ([-4.0, -4.0, 1.0], 3.968871753),
            ([2.0, -4.0, -4.0], 3.876932938),
            ([-6.0, -0.5, -1.0], 0.6065306597),
            ([-1.0, 3.0, -6.0], 0.3246524674),
            ([1.0, 2.0, -5.0], 0.0),
            ([0.5, 0.25, 1.0], 0.0),
        ] {
            let got = LineMeasure::default().evaluate(eigenvalues);
            assert!((got - expected).abs() < 1e-9, "{eigenvalues:?}: {got}");
        }
    }

    #[test]
    fn the_generalised_measure_follows_its_cases() {
        let measure = LineMeasure::Generalized {
            gamma23: 0.5,
            gamma12: 1.0,
            alpha: 0.25,
        };
        for (eigenvalues, expected) in [
            // An ideal line, and one of elliptical cross-section: √(4·9).
            ([0.0, -4.0, -4.0], 4.0),
            ([0.0, -4.0, -9.0], 6.0),
            // A blob vanishes, and half of one keeps half.
            ([-4.0, -4.0, -4.0], 0.0),
            ([-2.0, -4.0, -4.0], 2.0),
            // A dip counts a quarter as much, and ends at λ₁ = |λ₂|/α.
            ([2.0, -4.0, -4.0], 3.5),
            ([16.0, -4.0, -4.0], 0.0),
            ([20.0, -4.0, -4.0], 0.0),
            ([1.0, 1.0, -4.0], 0.0),
        ] {
            let got = measure.evaluate(eigenvalues);
            assert!((got - expected).abs() < 1e-12, "{eigenvalues:?}: {got}");
        }
    }

    #[test]
    fn a_nan_eigenvalue_scores_zero() {
        let nan = f64::NAN;
        for eigenvalues in [[nan, -1.0, -2.0], [-1.0, nan, -2.0], [-1.0, -2.0, nan]] {
            assert_eq!(LineMeasure::default().evaluate(eigenvalues), 0.0);
        }
    }

    #[test]
    fn unusable_parameters_are_errors() {
        let generalized = |gamma23, gamma12, alpha| LineMeasure::Generalized {
            gamma23,
            gamma12,
            alpha,
        };
        let gaussian = |alpha1, alpha2| LineMeasure::Gaussian { alpha1, alpha2 };
        for bad in [
            gaussian(0.0, 2.0),
            gaussian(0.5, f64::NAN),
            generalized(-0.5, 1.0, 0.25),
            generalized(0.5, f64::INFINITY, 0.25),
            generalized(0.5, 1.0, 0.0),
            generalized(0.5, 1.0, 1.5),
        ] {
            assert!(bad.validate().is_err(), "{bad:?}");
        }
        assert!(LineMeasure::default().validate().is_ok());
    }
}
