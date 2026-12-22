//! Validated Gaussian sigma parameter.

/// Validated Gaussian sigma (standard deviation) parameter.
///
/// # Invariant
/// `sigma` is finite and `> 0.0`. Construction via [`GaussianSigma::new`] or
/// [`GaussianSigma::try_new`] enforces this. The inner value is accessible via
/// [`GaussianSigma::get`].
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
#[repr(transparent)]
pub struct GaussianSigma(f64);

/// A Gaussian sigma that is zero, negative or not finite.
///
/// Boundaries that take a sigma from a user (CLI flags, Python arguments)
/// report this instead of passing the value on: the separable kernels skip an
/// axis whose sigma is at or below zero, so an unchecked sigma of `0` or `-2`
/// would return the input unsmoothed and report success (#1531).
#[derive(Debug, Clone, Copy, PartialEq, thiserror::Error)]
#[error("Gaussian sigma must be finite and > 0, got {0}")]
pub struct InvalidGaussianSigma(pub f64);

/// A smoothing sigma that is negative or not finite.
///
/// Reported by [`GaussianSigma::try_optional`] for schedules and options in
/// which `0` means "do not smooth" (pyramid levels, preprocessing steps, the
/// Demons diffusion sigma). The separable kernels skip an axis whose sigma is
/// at or below a small threshold, so `NaN`, `inf` or `-2` reaching them would
/// silently skip smoothing and report success (#1618).
#[derive(Debug, Clone, Copy, PartialEq, thiserror::Error)]
#[error("smoothing sigma must be finite and >= 0 (0 disables smoothing), got {0}")]
pub struct InvalidSmoothingSigma(pub f64);

impl GaussianSigma {
    /// Validate an untrusted sigma for which `0` documents "no smoothing".
    ///
    /// Returns `Ok(None)` for `0.0` (either sign), `Ok(Some(_))` for a finite
    /// `sigma > 0.0`, and an error otherwise. This is the one boundary check
    /// for schedules and options that may disable smoothing; use
    /// [`Self::try_new`] where smoothing is mandatory.
    ///
    /// # Errors
    ///
    /// Returns [`InvalidSmoothingSigma`] for a negative, `NaN` or infinite
    /// `sigma`.
    pub fn try_optional(sigma: f64) -> Result<Option<Self>, InvalidSmoothingSigma> {
        if sigma == 0.0 {
            Ok(None)
        } else {
            Self::try_new(sigma)
                .map(Some)
                .map_err(|_| InvalidSmoothingSigma(sigma))
        }
    }

    /// Create a `GaussianSigma`, returning `None` unless `sigma` is finite and
    /// `> 0.0`.
    pub fn new(sigma: f64) -> Option<Self> {
        Self::try_new(sigma).ok()
    }

    /// Create a `GaussianSigma` from an untrusted value.
    ///
    /// # Errors
    ///
    /// Returns [`InvalidGaussianSigma`] unless `sigma` is finite and `> 0.0`.
    pub fn try_new(sigma: f64) -> Result<Self, InvalidGaussianSigma> {
        if sigma.is_finite() && sigma > 0.0 {
            Ok(Self(sigma))
        } else {
            Err(InvalidGaussianSigma(sigma))
        }
    }

    /// Create a `GaussianSigma` without validation, for literal constants.
    ///
    /// Never pass user input here: the check is a `debug_assert!`, so a
    /// release build accepts an invalid sigma. Use [`Self::try_new`] instead.
    ///
    /// # Panics
    ///
    /// Panics in debug builds if `sigma <= 0.0`.
    pub fn new_unchecked(sigma: f64) -> Self {
        debug_assert!(sigma > 0.0, "GaussianSigma requires sigma > 0, got {sigma}");
        Self(sigma)
    }

    /// Return the inner sigma value.
    #[inline]
    pub fn get(self) -> f64 {
        self.0
    }
}

impl Default for GaussianSigma {
    /// Default sigma: 1.0 (unit standard deviation).
    fn default() -> Self {
        Self(1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::{GaussianSigma, InvalidGaussianSigma, InvalidSmoothingSigma};

    #[test]
    fn try_new_accepts_only_finite_positive_sigmas() {
        assert_eq!(GaussianSigma::try_new(2.0).map(GaussianSigma::get), Ok(2.0));
        assert_eq!(GaussianSigma::try_new(0.0), Err(InvalidGaussianSigma(0.0)));
        assert_eq!(
            GaussianSigma::try_new(-2.0),
            Err(InvalidGaussianSigma(-2.0))
        );
        assert!(GaussianSigma::try_new(f64::NAN).is_err());
        assert!(GaussianSigma::try_new(f64::INFINITY).is_err());
        assert!(GaussianSigma::new(f64::INFINITY).is_none());
    }

    #[test]
    fn try_optional_maps_zero_to_none_and_rejects_invalid_sigmas() {
        assert_eq!(GaussianSigma::try_optional(0.0), Ok(None));
        assert_eq!(GaussianSigma::try_optional(-0.0), Ok(None));
        assert_eq!(
            GaussianSigma::try_optional(1.5).map(|s| s.map(GaussianSigma::get)),
            Ok(Some(1.5))
        );
        assert_eq!(
            GaussianSigma::try_optional(-2.0),
            Err(InvalidSmoothingSigma(-2.0))
        );
        for sigma in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(GaussianSigma::try_optional(sigma).is_err(), "{sigma}");
        }
    }
}
