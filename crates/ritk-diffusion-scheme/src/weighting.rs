//! Physically typed diffusion weighting.

use aequitas::dimension::DivideDimension;
use aequitas::systems::si::dimensions::{Area, Length, Time};
use aequitas::systems::si::quantities::{Dimensionless, MassDiffusivity};
use aequitas::systems::si::units::Millimeter;
use aequitas::unit::LinearUnit;
use aequitas::Quantity;

use crate::GradientSchemeError;

// Retained until upgrading past aequitas 0.11.0 to 0.13.0 (aequitas#276),
// which provides `aequitas::systems::si::quantities::{TimePerArea, DiffusionWeighting}`
// and `aequitas::systems::si::units::{SecondPerSquareMeter, SecondPerSquareMillimeter,
// SquareMillimeterPerSecond}`.
type TimePerArea = <Time as DivideDimension<Area>>::Output;

const SQUARE_METERS_PER_SQUARE_MILLIMETER: f64 =
    <Millimeter as LinearUnit<Length>>::SCALE * <Millimeter as LinearUnit<Length>>::SCALE;
const SQUARE_MILLIMETERS_PER_SQUARE_METER: f64 = 1.0 / SQUARE_METERS_PER_SQUARE_MILLIMETER;

/// Construct a [`MassDiffusivity`] from the MRI convention `mm²/s`.
///
/// Storage uses canonical SI `m²/s`, scaled by `Millimeter::SCALE²` so no
/// call site hardcodes a `10⁻⁶` conversion factor.
#[must_use]
pub fn diffusivity_from_mm2_per_s(value: f64) -> MassDiffusivity<f64> {
    MassDiffusivity::from_base(value * SQUARE_METERS_PER_SQUARE_MILLIMETER)
}

/// Express a [`MassDiffusivity`] in the MRI convention `mm²/s`.
#[must_use]
pub fn diffusivity_in_mm2_per_s(value: MassDiffusivity<f64>) -> f64 {
    *value.as_base() * SQUARE_MILLIMETERS_PER_SQUARE_METER
}

/// Diffusion sensitization factor with dimension time per area.
///
/// Storage uses canonical SI seconds per square meter. Use
/// [`from_seconds_per_square_millimeter`](Self::from_seconds_per_square_millimeter)
/// and [`seconds_per_square_millimeter`](Self::seconds_per_square_millimeter)
/// at MRI format and user-interface boundaries.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct DiffusionWeighting(Quantity<f64, TimePerArea>);

impl DiffusionWeighting {
    /// Construct from the MRI convention seconds per square millimeter.
    ///
    /// # Errors
    ///
    /// Returns [`GradientSchemeError::InvalidWeighting`] for a negative,
    /// NaN, or infinite value, or when conversion to canonical SI storage
    /// overflows.
    pub fn from_seconds_per_square_millimeter(value: f64) -> Result<Self, GradientSchemeError> {
        Self::at_index(value, 0)
    }

    pub(crate) fn at_index(value: f64, index: usize) -> Result<Self, GradientSchemeError> {
        if !value.is_finite() || value < 0.0 {
            return Err(GradientSchemeError::InvalidWeighting { index, value });
        }
        let canonical = value * SQUARE_MILLIMETERS_PER_SQUARE_METER;
        if !canonical.is_finite() {
            return Err(GradientSchemeError::InvalidWeighting { index, value });
        }
        Ok(Self(Quantity::from_base(canonical)))
    }

    /// Return the value in seconds per square millimeter.
    #[must_use]
    pub fn seconds_per_square_millimeter(self) -> f64 {
        *self.0.as_base() * SQUARE_METERS_PER_SQUARE_MILLIMETER
    }

    /// Return the canonical SI value in seconds per square meter.
    #[must_use]
    pub fn seconds_per_square_meter(self) -> f64 {
        *self.0.as_base()
    }

    /// Dimensionless attenuation exponent `b · D` formed in canonical SI units.
    ///
    /// Multiplying `s/m²` by `m²/s` eliminates any `10⁶` unit-scale mismatch
    /// and prevents passing a weighting where a diffusivity is expected.
    ///
    /// ```
    /// use ritk_diffusion_scheme::{diffusivity_from_mm2_per_s, DiffusionWeighting};
    ///
    /// let b = DiffusionWeighting::from_seconds_per_square_millimeter(1_000.0)?;
    /// let d_iso = diffusivity_from_mm2_per_s(3.0e-3);
    /// let attenuation = (-*b.attenuation_exponent(d_iso).as_base()).exp();
    /// assert!((attenuation - 0.049_787_068_367_863_944).abs() < 1.0e-15);
    /// # Ok::<(), ritk_diffusion_scheme::GradientSchemeError>(())
    /// ```
    ///
    /// ```compile_fail
    /// use ritk_diffusion_scheme::DiffusionWeighting;
    ///
    /// let b = DiffusionWeighting::from_seconds_per_square_millimeter(1_000.0).unwrap();
    /// let _ = b.attenuation_exponent(b);
    /// ```
    #[must_use]
    pub fn attenuation_exponent(self, diffusivity: MassDiffusivity<f64>) -> Dimensionless<f64> {
        self.0 * diffusivity
    }

    /// Ratio of two equally dimensioned diffusion weightings.
    ///
    /// Returns `None` if the reference is zero or the ratio is not finite.
    #[must_use]
    pub fn ratio_to(self, reference: Self) -> Option<f64> {
        if reference.is_unweighted() {
            return None;
        }
        let quantity: Dimensionless<f64> = self.0 / reference.0;
        let ratio = *quantity.as_base();
        ratio.is_finite().then_some(ratio)
    }

    /// Return whether this is an exact unweighted acquisition.
    #[must_use]
    pub fn is_unweighted(self) -> bool {
        self.seconds_per_square_millimeter() == 0.0
    }
}
