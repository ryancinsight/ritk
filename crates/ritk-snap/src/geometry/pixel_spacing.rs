//! Named in-plane pixel spacing.
//!
//! Row and column spacing are both lengths, so a positional pair would compile
//! after a swap. Callers name the axis. Conversion to millimetres happens only
//! where an untyped vector or annotation kernel still requires a scalar.

#[cfg(any(windows, target_arch = "wasm32", test))]
use aequitas::systems::si::{quantities::Length, units::Millimeter};

/// Source-qualified distance between adjacent pixel centres.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg(any(windows, target_arch = "wasm32", test))]
pub(crate) struct PixelSpacing {
    /// Spacing along the image row axis.
    pub(crate) row: Length,
    /// Spacing along the image column axis.
    pub(crate) column: Length,
}

/// Millimetres at a vector or annotation boundary.
///
/// This is the only `in_unit::<Millimeter>` conversion for viewer geometry.
/// The coefficient belongs to aequitas; this function does not introduce one.
#[inline]
#[cfg(any(windows, target_arch = "wasm32", test))]
pub(crate) fn length_mm(length: Length) -> f64 {
    length.in_unit::<Millimeter>()
}
