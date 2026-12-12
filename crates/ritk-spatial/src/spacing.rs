//! Spacing type for representing physical distances between pixels/voxels.
//!
//! `Spacing<D>` is a `#[repr(transparent)]` newtype over `Vector<D>` that
//! enforces domain separation: spacing values represent positive physical
//! distances (mm, µm, etc.), not general displacements. The zero-cost
//! wrapper preserves `Vector`'s `Copy`, `PartialEq`, arithmetic, and component
//! access through `Deref<Target = Vector<D>>`.
//!
//! # Invariant
//!
//! Every component is finite and strictly positive. Safe constructors and
//! deserialization establish this invariant. Shared dereferencing cannot
//! modify any component. [`Spacing::try_set`] checks the replacement before
//! writing, so induction on the number of updates preserves the invariant.
//! The caller of [`Spacing::new_unchecked`] must establish the same premise.

use super::Vector;
use std::ops::Deref;

/// Tolerance for determining whether voxel spacing is isotropic.
const ISOTROPY_TOLERANCE: f64 = 1e-9;

/// Error returned when `Spacing` construction or mutation rejects a component.
#[derive(Debug, Clone)]
pub struct InvalidSpacing {
    /// The index of the first offending component.
    pub index: usize,
    /// The invalid value that was rejected (non-positive or non-finite).
    pub value: f64,
}

impl std::fmt::Display for InvalidSpacing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "spacing component [{}] must be positive, got {}",
            self.index, self.value
        )
    }
}

impl std::error::Error for InvalidSpacing {}

/// Physical spacing between adjacent pixels/voxels along each axis.
///
/// A `#[repr(transparent)]` newtype over `Vector<D>` providing:
/// - **Domain separation**: `Spacing` ≠ `Vector` at the type level, preventing
///   accidental mixing of spacing values with displacement/velocity vectors.
/// - **Zero-cost abstraction**: identical memory layout and ABI to `Vector<D>`.
/// - **`Vector` API access**: `Deref` to `Vector<D>` provides indexing, arithmetic,
///   `to_array()`, `to_vec()`, etc.
/// - **Domain-specific methods**: `uniform()`, `is_uniform()`, `min_spacing()`,
///   `max_spacing()`.
///
/// # Construction
///
/// Use `Spacing::new([...])`, `Spacing::try_new([...])`, `Spacing::from_vector(v)`,
/// or `Spacing::uniform(s)`. `Spacing::new()` and `Spacing::uniform()` assert that
/// all components are finite and strictly positive; `Spacing::try_new()` returns
/// `Result<Spacing<D>, InvalidSpacing>` for recoverable error handling.
/// `Spacing::new_unchecked()` skips validation for performance-critical paths
/// where the caller guarantees validity.
///
/// Deserialization validates: a serialized spacing with a zero, negative or
/// non-finite component is rejected with an error, exactly as
/// [`Spacing::try_new`] would reject it.
///
/// # Component access
///
/// ```
/// use ritk_spatial::{Spacing, Vector};
/// let mut s = Spacing::new([0.5, 1.25, 3.0]);
/// s.try_set(1, 2.5).expect("finite positive replacement");
/// let components: &Vector<3> = &s;
/// assert_eq!(components[1], 2.5);
/// assert!(s.try_set(1, 0.0).is_err());
/// assert_eq!(s.to_array(), [0.5, 2.5, 3.0]);
/// ```
///
/// Assignment would bypass validation.
///
/// ```compile_fail,E0596
/// use ritk_spatial::Spacing;
/// let mut s = Spacing::<3>::uniform(1.0);
/// s[1] = 0.0;
/// ```
///
/// A mutable vector reference would also allow unchecked writes.
///
/// ```compile_fail,E0596
/// use ritk_spatial::{Spacing, Vector};
/// let mut s = Spacing::<3>::uniform(1.0);
/// let components: &mut Vector<3> = &mut s;
/// components[2] = f64::INFINITY;
/// ```
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
#[repr(transparent)]
pub struct Spacing<const D: usize>(Vector<D>);

impl<'de, const D: usize> serde::Deserialize<'de> for Spacing<D> {
    fn deserialize<De: serde::Deserializer<'de>>(deserializer: De) -> Result<Self, De::Error> {
        // The derived newtype impl only checked the component count, so
        // `[0, -2, NaN]` produced a `Spacing` that violates its invariant.
        let vector = Vector::<D>::deserialize(deserializer)?;
        Self::try_new(vector.to_array()).map_err(serde::de::Error::custom)
    }
}

impl<const D: usize> Spacing<D> {
    /// Create spacing from an array of component values.
    ///
    /// Panics if any component is non-positive or non-finite. For a non-panicking
    /// variant, see [`Spacing::try_new`]. For a variant that skips
    /// validation entirely, see [`Spacing::new_unchecked`].
    #[inline]
    pub fn new(components: [f64; D]) -> Self {
        Self::validate_positive(&components);
        Self(Vector::new(components))
    }

    /// Create spacing from an array of component values, returning
    /// `Err(InvalidSpacing)` if any component is non-positive or non-finite.
    #[inline]
    pub fn try_new(components: [f64; D]) -> Result<Self, InvalidSpacing> {
        for (i, &v) in components.iter().enumerate() {
            if !v.is_finite() || v <= 0.0 {
                return Err(InvalidSpacing { index: i, value: v });
            }
        }
        Ok(Self(Vector::new(components)))
    }

    /// Create spacing without validation.
    ///
    /// # Safety
    ///
    /// The caller must ensure all components are strictly positive (> 0)
    /// and finite. Violating this invariant may cause incorrect behavior
    /// in downstream consumers that assume valid spacing (e.g., physical
    /// coordinate transforms, resampling, distance computations).
    #[inline]
    pub unsafe fn new_unchecked(components: [f64; D]) -> Self {
        #[cfg(debug_assertions)]
        for (i, &v) in components.iter().enumerate() {
            debug_assert!(
                v.is_finite() && v > 0.0,
                "Spacing::new_unchecked: component [{i}] must be positive and finite, got {v}"
            );
        }
        Self(Vector::new(components))
    }

    /// Create uniform spacing (same value for all dimensions).
    ///
    /// Asserts that `value` is finite and positive. This is the common case for unit
    /// spacing (`Spacing::uniform(1.0)`).
    #[inline]
    pub fn uniform(value: f64) -> Self {
        assert!(
            value.is_finite() && value > 0.0,
            "Spacing::uniform: value must be positive, got {value}"
        );
        Self(Vector::new(std::array::from_fn(|_| value)))
    }

    /// Create spacing from an existing `Vector<D>`.
    ///
    /// Asserts that all components of `v` are strictly positive, matching
    /// the invariant enforced by [`Spacing::new`].
    #[inline]
    pub fn from_vector(v: Vector<D>) -> Self {
        for i in 0..D {
            let val = v[i];
            assert!(
                val.is_finite() && val > 0.0,
                "Spacing::from_vector: component [{i}] must be positive, got {val}"
            );
        }
        Self(v)
    }

    /// Set one component, rejecting a zero, negative or non-finite value.
    ///
    /// On error every component retains its original bit pattern.
    ///
    /// # Panics
    ///
    /// Panics if `axis >= D`.
    #[inline]
    pub fn try_set(&mut self, axis: usize, value: f64) -> Result<(), InvalidSpacing> {
        assert!(
            axis < D,
            "Spacing::try_set: axis {axis} out of range for D = {D}"
        );
        if !value.is_finite() || value <= 0.0 {
            return Err(InvalidSpacing { index: axis, value });
        }
        self.0[axis] = value;
        Ok(())
    }

    /// Consume self and return the underlying `Vector<D>`.
    #[inline]
    pub fn into_vector(self) -> Vector<D> {
        self.0
    }

    /// Check if spacing is uniform (all components equal within tolerance).
    pub fn is_uniform(&self) -> bool {
        if D == 0 {
            return true;
        }
        let first = self[0];
        (1..D).all(|i| (self[i] - first).abs() < ISOTROPY_TOLERANCE)
    }

    /// Get the minimum spacing value.
    #[inline]
    pub fn min_spacing(&self) -> f64 {
        (0..D).map(|i| self[i]).fold(f64::INFINITY, |a, b| a.min(b))
    }

    /// Get the maximum spacing value.
    #[inline]
    pub fn max_spacing(&self) -> f64 {
        (0..D)
            .map(|i| self[i])
            .fold(f64::NEG_INFINITY, |a, b| a.max(b))
    }

    /// Convert spacing to a fixed-size array (zero-allocation).
    #[inline]
    pub fn to_array(&self) -> [f64; D] {
        self.0.to_array()
    }

    /// Assert all components are strictly positive and finite.
    #[inline]
    fn validate_positive(components: &[f64; D]) {
        for (i, &v) in components.iter().enumerate() {
            assert!(
                v.is_finite() && v > 0.0,
                "Spacing::new: component [{i}] must be positive, got {v}"
            );
        }
    }
}

impl<const D: usize> Deref for Spacing<D> {
    type Target = Vector<D>;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<const D: usize> From<[f64; D]> for Spacing<D> {
    #[inline]
    fn from(arr: [f64; D]) -> Self {
        Self::new(arr)
    }
}

impl<const D: usize> From<Vector<D>> for Spacing<D> {
    #[inline]
    fn from(v: Vector<D>) -> Self {
        Self::from_vector(v)
    }
}

impl<const D: usize> From<Spacing<D>> for Vector<D> {
    #[inline]
    fn from(s: Spacing<D>) -> Self {
        s.0
    }
}

#[cfg(test)]
#[path = "tests_spacing.rs"]
mod tests;
