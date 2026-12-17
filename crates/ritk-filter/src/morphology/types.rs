//! Domain newtypes for binary morphology filters.

use serde::{Deserialize, Serialize};

/// Foreground intensity value in binary morphology operations.
///
/// Replaces bare `f32` in struct fields and method signatures where the
/// semantic is "the voxel value treated as foreground" (ITK `SetForegroundValue`).
///
/// Default: `1.0` (ITK convention).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ForegroundValue(pub f32);

impl ForegroundValue {
    /// Canonical foreground value of 1.0 (ITK default).
    pub const ONE: Self = Self(1.0);
}

impl From<f32> for ForegroundValue {
    fn from(value: f32) -> Self {
        Self(value)
    }
}

impl From<ForegroundValue> for f32 {
    fn from(value: ForegroundValue) -> Self {
        value.0
    }
}

impl Default for ForegroundValue {
    fn default() -> Self {
        Self::ONE
    }
}

impl PartialEq<f32> for ForegroundValue {
    fn eq(&self, other: &f32) -> bool {
        self.0 == *other
    }
}

impl PartialEq<ForegroundValue> for f32 {
    fn eq(&self, other: &ForegroundValue) -> bool {
        *self == other.0
    }
}

/// Typed foreground predicate shared by every binary morphology operation
/// (erode, dilate, open, close, fill-holes) in `ritk-filter` and
/// `ritk-segmentation` (#1471).
///
/// - [`Foreground::Exactly`]: the ITK foreground *predicate*.
///   `itk::BinaryErodeImageFilter`, `itk::BinaryDilateImageFilter` and
///   `itk::BinaryFillholeImageFilter` treat a pixel as foreground iff it
///   equals `ForegroundValue`; every other value, including a different
///   non-zero label, is not foreground.
/// - [`Foreground::Above`]: threshold semantics, `v > t`, for masks stored as
///   probabilities or resampled with linear interpolation, and for 8-bit
///   exports (`255`). [`Foreground::BINARY_MASK`] (`v > 0.5`) is the
///   `ritk-segmentation` and Python convention.
///
/// Every operation writes binary output `{0, output_value()}`: `ForegroundValue`
/// for `Exactly`, `1.0` for `Above`. This differs from ITK by design (#1471).
/// ITK passes non-foreground input values through: `BinaryFillholeImageFilter`
/// masks the input with `LabelMapMaskImageFilter` (`SetFeatureImage(input)`,
/// `SetNegated(true)`), so a `255` shell under `ForegroundValue = 1` comes back
/// unchanged, and `BinaryErodeImageFilter` / `BinaryDilateImageFilter` leave
/// voxels they do not change at their input value. ritk maps every voxel that
/// is not foreground in the result to `0`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum Foreground {
    /// Foreground iff the voxel equals this value (ITK `SetForegroundValue`).
    Exactly(ForegroundValue),
    /// Foreground iff the voxel is strictly greater than this threshold.
    Above(f32),
}

impl Foreground {
    /// `v > 0.5` ([`ritk_statistics::FOREGROUND_THRESHOLD`]): the binary-mask
    /// convention of `ritk-segmentation` and `ritk-statistics`.
    pub const BINARY_MASK: Self = Self::Above(ritk_statistics::FOREGROUND_THRESHOLD);

    /// Whether `value` is foreground under this predicate.
    #[inline]
    #[must_use]
    pub fn contains(self, value: f32) -> bool {
        match self {
            Self::Exactly(fg) => value == fg.0,
            Self::Above(threshold) => value > threshold,
        }
    }

    /// The value written for foreground output voxels.
    #[must_use]
    pub fn output_value(self) -> f32 {
        match self {
            Self::Exactly(fg) => fg.0,
            Self::Above(_) => 1.0,
        }
    }

    /// The predicate that recognises this predicate's own binary output
    /// (`Exactly(output_value())`), for the second stage of open/close.
    #[must_use]
    pub fn output_predicate(self) -> Self {
        Self::Exactly(ForegroundValue(self.output_value()))
    }

    /// Classify every sample once. The predicate is matched once per call,
    /// not per sample, so each arm is a monomorphic loop.
    #[must_use]
    pub fn classify(self, data: &[f32]) -> Vec<bool> {
        match self {
            Self::Exactly(fg) => data.iter().map(|&v| v == fg.0).collect(),
            Self::Above(threshold) => data.iter().map(|&v| v > threshold).collect(),
        }
    }
}

impl Default for Foreground {
    fn default() -> Self {
        Self::Exactly(ForegroundValue::ONE)
    }
}

impl From<ForegroundValue> for Foreground {
    fn from(value: ForegroundValue) -> Self {
        Self::Exactly(value)
    }
}

impl From<f32> for Foreground {
    fn from(value: f32) -> Self {
        Self::Exactly(ForegroundValue(value))
    }
}
