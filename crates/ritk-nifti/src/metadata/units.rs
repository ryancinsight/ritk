//! The packed `xyzt_units` field (`XYZT_TO_SPACE`/`XYZT_TO_TIME` in `nifti1.h`).

use aequitas::systems::si::quantities::Time;
use aequitas::systems::si::units::{Microsecond, Millisecond, Second};

/// Spatial-unit mask (`XYZT_TO_SPACE`, `0x07`).
const SPACE_MASK: i32 = 0x07;
/// Temporal-unit mask (`XYZT_TO_TIME`, `0x38`).
const TIME_MASK: i32 = 0x38;

/// Units of `pixdim[1..=3]`, the spatial transforms, and of `pixdim[4]`,
/// `slice_duration` and `toffset`, packed in one `xyzt_units` value.
///
/// The raw value is kept, including bits outside both masks, so a header is
/// written back exactly as read.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct NiftiUnits(pub i32);

/// Spatial unit code (`NIFTI_UNITS_METER`, `_MM`, `_MICRON`).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[non_exhaustive]
pub enum NiftiSpatialUnit {
    /// `NIFTI_UNITS_UNKNOWN` (0).
    Unknown,
    /// `NIFTI_UNITS_METER` (1).
    Meter,
    /// `NIFTI_UNITS_MM` (2).
    Millimeter,
    /// `NIFTI_UNITS_MICRON` (3).
    Micron,
    /// A spatial code the standard does not define.
    Undefined(i32),
}

/// Temporal unit code (`NIFTI_UNITS_SEC` through `NIFTI_UNITS_RADS`).
///
/// The standard puts the spectral units hertz, ppm and rad/s in the same bits,
/// for a fourth axis that is a spectrum rather than time.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[non_exhaustive]
pub enum NiftiTemporalUnit {
    /// `NIFTI_UNITS_UNKNOWN` (0).
    Unknown,
    /// `NIFTI_UNITS_SEC` (8).
    Second,
    /// `NIFTI_UNITS_MSEC` (16).
    Millisecond,
    /// `NIFTI_UNITS_USEC` (24).
    Microsecond,
    /// `NIFTI_UNITS_HZ` (32).
    Hertz,
    /// `NIFTI_UNITS_PPM` (40).
    PartsPerMillion,
    /// `NIFTI_UNITS_RADS` (48).
    RadiansPerSecond,
    /// A temporal code the standard does not define.
    Undefined(i32),
}

impl NiftiUnits {
    /// The spatial unit in `xyzt_units & 0x07`.
    #[must_use]
    pub const fn spatial(self) -> NiftiSpatialUnit {
        match self.0 & SPACE_MASK {
            0 => NiftiSpatialUnit::Unknown,
            1 => NiftiSpatialUnit::Meter,
            2 => NiftiSpatialUnit::Millimeter,
            3 => NiftiSpatialUnit::Micron,
            code => NiftiSpatialUnit::Undefined(code),
        }
    }

    /// The temporal unit in `xyzt_units & 0x38`.
    #[must_use]
    pub const fn temporal(self) -> NiftiTemporalUnit {
        match self.0 & TIME_MASK {
            0 => NiftiTemporalUnit::Unknown,
            8 => NiftiTemporalUnit::Second,
            16 => NiftiTemporalUnit::Millisecond,
            24 => NiftiTemporalUnit::Microsecond,
            32 => NiftiTemporalUnit::Hertz,
            40 => NiftiTemporalUnit::PartsPerMillion,
            48 => NiftiTemporalUnit::RadiansPerSecond,
            code => NiftiTemporalUnit::Undefined(code),
        }
    }

    /// These units with the spatial bits replaced by `spatial_code & 0x07`;
    /// every other bit is kept.
    #[must_use]
    pub const fn with_spatial_code(self, spatial_code: i32) -> Self {
        Self((self.0 & !SPACE_MASK) | (spatial_code & SPACE_MASK))
    }

    /// `value`, given in the temporal unit, as a duration.
    ///
    /// `None` when the temporal unit is unknown or spectral, so the value is
    /// not a time.
    #[must_use]
    pub fn time(self, value: f64) -> Option<Time> {
        match self.temporal() {
            NiftiTemporalUnit::Second => Some(Time::from_unit::<Second>(value)),
            NiftiTemporalUnit::Millisecond => Some(Time::from_unit::<Millisecond>(value)),
            NiftiTemporalUnit::Microsecond => Some(Time::from_unit::<Microsecond>(value)),
            _ => None,
        }
    }
}
