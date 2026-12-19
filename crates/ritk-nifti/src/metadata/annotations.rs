//! Descriptive NIfTI header fields: intent, text, display range, MR
//! acquisition axes and slice timing.
//!
//! Field names, widths and codes follow `nifti1.h` (NIfTI-1.1) and `nifti2.h`.
//! NIfTI-1 stores the scalars below as `short`/`char`/`float` and NIfTI-2 as
//! `int64_t`/`int`/`double`; the model holds the NIfTI-2 width so both versions
//! decode losslessly, and encoding a NIfTI-1 header checks each narrowing.

use super::text::NiftiText;

/// Statistical or semantic meaning of the voxel values (`intent_code`,
/// `intent_p1..3`, `intent_name`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NiftiIntent {
    /// `NIFTI_INTENT_*` code; `short` in NIfTI-1, `int` in NIfTI-2.
    pub code: i32,
    /// `intent_p1`, `intent_p2`, `intent_p3`, e.g. the degrees of freedom of a
    /// t statistic.
    pub parameters: [f64; 3],
    /// `intent_name[16]`.
    pub name: NiftiText<16>,
}

impl NiftiIntent {
    /// `NIFTI_INTENT_NONE`.
    pub const NONE: i32 = 0;
    /// `NIFTI_INTENT_TTEST`: Student t statistic, `p1` degrees of freedom.
    pub const TTEST: i32 = 3;
    /// `NIFTI_INTENT_FTEST`: Fisher F statistic, `p1`, `p2` degrees of freedom.
    pub const FTEST: i32 = 4;
    /// `NIFTI_INTENT_ZSCORE`: standard normal statistic.
    pub const ZSCORE: i32 = 5;
    /// `NIFTI_INTENT_ESTIMATE`: values estimate a parameter.
    pub const ESTIMATE: i32 = 1001;
    /// `NIFTI_INTENT_LABEL`: values index a label set.
    pub const LABEL: i32 = 1002;
    /// `NIFTI_INTENT_DISPVECT`: `dim[5]` holds a displacement vector.
    pub const DISPVECT: i32 = 1006;
    /// `NIFTI_INTENT_VECTOR`: `dim[5]` holds a vector.
    pub const VECTOR: i32 = 1007;
    /// `NIFTI_INTENT_SYMMATRIX`: `dim[5]` holds a packed symmetric matrix.
    pub const SYMMATRIX: i32 = 1005;
    /// `NIFTI_INTENT_TIME_SERIES`: the fourth axis is a time series.
    pub const TIME_SERIES: i32 = 2001;
}

/// The packed `dim_info` byte naming the frequency, phase and slice
/// acquisition axes (`DIM_INFO_TO_FREQ_DIM` and friends in `nifti1.h`).
///
/// Each two-bit field holds `1`, `2` or `3` for a voxel axis, or `0` when
/// unknown. The raw byte, including its unused high bits, is kept verbatim.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct NiftiDimInfo(pub u8);

impl NiftiDimInfo {
    /// Packs the three axes as `FPS_INTO_DIM_INFO` does.
    ///
    /// Each argument is `0` for unknown or a voxel axis `1..=3`; higher bits
    /// are discarded, as in the C macro.
    #[must_use]
    pub const fn new(frequency: u8, phase: u8, slice: u8) -> Self {
        Self((frequency & 0x03) | ((phase & 0x03) << 2) | ((slice & 0x03) << 4))
    }

    /// Frequency-encoding voxel axis (`1..=3`), if known.
    #[must_use]
    pub const fn frequency(self) -> Option<u8> {
        Self::axis(self.0)
    }

    /// Phase-encoding voxel axis (`1..=3`), if known.
    #[must_use]
    pub const fn phase(self) -> Option<u8> {
        Self::axis(self.0 >> 2)
    }

    /// Slice-acquisition voxel axis (`1..=3`), if known.
    #[must_use]
    pub const fn slice(self) -> Option<u8> {
        Self::axis(self.0 >> 4)
    }

    const fn axis(bits: u8) -> Option<u8> {
        match bits & 0x03 {
            0 => None,
            axis => Some(axis),
        }
    }
}

/// Slice acquisition order (`NIFTI_SLICE_*` in `nifti1.h`).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[non_exhaustive]
pub enum NiftiSliceOrder {
    /// `NIFTI_SLICE_SEQ_INC` (1).
    SequentialIncreasing,
    /// `NIFTI_SLICE_SEQ_DEC` (2).
    SequentialDecreasing,
    /// `NIFTI_SLICE_ALT_INC` (3).
    AlternatingIncreasing,
    /// `NIFTI_SLICE_ALT_DEC` (4).
    AlternatingDecreasing,
    /// `NIFTI_SLICE_ALT_INC2` (5), starting at the second slice.
    AlternatingIncreasing2,
    /// `NIFTI_SLICE_ALT_DEC2` (6), starting at the second-to-last slice.
    AlternatingDecreasing2,
}

/// Slice-timing fields: `slice_code`, `slice_start`, `slice_end` and
/// `slice_duration`.
///
/// `slice_duration` is in the temporal unit of `xyzt_units`; see
/// [`crate::NiftiUnits::temporal`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NiftiSliceTiming {
    /// `slice_code`; `char` in NIfTI-1, `int` in NIfTI-2.
    pub code: i32,
    /// `slice_start`, the first timed slice.
    pub start: i64,
    /// `slice_end`, the last timed slice.
    pub end: i64,
    /// `slice_duration`, the time to acquire one slice.
    pub duration: f64,
}

impl NiftiSliceTiming {
    /// The acquisition order named by `code`, or `None` for
    /// `NIFTI_SLICE_UNKNOWN` (0) and codes the standard does not define.
    #[must_use]
    pub const fn order(&self) -> Option<NiftiSliceOrder> {
        Some(match self.code {
            1 => NiftiSliceOrder::SequentialIncreasing,
            2 => NiftiSliceOrder::SequentialDecreasing,
            3 => NiftiSliceOrder::AlternatingIncreasing,
            4 => NiftiSliceOrder::AlternatingDecreasing,
            5 => NiftiSliceOrder::AlternatingIncreasing2,
            6 => NiftiSliceOrder::AlternatingDecreasing2,
            _ => return None,
        })
    }
}

/// Descriptive header fields with no bearing on voxel layout or geometry.
///
/// These are the fields a load-process-save pipeline must carry unchanged:
/// NiBabel and `nifti1_io.c` round-trip each of them.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct NiftiAnnotations {
    /// Intent code, parameters and name.
    pub intent: NiftiIntent,
    /// `descrip[80]`, free text.
    pub descrip: NiftiText<80>,
    /// `aux_file[24]`, an auxiliary file name such as a colour table.
    pub aux_file: NiftiText<24>,
    /// `cal_min`, the display range minimum.
    pub cal_min: f64,
    /// `cal_max`, the display range maximum.
    pub cal_max: f64,
    /// `dim_info`, the MR frequency, phase and slice axes.
    pub dim_info: NiftiDimInfo,
    /// Slice acquisition timing.
    pub slice_timing: NiftiSliceTiming,
    /// `toffset`, the time coordinate of the first volume, in the temporal unit.
    pub toffset: f64,
}
