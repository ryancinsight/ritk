//! The NIfTI-1 and NIfTI-2 fixed-header layouts as one offsets table each.
//!
//! The two layouts hold the same fields at different offsets and widths
//! (`nifti1.h`: `short` dims and codes, `float` reals, `char` units; `nifti2.h`:
//! `int64_t` dims, `int` codes, `double` reals). [`Layout`] names each width as
//! an associated type and each offset as an associated constant, so one
//! generic parser and one generic encoder serve both versions.

use super::convert::checked_f64_to_f32;
use super::raw::{read_array, read_field, write_field};
use super::validate::{validate_i64_vox_offset, validate_vox_offset};
use super::HeaderVersion;
use anyhow::{bail, Context, Result};
use consus_core::{ByteOrder, EndianScalar};
use ritk_codecs::analyze_nifti1_layout as wire;

/// A header scalar stored at one width and held at a wider one in the model.
pub(super) trait Stored<W>: EndianScalar + Copy {
    /// Widens the stored value to the model type.
    fn widen(self) -> W;
    /// Narrows a model value to the stored width, naming `field` on failure.
    fn narrow(value: W, field: &'static str) -> Result<Self>;
}

macro_rules! integer_storage {
    ($($stored:ty => $wide:ty),+ $(,)?) => {
        $(impl Stored<$wide> for $stored {
            fn widen(self) -> $wide {
                <$wide>::from(self)
            }

            fn narrow(value: $wide, field: &'static str) -> Result<Self> {
                <$stored>::try_from(value).with_context(|| {
                    format!("NIfTI {field} value {value} exceeds its {}-byte header field",
                        <$stored as EndianScalar>::BYTE_WIDTH)
                })
            }
        })+
    };
}

integer_storage!(i16 => i64, i64 => i64, i16 => i32, i32 => i32, u8 => i32);

impl Stored<f64> for f32 {
    fn widen(self) -> f64 {
        f64::from(self)
    }

    /// Non-finite values pass through, since NaN and infinity are valid
    /// `float` contents for descriptive fields; finite values must fit `f32`.
    fn narrow(value: f64, field: &'static str) -> Result<Self> {
        if value.is_finite() {
            checked_f64_to_f32(value, field)
        } else {
            Ok(value as f32)
        }
    }
}

impl Stored<f64> for f64 {
    fn widen(self) -> f64 {
        self
    }

    fn narrow(value: f64, _field: &'static str) -> Result<Self> {
        Ok(value)
    }
}

/// Reads the field at `offset` stored as `S` and widens it.
pub(super) fn get<S: Stored<W>, W>(bytes: &[u8], offset: usize, order: ByteOrder) -> Result<W> {
    Ok(read_field::<S>(bytes, offset, order)?.widen())
}

/// Narrows `value` to `S` and writes it little-endian at `offset`.
pub(super) fn put<S: Stored<W>, W>(
    out: &mut [u8],
    offset: usize,
    value: W,
    field: &'static str,
) -> Result<()> {
    write_field::<S>(out, offset, S::narrow(value, field)?);
    Ok(())
}

/// Fields the standard reserves: NIfTI-1 keeps ANALYZE 7.5's unused
/// `data_type`, `db_name`, `extents`, `session_error`, `regular`, `glmax` and
/// `glmin`; NIfTI-2 has `unused_str[15]`. They are kept so a header re-encodes
/// to the bytes it was parsed from.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct NiftiReserved {
    pub(super) data_type: [u8; 10],
    pub(super) db_name: [u8; 18],
    pub(super) extents: i32,
    pub(super) session_error: i16,
    pub(super) regular: u8,
    pub(super) glmax: i32,
    pub(super) glmin: i32,
    pub(super) unused: [u8; 15],
}

/// One fixed-header layout: field widths and byte offsets.
pub(super) trait Layout {
    const VERSION: HeaderVersion;
    /// `sizeof_hdr`.
    const LEN: usize;
    /// Width of `dim`, `slice_start` and `slice_end`.
    type Int: Stored<i64>;
    /// Width of `intent_code`, `qform_code` and `sform_code`.
    type Code: Stored<i32>;
    /// Width of `slice_code` and `xyzt_units`.
    type Small: Stored<i32>;
    /// Width of every real-valued field.
    type Float: Stored<f64>;
    const DIM: usize;
    const INTENT_P1: usize;
    const INTENT_CODE: usize;
    const DATATYPE: usize;
    const BITPIX: usize;
    const SLICE_START: usize;
    const PIXDIM: usize;
    const VOX_OFFSET: usize;
    const SCL_SLOPE: usize;
    const SCL_INTER: usize;
    const SLICE_END: usize;
    const SLICE_CODE: usize;
    const XYZT_UNITS: usize;
    const CAL_MAX: usize;
    const CAL_MIN: usize;
    const SLICE_DURATION: usize;
    const TOFFSET: usize;
    const DESCRIP: usize;
    const AUX_FILE: usize;
    const QFORM_CODE: usize;
    const SFORM_CODE: usize;
    /// `quatern_b`; `quatern_c`, `quatern_d` and `qoffset_x..z` follow it.
    const QUATERN_B: usize;
    /// `srow_x`; `srow_y` and `srow_z` follow it.
    const SROW_X: usize;
    const INTENT_NAME: usize;
    const DIM_INFO: usize;

    /// Bytes per element of an [`Self::Int`] array.
    const INT_WIDTH: usize = <Self::Int as EndianScalar>::BYTE_WIDTH;
    /// Bytes per element of a [`Self::Float`] array.
    const FLOAT_WIDTH: usize = <Self::Float as EndianScalar>::BYTE_WIDTH;

    fn check_magic(bytes: &[u8]) -> Result<()>;
    fn write_magic(out: &mut [u8]);
    /// `vox_offset`, checked to be a whole byte offset past the extender.
    fn read_vox_offset(bytes: &[u8], order: ByteOrder) -> Result<usize>;
    fn write_vox_offset(out: &mut [u8], vox_offset: usize) -> Result<()>;
    fn read_reserved(bytes: &[u8], order: ByteOrder) -> Result<NiftiReserved>;
    fn write_reserved(out: &mut [u8], reserved: &NiftiReserved);
}

/// NIfTI-1.1 (`nifti_1_header`, 348 bytes).
pub(super) struct Nifti1;

/// NIfTI-2 (`nifti_2_header`, 540 bytes).
pub(super) struct Nifti2;

pub(super) const NIFTI1_MAGIC_SINGLE_FILE: [u8; 4] = *b"n+1\0";
pub(super) const NIFTI2_MAGIC_SINGLE_FILE: [u8; 8] = *b"n+2\0\r\n\x1a\n";

impl Layout for Nifti1 {
    const VERSION: HeaderVersion = HeaderVersion::One;
    const LEN: usize = wire::LEN;
    type Int = i16;
    type Code = i16;
    type Small = u8;
    type Float = f32;
    const DIM: usize = wire::DIM;
    const INTENT_P1: usize = 56;
    const INTENT_CODE: usize = 68;
    const DATATYPE: usize = wire::DATATYPE;
    const BITPIX: usize = wire::BITPIX;
    const SLICE_START: usize = 74;
    const PIXDIM: usize = wire::PIXDIM;
    const VOX_OFFSET: usize = wire::VOX_OFFSET;
    const SCL_SLOPE: usize = wire::SCALE;
    const SCL_INTER: usize = 116;
    const SLICE_END: usize = 120;
    const SLICE_CODE: usize = 122;
    const XYZT_UNITS: usize = 123;
    const CAL_MAX: usize = 124;
    const CAL_MIN: usize = 128;
    const SLICE_DURATION: usize = 132;
    const TOFFSET: usize = 136;
    const DESCRIP: usize = wire::DESCRIP;
    const AUX_FILE: usize = 228;
    const QFORM_CODE: usize = 252;
    const SFORM_CODE: usize = 254;
    const QUATERN_B: usize = 256;
    const SROW_X: usize = 280;
    const INTENT_NAME: usize = 328;
    const DIM_INFO: usize = 39;

    fn check_magic(bytes: &[u8]) -> Result<()> {
        if read_array::<4>(bytes, wire::NIFTI_MAGIC)? != NIFTI1_MAGIC_SINGLE_FILE {
            bail!("Unsupported NIfTI-1 magic; expected single-file n+1");
        }
        Ok(())
    }

    fn write_magic(out: &mut [u8]) {
        out[wire::NIFTI_MAGIC..wire::LEN].copy_from_slice(&NIFTI1_MAGIC_SINGLE_FILE);
    }

    fn read_vox_offset(bytes: &[u8], order: ByteOrder) -> Result<usize> {
        validate_vox_offset(
            Self::VERSION,
            get::<f32, f64>(bytes, Self::VOX_OFFSET, order)?,
        )
    }

    /// `vox_offset` is a `float` in NIfTI-1, so it must be an exact integer.
    fn write_vox_offset(out: &mut [u8], vox_offset: usize) -> Result<()> {
        let offset = u32::try_from(vox_offset).context("NIfTI-1 vox_offset exceeds u32")?;
        let encoded = checked_f64_to_f32(f64::from(offset), "vox_offset")?;
        if f64::from(encoded) != f64::from(offset) {
            bail!("NIfTI-1 vox_offset cannot be represented as an exact f32 integer");
        }
        write_field::<f32>(out, Self::VOX_OFFSET, encoded);
        Ok(())
    }

    fn read_reserved(bytes: &[u8], order: ByteOrder) -> Result<NiftiReserved> {
        Ok(NiftiReserved {
            data_type: read_array::<10>(bytes, 4)?,
            db_name: read_array::<18>(bytes, 14)?,
            extents: read_field::<i32>(bytes, wire::EXTENTS, order)?,
            session_error: read_field::<i16>(bytes, 36, order)?,
            regular: bytes[wire::REGULAR],
            glmax: read_field::<i32>(bytes, 140, order)?,
            glmin: read_field::<i32>(bytes, 144, order)?,
            unused: [0; 15],
        })
    }

    fn write_reserved(out: &mut [u8], reserved: &NiftiReserved) {
        out[4..14].copy_from_slice(&reserved.data_type);
        out[14..32].copy_from_slice(&reserved.db_name);
        write_field::<i32>(out, wire::EXTENTS, reserved.extents);
        write_field::<i16>(out, 36, reserved.session_error);
        out[wire::REGULAR] = reserved.regular;
        write_field::<i32>(out, 140, reserved.glmax);
        write_field::<i32>(out, 144, reserved.glmin);
    }
}

impl Layout for Nifti2 {
    const VERSION: HeaderVersion = HeaderVersion::Two;
    const LEN: usize = 540;
    type Int = i64;
    type Code = i32;
    type Small = i32;
    type Float = f64;
    const DIM: usize = 16;
    const INTENT_P1: usize = 80;
    const INTENT_CODE: usize = 504;
    const DATATYPE: usize = 12;
    const BITPIX: usize = 14;
    const SLICE_START: usize = 224;
    const PIXDIM: usize = 104;
    const VOX_OFFSET: usize = 168;
    const SCL_SLOPE: usize = 176;
    const SCL_INTER: usize = 184;
    const SLICE_END: usize = 232;
    const SLICE_CODE: usize = 496;
    const XYZT_UNITS: usize = 500;
    const CAL_MAX: usize = 192;
    const CAL_MIN: usize = 200;
    const SLICE_DURATION: usize = 208;
    const TOFFSET: usize = 216;
    const DESCRIP: usize = 240;
    const AUX_FILE: usize = 320;
    const QFORM_CODE: usize = 344;
    const SFORM_CODE: usize = 348;
    const QUATERN_B: usize = 352;
    const SROW_X: usize = 400;
    const INTENT_NAME: usize = 508;
    const DIM_INFO: usize = 524;

    fn check_magic(bytes: &[u8]) -> Result<()> {
        if read_array::<8>(bytes, 4)? != NIFTI2_MAGIC_SINGLE_FILE {
            bail!("Unsupported NIfTI-2 magic; expected single-file n+2");
        }
        Ok(())
    }

    fn write_magic(out: &mut [u8]) {
        out[4..12].copy_from_slice(&NIFTI2_MAGIC_SINGLE_FILE);
    }

    fn read_vox_offset(bytes: &[u8], order: ByteOrder) -> Result<usize> {
        validate_i64_vox_offset(
            Self::VERSION,
            read_field::<i64>(bytes, Self::VOX_OFFSET, order)?,
        )
    }

    fn write_vox_offset(out: &mut [u8], vox_offset: usize) -> Result<()> {
        let offset = i64::try_from(vox_offset).context("NIfTI-2 vox_offset exceeds i64")?;
        write_field::<i64>(out, Self::VOX_OFFSET, offset);
        Ok(())
    }

    fn read_reserved(bytes: &[u8], _order: ByteOrder) -> Result<NiftiReserved> {
        Ok(NiftiReserved {
            unused: read_array::<15>(bytes, 525)?,
            ..NiftiReserved::default()
        })
    }

    fn write_reserved(out: &mut [u8], reserved: &NiftiReserved) {
        out[525..540].copy_from_slice(&reserved.unused);
    }
}
