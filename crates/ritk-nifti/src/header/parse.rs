//! NIfTI single-file header decoding in either byte order, through the one
//! generic [`Layout`] parser for both versions.

use super::layout::{get, Layout, Nifti1, Nifti2};
use super::raw::{read_array, read_field};
use super::types::{HeaderVersion, NiftiHeader};
use super::validate::{validate_bitpix, validate_dims};
use super::NiftiDatatype;
use crate::metadata::{
    parse_extensions, parse_shared_extensions, NiftiAnnotations, NiftiDimInfo, NiftiIntent,
    NiftiSliceTiming, NiftiText,
};
use anyhow::{bail, Result};
use consus_core::ByteOrder;
use std::ops::Range;
use std::sync::Arc;

impl NiftiHeader {
    pub(super) fn layout(bytes: &[u8]) -> Result<(HeaderVersion, ByteOrder)> {
        if bytes.len() < 4 {
            bail!(
                "NIfTI header requires at least 4 bytes, got {}",
                bytes.len()
            );
        }

        let little = read_field::<i32>(bytes, 0, ByteOrder::LittleEndian)?;
        let big = read_field::<i32>(bytes, 0, ByteOrder::BigEndian)?;
        match (little, big) {
            (348, _) => Ok((HeaderVersion::One, ByteOrder::LittleEndian)),
            (_, 348) => Ok((HeaderVersion::One, ByteOrder::BigEndian)),
            (540, _) => Ok((HeaderVersion::Two, ByteOrder::LittleEndian)),
            (_, 540) => Ok((HeaderVersion::Two, ByteOrder::BigEndian)),
            _ => bail!("Invalid NIfTI sizeof_hdr; expected 348 or 540"),
        }
    }

    /// Parses the fixed header and every extension before `vox_offset`.
    ///
    /// # Errors
    ///
    /// When the fixed header is invalid, or when the extender flag is set and
    /// `bytes` ends before `vox_offset`, so the extensions cannot be read.
    pub(crate) fn parse(bytes: &[u8]) -> Result<Self> {
        let mut header = Self::parse_fixed(bytes)?;
        if let Some(region) = header.extension_region(bytes)? {
            header.extensions = parse_extensions(&bytes[region], header.endian)?;
        }
        Ok(header)
    }

    /// Materialize extension views after a document's fixed header and
    /// sample range have been validated.
    pub(crate) fn load_shared_extensions(&mut self, bytes: &Arc<Vec<u8>>) -> Result<()> {
        if let Some(region) = self.extension_region(bytes)? {
            self.extensions = parse_shared_extensions(bytes, region, self.endian)?;
        }
        Ok(())
    }

    /// Validate the same extension region bounds without allocating payloads.
    pub(crate) fn parse_without_extensions(bytes: &[u8]) -> Result<Self> {
        let header = Self::parse_fixed(bytes)?;
        let _ = header.extension_region(bytes)?;
        Ok(header)
    }

    fn extension_region(&self, bytes: &[u8]) -> Result<Option<Range<usize>>> {
        let start = self.version.header_len();
        if bytes.get(start).is_some_and(|&flag| flag != 0) {
            let region = start..self.vox_offset;
            if bytes.get(region.clone()).is_none() {
                bail!(
                    "NIfTI extensions end at vox_offset {}, beyond the {} bytes read",
                    self.vox_offset,
                    bytes.len()
                );
            }
            return Ok(Some(region));
        }
        Ok(None)
    }

    /// Parses the fixed header alone, for callers holding only its prefix.
    pub(crate) fn parse_fixed(bytes: &[u8]) -> Result<Self> {
        match Self::layout(bytes)? {
            (HeaderVersion::One, order) => parse_layout::<Nifti1>(bytes, order),
            (HeaderVersion::Two, order) => parse_layout::<Nifti2>(bytes, order),
        }
    }
}

fn parse_layout<L: Layout>(bytes: &[u8], endian: ByteOrder) -> Result<NiftiHeader> {
    let version = L::VERSION;
    if bytes.len() < L::LEN {
        bail!(
            "NIfTI-{} header requires {} bytes, got {}",
            version.number(),
            L::LEN,
            bytes.len()
        );
    }
    L::check_magic(bytes)?;

    let mut raw_dim = [0_i64; 8];
    for (index, slot) in raw_dim.iter_mut().enumerate() {
        *slot = get::<L::Int, i64>(bytes, L::DIM + index * L::INT_WIDTH, endian)?;
    }
    let dim = validate_dims(version, raw_dim)?;

    let datatype = NiftiDatatype::from_code(read_field::<i16>(bytes, L::DATATYPE, endian)?)?;
    validate_bitpix(datatype, read_field::<i16>(bytes, L::BITPIX, endian)?)?;

    let float = |offset: usize| get::<L::Float, f64>(bytes, offset, endian);
    let floats = |offset: usize| -> Result<[f64; 4]> {
        Ok([
            float(offset)?,
            float(offset + L::FLOAT_WIDTH)?,
            float(offset + 2 * L::FLOAT_WIDTH)?,
            float(offset + 3 * L::FLOAT_WIDTH)?,
        ])
    };
    let mut pixdim = [0.0_f64; 8];
    for (index, slot) in pixdim.iter_mut().enumerate() {
        *slot = float(L::PIXDIM + index * L::FLOAT_WIDTH)?;
    }
    let quatern = |index: usize| float(L::QUATERN_B + index * L::FLOAT_WIDTH);

    Ok(NiftiHeader {
        version,
        dim,
        datatype,
        pixdim,
        vox_offset: L::read_vox_offset(bytes, endian)?,
        qform_code: get::<L::Code, i32>(bytes, L::QFORM_CODE, endian)?,
        sform_code: get::<L::Code, i32>(bytes, L::SFORM_CODE, endian)?,
        quatern_b: quatern(0)?,
        quatern_c: quatern(1)?,
        quatern_d: quatern(2)?,
        quatern_x: quatern(3)?,
        quatern_y: quatern(4)?,
        quatern_z: quatern(5)?,
        srow_x: floats(L::SROW_X)?,
        srow_y: floats(L::SROW_X + 4 * L::FLOAT_WIDTH)?,
        srow_z: floats(L::SROW_X + 8 * L::FLOAT_WIDTH)?,
        scl_slope: float(L::SCL_SLOPE)?,
        scl_inter: float(L::SCL_INTER)?,
        xyzt_units: get::<L::Small, i32>(bytes, L::XYZT_UNITS, endian)?,
        annotations: NiftiAnnotations {
            intent: NiftiIntent {
                code: get::<L::Code, i32>(bytes, L::INTENT_CODE, endian)?,
                parameters: [
                    float(L::INTENT_P1)?,
                    float(L::INTENT_P1 + L::FLOAT_WIDTH)?,
                    float(L::INTENT_P1 + 2 * L::FLOAT_WIDTH)?,
                ],
                name: NiftiText::from_bytes(read_array::<16>(bytes, L::INTENT_NAME)?),
            },
            descrip: NiftiText::from_bytes(read_array::<80>(bytes, L::DESCRIP)?),
            aux_file: NiftiText::from_bytes(read_array::<24>(bytes, L::AUX_FILE)?),
            cal_min: float(L::CAL_MIN)?,
            cal_max: float(L::CAL_MAX)?,
            dim_info: NiftiDimInfo(bytes[L::DIM_INFO]),
            slice_timing: NiftiSliceTiming {
                code: get::<L::Small, i32>(bytes, L::SLICE_CODE, endian)?,
                start: get::<L::Int, i64>(bytes, L::SLICE_START, endian)?,
                end: get::<L::Int, i64>(bytes, L::SLICE_END, endian)?,
                duration: float(L::SLICE_DURATION)?,
            },
            toffset: float(L::TOFFSET)?,
        },
        reserved: L::read_reserved(bytes, endian)?,
        extensions: Vec::new(),
        endian,
    })
}
