//! Analyze 7.5 header layout — one definition of the 348-byte field map.
//!
//! The reader, the writer, and the stored-sample conversion all parse or emit
//! the same 348-byte block. Keeping the offsets, the datatype codes, and the
//! endianness here means a field is declared once and every consumer agrees on
//! its meaning.
//!
//! # Field map (key fields)
//!
//! | Offset | Type  | Field           | Meaning                                 |
//! |--------|-------|-----------------|-----------------------------------------|
//! |      0 | i32   | `sizeof_hdr`    | Must equal 348                          |
//! |     32 | i32   | `extents`       | Must equal 16 384                       |
//! |     38 | u8    | `regular`       | `b'r'`                                  |
//! |     40 | i16   | `dim[0]`        | Number of dimensions (3 or 4)           |
//! |     42 | i16   | `dim[1..=3]`    | X, Y, Z sizes                           |
//! |     48 | i16   | `dim[4]`        | Volume count (1)                        |
//! |     70 | i16   | `datatype`      | 2=u8, 4=i16, 8=i32, 16=f32, 64=f64      |
//! |     72 | i16   | `bitpix`        | Bits per voxel                          |
//! |     76 | f32   | `pixdim[0]`     | Number of dimensions                    |
//! |     80 | f32   | `pixdim[1..=3]` | X, Y, Z spacing (mm)                    |
//! |    108 | f32   | `vox_offset`    | Byte offset to data in `.img`           |
//! |    112 | f32   | `funused1`      | Intensity scale factor (0 or 1 = no-op) |
//! |    148 | u8×80 | `descrip`       | Provenance string                       |
//! |    253 | i16×5 | `originator`    | 1-based voxel of world 0 (x, y, z, 0, 0)|
//!
//! # Axis convention
//!
//! `pixdim[1..=3]` is file-axis `[sx, sy, sz]`, while RITK's `Spacing<3>` is
//! tensor-axis `[sz, sy, sx]`; the components are reversed in both directions.
//! `originator` holds the SPM 1-based voxel coordinate of world zero and is
//! turned into the world-space `Point<3>` `[ox, oy, oz]` of voxel 0 in SPM's
//! default frame (`crate::frame`): `-(originator - 1) * spacing` with the y
//! component negated, since file Y advances LPS `-y`. It is not reversed;
//! all zeros means unset.

use anyhow::{anyhow, Context, Result};
use consus_core::{read_integer, ByteOrder};
use ritk_codecs::{analyze_nifti1_layout as wire, SampleType};
use ritk_spatial::{Point, Spacing};
use std::fs::File;
use std::io::Read;
use std::mem::size_of;
use std::path::Path;

use crate::codec::{
    read_le, write_le, DT_DOUBLE, DT_FLOAT, DT_SIGNED_INT, DT_SIGNED_SHORT, DT_UNSIGNED_CHAR,
    EXTENTS, HDR_SIZE,
};
use crate::frame::FILE_AXIS_SIGN;

/// Byte offset of the `descrip` provenance string inside the header block.
pub(crate) const DESCRIP_OFFSET: usize = wire::DESCRIP;

/// Capacity of the `descrip` field in bytes.
pub(crate) const DESCRIP_LEN: usize = wire::DESCRIP_LEN;

/// Dimension offset within the shared fixed header.
const fn dim_offset(axis: usize) -> usize {
    wire::DIM + axis * wire::DIM_WIDTH
}

/// Pixel dimension offset within the shared fixed header.
const fn pixdim_offset(axis: usize) -> usize {
    wire::PIXDIM + axis * wire::PIXDIM_WIDTH
}

/// The stored voxel representation a header's `datatype` field declares.
///
/// Analyze 7.5 defines five scalar codes. Unsigned 16-bit, signed 8-bit,
/// unsigned 32-bit, and 64-bit integers have no code, so a series in one of
/// those representations is not representable rather than converted.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum AnalyzeDatatype {
    /// Code 2 — unsigned 8-bit.
    UnsignedChar,
    /// Code 4 — signed 16-bit.
    SignedShort,
    /// Code 8 — signed 32-bit.
    SignedInt,
    /// Code 16 — IEEE-754 single precision.
    Float,
    /// Code 64 — IEEE-754 double precision.
    Double,
}

impl AnalyzeDatatype {
    /// Maps a header `datatype` code, rejecting codes Analyze 7.5 does not define.
    pub(crate) fn parse(code: i16) -> Result<Self> {
        match code {
            DT_UNSIGNED_CHAR => Ok(Self::UnsignedChar),
            DT_SIGNED_SHORT => Ok(Self::SignedShort),
            DT_SIGNED_INT => Ok(Self::SignedInt),
            DT_FLOAT => Ok(Self::Float),
            DT_DOUBLE => Ok(Self::Double),
            other => Err(anyhow!(
                "Unsupported Analyze datatype {other}. Supported codes: 2 (u8), 4 (i16), 8 (i32), 16 (f32), 64 (f64)."
            )),
        }
    }

    /// Returns the header code this representation writes.
    pub(crate) const fn code(self) -> i16 {
        match self {
            Self::UnsignedChar => DT_UNSIGNED_CHAR,
            Self::SignedShort => DT_SIGNED_SHORT,
            Self::SignedInt => DT_SIGNED_INT,
            Self::Float => DT_FLOAT,
            Self::Double => DT_DOUBLE,
        }
    }

    /// Returns the bytes one voxel occupies in the `.img` payload.
    pub(crate) const fn width(self) -> usize {
        match self {
            Self::UnsignedChar => size_of::<u8>(),
            Self::SignedShort => size_of::<i16>(),
            Self::SignedInt => size_of::<i32>(),
            Self::Float => size_of::<f32>(),
            Self::Double => size_of::<f64>(),
        }
    }

    /// Returns the exact stored sample representation this code denotes.
    pub(crate) const fn sample_type(self) -> SampleType {
        match self {
            Self::UnsignedChar => SampleType::U8,
            Self::SignedShort => SampleType::I16,
            Self::SignedInt => SampleType::I32,
            Self::Float => SampleType::F32,
            Self::Double => SampleType::F64,
        }
    }

    /// Returns the header code for an exact stored representation, when one exists.
    pub(crate) const fn from_sample_type(sample_type: SampleType) -> Option<Self> {
        match sample_type {
            SampleType::U8 => Some(Self::UnsignedChar),
            SampleType::I16 => Some(Self::SignedShort),
            SampleType::I32 => Some(Self::SignedInt),
            SampleType::F32 => Some(Self::Float),
            SampleType::F64 => Some(Self::Double),
            _ => None,
        }
    }
}

/// A validated Analyze 7.5 header expressed in RITK's tensor-axis convention.
pub(crate) struct AnalyzeHeader {
    /// Depth, row, column shape in RITK's `[nz, ny, nx]` order.
    pub(crate) shape: [usize; 3],
    /// Stored voxel representation declared by `datatype`.
    pub(crate) datatype: AnalyzeDatatype,
    /// Per tensor axis spacing `[sz, sy, sx]`, reversed from file `[sx, sy, sz]`.
    pub(crate) spacing: Spacing<3>,
    /// World-space origin `[ox, oy, oz]`, reconstructed from `originator`.
    pub(crate) origin: Point<3>,
    /// `funused1` intensity scale, normalised so a stored zero means one.
    pub(crate) scale: f32,
    /// Byte offset of the payload inside the `.img` file.
    pub(crate) vox_offset: u64,
    /// `descrip` provenance string, trimmed of trailing NUL padding.
    pub(crate) description: Vec<u8>,
}

/// Reads and validates the 348-byte Analyze header stored at `hdr_path`.
///
/// The returned header carries no payload information beyond the geometry and
/// the datatype needed to size it; [`crate::reader::open_payload`] validates the
/// matching `.img` file against it.
///
/// # Errors
///
/// Returns an error when the header cannot be read, is not exactly 348 bytes,
/// identifies itself as paired NIfTI, is big-endian, declares a dimension
/// count, volume count, or datatype the format does not support, or carries a
/// non-finite spacing, scale, or offset.
pub(crate) fn parse(hdr_path: &Path) -> Result<AnalyzeHeader> {
    let mut hdr_file = File::open(hdr_path).context("Cannot open Analyze header")?;
    let header_len = hdr_file
        .metadata()
        .context("Cannot inspect Analyze header")?
        .len();
    let hdr_size = u64::try_from(HDR_SIZE).expect("Analyze header size fits u64");
    if header_len < hdr_size {
        return Err(anyhow!(
            "Invalid Analyze header length: expected {HDR_SIZE} bytes, found {header_len}"
        ));
    }
    let mut hdr = [0u8; HDR_SIZE];
    hdr_file
        .read_exact(&mut hdr)
        .with_context(|| "Cannot read 348-byte header".to_string())?;
    if hdr[4..12] == *b"ni2\0\r\n\x1a\n" && matches!(&hdr[..4], [28, 2, 0, 0] | [0, 0, 2, 28]) {
        return Err(anyhow!(
            "Unsupported paired NIfTI-2 header (ni2 magic); use ritk_nifti::read_nifti on the .hdr or .img member"
        ));
    }
    if hdr[wire::NIFTI_MAGIC..wire::LEN] == *b"ni1\0" {
        return Err(anyhow!(
            "Unsupported paired NIfTI-1 header (ni1 magic); use ritk_nifti::read_nifti on the .hdr or .img member"
        ));
    }
    if header_len != hdr_size {
        return Err(anyhow!(
            "Invalid Analyze header length: expected {HDR_SIZE} bytes, found {header_len}"
        ));
    }

    decode(&hdr)
}

/// Decode a fixed-size header after the transport has checked length and magic.
/// Stored conversion also uses this to check the header it intends to write.
pub(crate) fn decode(hdr: &[u8; HDR_SIZE]) -> Result<AnalyzeHeader> {
    // sizeof_hdr must be exactly 348. Identify the unsupported byte order so a
    // big-endian file is not reported as arbitrary header corruption.
    let sizeof_hdr = read_le::<i32>(hdr, wire::SIZEOF_HDR);
    let hdr_size_i32 = i32::try_from(HDR_SIZE).expect("Analyze header size fits i32");
    if sizeof_hdr != hdr_size_i32 {
        if read_integer::<i32>(hdr, ByteOrder::BigEndian) == Some(hdr_size_i32) {
            return Err(anyhow!(
                "Unsupported big-endian Analyze file; RITK currently accepts little-endian Analyze 7.5 only"
            ));
        }
        return Err(anyhow!(
            "Invalid Analyze file: sizeof_hdr={} (expected 348)",
            sizeof_hdr
        ));
    }

    let dimension_count = read_le::<i16>(hdr, wire::DIM);
    if !(3..=4).contains(&dimension_count) {
        return Err(anyhow!(
            "Unsupported Analyze dimension count {dimension_count}; the RITK reader accepts one 3-D volume"
        ));
    }
    let nx = positive_dimension(read_le::<i16>(hdr, dim_offset(1)), "nx")?;
    let ny = positive_dimension(read_le::<i16>(hdr, dim_offset(2)), "ny")?;
    let nz = positive_dimension(read_le::<i16>(hdr, dim_offset(3)), "nz")?;
    if dimension_count == 4 {
        let volume_count = read_le::<i16>(hdr, dim_offset(4));
        if volume_count != 1 {
            return Err(anyhow!(
                "Unsupported Analyze volume count {volume_count}; the RITK reader accepts exactly one 3-D volume"
            ));
        }
    }

    let datatype_code = read_le::<i16>(hdr, wire::DATATYPE);
    let datatype = AnalyzeDatatype::parse(datatype_code)?;
    let bytes_per_voxel = datatype.width();
    let bitpix = read_le::<i16>(hdr, wire::BITPIX);
    let expected_bitpix = i16::try_from(bytes_per_voxel * 8)
        .expect("invariant: supported Analyze voxel widths fit in i16 bits");
    if bitpix != expected_bitpix {
        return Err(anyhow!(
            "Analyze bitpix {bitpix} does not match datatype {datatype_code}; expected {expected_bitpix}"
        ));
    }

    let sx_raw = f64::from(finite_header_value(read_le::<f32>(hdr, pixdim_offset(1)), "pixdim[1]")?);
    let sy_raw = f64::from(finite_header_value(read_le::<f32>(hdr, pixdim_offset(2)), "pixdim[2]")?);
    let sz_raw = f64::from(finite_header_value(read_le::<f32>(hdr, pixdim_offset(3)), "pixdim[3]")?);
    // Fall back to unit spacing when the stored value is zero or negative.
    let sx = if sx_raw > 0.0 { sx_raw } else { 1.0 };
    let sy = if sy_raw > 0.0 { sy_raw } else { 1.0 };
    let sz = if sz_raw > 0.0 { sz_raw } else { 1.0 };

    let scale_raw = finite_header_value(read_le::<f32>(hdr, wire::SCALE), "funused1 scale")?;
    let scale = if scale_raw == 0.0 { 1.0_f32 } else { scale_raw };

    let vox_offset_raw = f64::from(finite_header_value(
        read_le::<f32>(hdr, wire::VOX_OFFSET),
        "vox_offset",
    )?);
    if vox_offset_raw < 0.0 || vox_offset_raw.fract() != 0.0 || vox_offset_raw > u64::MAX as f64 {
        return Err(anyhow!(
            "Unsupported Analyze vox_offset {vox_offset_raw}; expected a non-negative whole-byte offset"
        ));
    }
    let vox_offset = vox_offset_raw as u64;

    let originator = [253, 255, 257].map(|offset| read_le::<i16>(hdr, offset));
    let origin = origin_from_originator(originator, [sx, sy, sz]);

    Ok(AnalyzeHeader {
        shape: [nz, ny, nx],
        datatype,
        spacing: Spacing::new([sz, sy, sx]),
        origin,
        scale,
        vox_offset,
        description: descrip_bytes(hdr),
    })
}

/// Every value the Analyze 7.5 header encodes.
pub(crate) struct AnalyzeHeaderFields<'a> {
    /// Depth, row, column shape in RITK's `[nz, ny, nx]` order.
    pub(crate) shape: [usize; 3],
    /// Per tensor axis spacing `[sz, sy, sx]`.
    pub(crate) spacing: &'a Spacing<3>,
    /// World-space origin `[ox, oy, oz]`.
    pub(crate) origin: &'a Point<3>,
    /// Stored voxel representation to declare.
    pub(crate) datatype: AnalyzeDatatype,
    /// Intensity scale written to `funused1`; one means no scaling.
    pub(crate) scale: f32,
    /// Provenance string written to `descrip`, at most 80 ASCII bytes.
    pub(crate) description: &'a [u8],
}

/// Builds the 348-byte header for `fields`.
///
/// The complete logical input is validated before a byte is produced, so a
/// caller can treat a returned header as proof that the scale and the
/// description are representable. The origin is stored as the nearest
/// whole-voxel `originator` (see [`originator`]); the SPM `.mat` sidecar the
/// writers emit beside the header carries it exactly.
///
/// # Errors
///
/// Returns an error when a dimension is zero or exceeds `i16::MAX`, a spacing
/// or origin component is non-finite or unrepresentable as a positive `f32`,
/// the scale is non-finite or the format's no-scaling sentinel, or the
/// description is longer than the 80-byte `descrip` field.
pub(crate) fn encode(fields: &AnalyzeHeaderFields<'_>) -> Result<[u8; HDR_SIZE]> {
    let [nz, ny, nx] = fields.shape;
    for &(name, &val) in [("nx", &nx), ("ny", &ny), ("nz", &nz)].iter() {
        if val == 0 {
            anyhow::bail!("Analyze: dimension {name} must be positive");
        }
        if val > i16::MAX as usize {
            anyhow::bail!(
                "Analyze: dimension {name}={val} exceeds i16::MAX ({})",
                i16::MAX
            );
        }
    }

    // File-axis spacing [sx, sy, sz] is the reverse of core [sz, sy, sx].
    let (sx, sy, sz) = (fields.spacing[2], fields.spacing[1], fields.spacing[0]);
    let sx_header = header_spacing("x", sx)?;
    let sy_header = header_spacing("y", sy)?;
    let sz_header = header_spacing("z", sz)?;
    for (axis, value) in [
        ("x", fields.origin[0]),
        ("y", fields.origin[1]),
        ("z", fields.origin[2]),
    ] {
        if !value.is_finite() {
            anyhow::bail!("Analyze: origin[{axis}] must be finite, found {value}");
        }
    }
    if fields.description.len() > DESCRIP_LEN {
        anyhow::bail!(
            "Analyze: description is {} bytes; descrip holds at most {DESCRIP_LEN}",
            fields.description.len()
        );
    }
    let scale = header_scale(fields.scale)?;

    let mut hdr = [0u8; HDR_SIZE];
    let hdr_size_i32 = i32::try_from(HDR_SIZE).context("Analyze header size fits i32")?;
    write_le::<i32>(&mut hdr, wire::SIZEOF_HDR, hdr_size_i32); // sizeof_hdr
    write_le::<i32>(&mut hdr, wire::EXTENTS, EXTENTS); // extents
    hdr[wire::REGULAR] = b'r'; // regular

    write_le::<i16>(&mut hdr, wire::DIM, 4); // dim[0] = num dimensions
    write_le::<i16>(&mut hdr, dim_offset(1), nx as i16); // dim[1] = X
    write_le::<i16>(&mut hdr, dim_offset(2), ny as i16); // dim[2] = Y
    write_le::<i16>(&mut hdr, dim_offset(3), nz as i16); // dim[3] = Z
    write_le::<i16>(&mut hdr, dim_offset(4), 1); // dim[4] = time (1 volume)

    write_le::<i16>(&mut hdr, wire::DATATYPE, fields.datatype.code());
    write_le::<i16>(&mut hdr, wire::BITPIX, bitpix(fields.datatype));

    write_le::<f32>(&mut hdr, wire::PIXDIM, 4.0_f32); // pixdim[0] = number of dims
    write_le::<f32>(&mut hdr, pixdim_offset(1), sx_header); // pixdim[1] = sx
    write_le::<f32>(&mut hdr, pixdim_offset(2), sy_header); // pixdim[2] = sy
    write_le::<f32>(&mut hdr, pixdim_offset(3), sz_header); // pixdim[3] = sz
    write_le::<f32>(&mut hdr, pixdim_offset(4), 1.0_f32); // pixdim[4] = TR (unused)

    write_le::<f32>(&mut hdr, wire::VOX_OFFSET, 0.0_f32); // vox_offset
    write_le::<f32>(&mut hdr, wire::SCALE, scale); // funused1 = scale factor

    hdr[DESCRIP_OFFSET..DESCRIP_OFFSET + fields.description.len()]
        .copy_from_slice(fields.description);

    let [ox_vox, oy_vox, oz_vox] = originator(
        [fields.origin[0], fields.origin[1], fields.origin[2]],
        [sx_header, sy_header, sz_header].map(f64::from),
    );
    write_le::<i16>(&mut hdr, 253, ox_vox); // originator[0] = x voxel
    write_le::<i16>(&mut hdr, 255, oy_vox); // originator[1] = y voxel
    write_le::<i16>(&mut hdr, 257, oz_vox); // originator[2] = z voxel

    Ok(hdr)
}

/// Returns the `bitpix` value a datatype writes.
const fn bitpix(datatype: AnalyzeDatatype) -> i16 {
    (datatype.width() as i16) * 8
}

fn positive_dimension(raw: i16, name: &str) -> Result<usize> {
    usize::try_from(raw)
        .map_err(|_| anyhow!("Invalid Analyze dimension {name}={raw}; expected a positive value"))
        .and_then(|value| {
            if value == 0 {
                Err(anyhow!(
                    "Invalid Analyze dimension {name}=0; expected a positive value"
                ))
            } else {
                Ok(value)
            }
        })
}

fn finite_header_value(raw: f32, field: &str) -> Result<f32> {
    if raw.is_finite() {
        Ok(raw)
    } else {
        Err(anyhow!(
            "Invalid Analyze {field}: expected a finite value, found {raw}"
        ))
    }
}

/// Reads `descrip` as the writer's provenance string, dropping NUL padding.
fn descrip_bytes(hdr: &[u8; HDR_SIZE]) -> Vec<u8> {
    let field = &hdr[DESCRIP_OFFSET..DESCRIP_OFFSET + DESCRIP_LEN];
    let end = field
        .iter()
        .rposition(|byte| *byte != 0)
        .map_or(0, |last| last + 1);
    field[..end].to_vec()
}

fn header_spacing(axis: &str, spacing_mm: f64) -> Result<f32> {
    let encoded = spacing_mm as f32;
    if !encoded.is_finite() || encoded <= 0.0 {
        anyhow::bail!(
            "Analyze: spacing[{axis}]={spacing_mm} is not representable as a positive finite f32 header value"
        );
    }
    Ok(encoded)
}

/// Validates the `funused1` intensity scale.
///
/// A stored zero means "no scaling" on read, so a zero scale cannot round-trip;
/// a non-finite scale has no `f32` header form.
fn header_scale(scale: f32) -> Result<f32> {
    if !scale.is_finite() {
        anyhow::bail!("Analyze: scale {scale} must be finite");
    }
    if scale == 0.0 {
        anyhow::bail!("Analyze: scale 0 is the header's no-scaling sentinel and cannot round-trip");
    }
    Ok(scale)
}

/// World origin of voxel 0 from the SPM `originator` field.
///
/// SPM, FSL/MRIcron and nibabel's `Spm99AnalyzeHeader` store `originator` as
/// the **1-based** voxel coordinate of world `(0, 0, 0)`. nibabel's
/// `get_origin_affine` puts voxel 0 at RAS `-(originator - 1) * zooms` with
/// zooms `(-sx, sy, sz)`, which is LPS
/// `(-(o1 - 1)·sx, +(o2 - 1)·sy, -(o3 - 1)·sz)` (#1675). An all-zero field
/// means "unset" and yields a zero origin. No component is `-0.0`.
fn origin_from_originator(originator: [i16; 3], spacing: [f64; 3]) -> Point<3> {
    if originator == [0; 3] {
        return Point::new([0.0; 3]);
    }
    // `(1 - o) · step`, plus `+0.0` so a zero component is `+0.0` on every
    // axis, as the sidecar path gives it.
    Point::new(std::array::from_fn(|axis| {
        (1.0 - f64::from(originator[axis])) * spacing[axis] * FILE_AXIS_SIGN[axis] + 0.0
    }))
}

/// The SPM `originator` nearest a world-space `origin`: per file axis the
/// 1-based voxel coordinate of world zero, `round(-origin / step) + 1`, where
/// `step` is the axis's signed LPS step (`-sy` for file Y).
///
/// The field holds whole voxels, so an origin between voxels or beyond the
/// `i16` range is rounded or saturated here; the SPM `.mat` sidecar carries
/// the exact affine. All zeros reads as "unset", so when every axis rounds to
/// zero the axis whose world zero lies furthest from voxel 0 moves one voxel
/// toward it, the smallest change a header-only reader can see.
fn originator(origin: [f64; 3], spacing: [f64; 3]) -> [i16; 3] {
    let continuous: [f64; 3] =
        std::array::from_fn(|axis| -origin[axis] / (spacing[axis] * FILE_AXIS_SIGN[axis]));
    let mut voxel = continuous
        .map(|value| (value.round() + 1.0).clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i16);
    if voxel == [0; 3] {
        let axis = (0..3)
            .max_by(|&a, &b| {
                (continuous[a] + 1.0)
                    .abs()
                    .total_cmp(&(continuous[b] + 1.0).abs())
            })
            .expect("invariant: three axes");
        voxel[axis] = if continuous[axis] + 1.0 < 0.0 { -1 } else { 1 };
    }
    voxel
}
