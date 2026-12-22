#![forbid(unsafe_code)]
#![deny(missing_docs)]

use std::io::{ErrorKind, Read};

use crate::{TrkError, TrkHeader};

/// Magic bytes that identify a `.trk` file.
pub(crate) const TRK_MAGIC: &[u8; 6] = b"TRACK\0";

/// Size of the fixed header in bytes.
pub(crate) const TRK_HEADER_SIZE: usize = 1000;

/// Largest per-point scalar or per-streamline property count the format can name.
///
/// The header carries `scalar_name[10][20]` and `property_name[10][20]`: ten
/// null-terminated names of twenty bytes each. `n_scalars` and `n_properties`
/// index those tables, so any larger value describes names with nowhere to
/// live. The bound is structural, not a policy choice, and it also caps the
/// per-point stride (`3 + n_scalars`) that sizes the decode buffers.
pub(crate) const MAX_TRK_FIELD_COUNT: i16 = 10;

/// Largest point count accepted for one streamline.
///
/// A reader-side bound on the untrusted per-record count that sizes each decode
/// buffer; the writer enforces the same bound so it never emits a record this
/// crate cannot read back.
pub(crate) const MAX_TRK_POINTS: usize = 100_000;

pub(crate) fn parse_header<E: ByteOrder>(buf: &[u8; TRK_HEADER_SIZE]) -> TrkHeader {
    let dim = [
        read_i16::<E>(buf, 6),
        read_i16::<E>(buf, 8),
        read_i16::<E>(buf, 10),
    ];
    let voxel_size = [
        read_f32::<E>(buf, 12),
        read_f32::<E>(buf, 16),
        read_f32::<E>(buf, 20),
    ];
    let origin = [
        read_f32::<E>(buf, 24),
        read_f32::<E>(buf, 28),
        read_f32::<E>(buf, 32),
    ];
    let n_scalars = read_i16::<E>(buf, 36);
    let mut scalar_name = [0u8; 200];
    scalar_name.copy_from_slice(&buf[38..238]);
    let n_properties = read_i16::<E>(buf, 238);
    let mut property_name = [0u8; 200];
    property_name.copy_from_slice(&buf[240..440]);

    let mut vox_to_ras = [[0f32; 4]; 4];
    for (row, values) in vox_to_ras.iter_mut().enumerate() {
        for (col, value) in values.iter_mut().enumerate() {
            *value = read_f32::<E>(buf, 440 + (row * 4 + col) * 4);
        }
    }

    let mut voxel_order = [0u8; 4];
    voxel_order.copy_from_slice(&buf[948..952]);
    let image_orientation_patient = [
        read_f32::<E>(buf, 956),
        read_f32::<E>(buf, 960),
        read_f32::<E>(buf, 964),
        read_f32::<E>(buf, 968),
        read_f32::<E>(buf, 972),
        read_f32::<E>(buf, 976),
    ];
    let invert_x = buf[982];
    let invert_y = buf[983];
    let invert_z = buf[984];
    let swap_xy = buf[985];
    let swap_yz = buf[986];
    let swap_zx = buf[987];
    let n_count = read_i32::<E>(buf, 988);
    let version = read_i32::<E>(buf, 992);
    let hdr_size = read_i32::<E>(buf, 996);

    TrkHeader {
        dim,
        voxel_size,
        origin,
        n_scalars,
        scalar_name,
        n_properties,
        property_name,
        vox_to_ras,
        voxel_order,
        image_orientation_patient,
        invert_x,
        invert_y,
        invert_z,
        swap_xy,
        swap_yz,
        swap_zx,
        n_count,
        version,
        hdr_size,
    }
}

pub(crate) fn encode_header(header: &TrkHeader) -> Vec<u8> {
    let mut buf = vec![0u8; TRK_HEADER_SIZE];

    buf[..6].copy_from_slice(TRK_MAGIC);

    for (i, v) in header.dim.iter().enumerate() {
        buf[6 + i * 2..8 + i * 2].copy_from_slice(&v.to_le_bytes());
    }
    for (i, v) in header.voxel_size.iter().enumerate() {
        buf[12 + i * 4..16 + i * 4].copy_from_slice(&v.to_le_bytes());
    }
    for (i, v) in header.origin.iter().enumerate() {
        buf[24 + i * 4..28 + i * 4].copy_from_slice(&v.to_le_bytes());
    }
    buf[36..38].copy_from_slice(&header.n_scalars.to_le_bytes());
    buf[38..238].copy_from_slice(&header.scalar_name);
    buf[238..240].copy_from_slice(&header.n_properties.to_le_bytes());
    buf[240..440].copy_from_slice(&header.property_name);
    for row in 0..4 {
        for col in 0..4 {
            let off = 440 + (row * 4 + col) * 4;
            buf[off..off + 4].copy_from_slice(&header.vox_to_ras[row][col].to_le_bytes());
        }
    }
    buf[948..952].copy_from_slice(&header.voxel_order);
    for (i, v) in header.image_orientation_patient.iter().enumerate() {
        buf[956 + i * 4..960 + i * 4].copy_from_slice(&v.to_le_bytes());
    }
    buf[982] = header.invert_x;
    buf[983] = header.invert_y;
    buf[984] = header.invert_z;
    buf[985] = header.swap_xy;
    buf[986] = header.swap_yz;
    buf[987] = header.swap_zx;
    buf[988..992].copy_from_slice(&header.n_count.to_le_bytes());
    buf[992..996].copy_from_slice(&header.version.to_le_bytes());
    buf[996..1000].copy_from_slice(&header.hdr_size.to_le_bytes());

    buf
}

pub(crate) fn read_exact(
    reader: &mut impl Read,
    buf: &mut [u8],
    offset: &mut usize,
) -> Result<(), TrkError> {
    reader
        .read_exact(buf)
        .map_err(|_| TrkError::UnexpectedEof { offset: *offset })?;
    *offset += buf.len();
    Ok(())
}

/// Fill `buf` from `reader`, or report a clean end of input.
///
/// Returns `Ok(false)` when the input ends before the first byte of `buf` —
/// the record boundary at which a file with an unstored streamline count
/// (`n_count == 0`) legitimately stops — and `Ok(true)` once `buf` is full.
/// Input that ends part-way through `buf` is a truncated record and fails
/// with [`TrkError::UnexpectedEof`] at the offset where `buf` began, the same
/// offset [`read_exact`] reports.
pub(crate) fn read_exact_or_end(
    reader: &mut impl Read,
    buf: &mut [u8],
    offset: &mut usize,
) -> Result<bool, TrkError> {
    let mut filled = 0;
    while filled < buf.len() {
        match reader.read(&mut buf[filled..]) {
            Ok(0) if filled == 0 => return Ok(false),
            Ok(0) => return Err(TrkError::UnexpectedEof { offset: *offset }),
            Ok(n) => filled += n,
            Err(error) if error.kind() == ErrorKind::Interrupted => {}
            Err(_) => return Err(TrkError::UnexpectedEof { offset: *offset }),
        }
    }
    *offset += buf.len();
    Ok(true)
}

/// The byte order a `.trk` file's header and records are stored in.
///
/// TrackVis has no byte-order flag: `hdr_size` is always 1000, so the order in
/// which it decodes to 1000 is the order of the whole file. Big-endian files
/// come from TrackVis and Diffusion Toolkit on big-endian hosts (PowerPC Macs,
/// SGI); nibabel reads them the same way.
///
/// The order is a type rather than a runtime flag so that the header and
/// record decoders are monomorphized once per order: the per-value byte swap
/// is resolved at compile time and the decode loops carry no branch on it.
pub(crate) trait ByteOrder {
    /// Rearrange one stored field's bytes into little-endian order.
    fn to_little_endian<const N: usize>(bytes: [u8; N]) -> [u8; N];
}

/// Little-endian storage, the order this crate writes.
pub(crate) enum LittleEndian {}

impl ByteOrder for LittleEndian {
    #[inline]
    fn to_little_endian<const N: usize>(bytes: [u8; N]) -> [u8; N] {
        bytes
    }
}

/// Big-endian storage: every multi-byte field is byte-swapped.
pub(crate) enum BigEndian {}

impl ByteOrder for BigEndian {
    #[inline]
    fn to_little_endian<const N: usize>(mut bytes: [u8; N]) -> [u8; N] {
        bytes.reverse();
        bytes
    }
}

/// The byte order a file declares through its `hdr_size` field.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StoredOrder {
    /// `hdr_size` reads as 1000 little-endian.
    Little,
    /// `hdr_size` reads as 1000 only when byte-swapped.
    Big,
}

/// Determine the byte order from the `hdr_size` field at offset 996.
///
/// # Errors
///
/// [`TrkError::InvalidHeaderSize`] when the field is 1000 in neither order;
/// the reported value is its little-endian reading.
pub(crate) fn detect_byte_order(buf: &[u8; TRK_HEADER_SIZE]) -> Result<StoredOrder, TrkError> {
    let stored: [u8; 4] = buf[996..1000].try_into().expect("fixed-width byte field");
    let expected = TRK_HEADER_SIZE as i32;
    if i32::from_le_bytes(stored) == expected {
        Ok(StoredOrder::Little)
    } else if i32::from_be_bytes(stored) == expected {
        Ok(StoredOrder::Big)
    } else {
        Err(TrkError::InvalidHeaderSize {
            value: i32::from_le_bytes(stored),
        })
    }
}

/// Generate a decoder for one fixed-width numeric field stored in order `E`.
macro_rules! field_decoder {
    ($(#[$doc:meta] $name:ident -> $ty:ty;)+) => {$(
        #[$doc]
        #[inline]
        pub(crate) fn $name<E: ByteOrder>(buf: &[u8], pos: usize) -> $ty {
            const WIDTH: usize = std::mem::size_of::<$ty>();
            let bytes: [u8; WIDTH] = buf[pos..pos + WIDTH]
                .try_into()
                .expect("fixed-width byte field");
            <$ty>::from_le_bytes(E::to_little_endian(bytes))
        }
    )+};
}

field_decoder! {
    /// Decode the `i16` stored at `buf[pos..pos + 2]`.
    read_i16 -> i16;
    /// Decode the `i32` stored at `buf[pos..pos + 4]`.
    read_i32 -> i32;
    /// Decode the `f32` stored at `buf[pos..pos + 4]`.
    read_f32 -> f32;
}

/// The `4×4` identity, the affine of a file that records none.
pub(crate) const IDENTITY_AFFINE: [[f32; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

/// The voxel-to-RAS affine a header actually specifies.
///
/// `vox_to_ras` was added in TrackVis version 2, so a version-1 file holds no
/// matrix: those bytes were reserved and may hold anything. The specification
/// also states that `vox_to_ras[3][3] == 0` means the matrix was not recorded.
/// Both cases are read with the identity, as nibabel does (it zeroes the matrix
/// of every version-1 header). Every other matrix is taken as recorded. The
/// reader and the writer both resolve the header through this one function, so
/// they agree on what an unrecorded matrix means.
pub(crate) fn recorded_vox_to_ras(header: &TrkHeader) -> [[f32; 4]; 4] {
    if header.version == 1 || header.vox_to_ras[3][3] == 0.0 {
        IDENTITY_AFFINE
    } else {
        header.vox_to_ras
    }
}

/// Compute the inverse of a `4×4` affine stored in row-major order.
///
/// Only the upper-left `3×3` and the translation column `3` are inverted;
/// the bottom row `[0, 0, 0, 1]` is assumed and preserved.
///
/// Returns `None` when any of those twelve entries is non-finite or the linear
/// part is singular: such a matrix cannot map voxel indices to distinct RAS
/// positions, and there is no inverse to store RAS points with.
pub(crate) fn invert_affine(affine: &[[f32; 4]; 4]) -> Option<[[f32; 4]; 4]> {
    if affine[..3].iter().flatten().any(|v| !v.is_finite()) {
        return None;
    }
    let r: [[f64; 3]; 3] =
        std::array::from_fn(|row| std::array::from_fn(|col| f64::from(affine[row][col])));
    let t: [f64; 3] = std::array::from_fn(|row| f64::from(affine[row][3]));

    let det = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
        - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
        + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);

    if !det.is_finite() || det.abs() < 1e-30 {
        return None;
    }

    let inv_det = 1.0 / det;
    let inv_r = [
        [
            (r[1][1] * r[2][2] - r[1][2] * r[2][1]) * inv_det,
            (r[0][2] * r[2][1] - r[0][1] * r[2][2]) * inv_det,
            (r[0][1] * r[1][2] - r[0][2] * r[1][1]) * inv_det,
        ],
        [
            (r[1][2] * r[2][0] - r[1][0] * r[2][2]) * inv_det,
            (r[0][0] * r[2][2] - r[0][2] * r[2][0]) * inv_det,
            (r[0][2] * r[1][0] - r[0][0] * r[1][2]) * inv_det,
        ],
        [
            (r[1][0] * r[2][1] - r[1][1] * r[2][0]) * inv_det,
            (r[0][1] * r[2][0] - r[0][0] * r[2][1]) * inv_det,
            (r[0][0] * r[1][1] - r[0][1] * r[1][0]) * inv_det,
        ],
    ];

    let mut inverse = IDENTITY_AFFINE;
    for (row, out) in inverse[..3].iter_mut().enumerate() {
        for col in 0..3 {
            out[col] = inv_r[row][col] as f32;
        }
        out[3] = -(inv_r[row][0] * t[0] + inv_r[row][1] * t[1] + inv_r[row][2] * t[2]) as f32;
    }
    Some(inverse)
}
