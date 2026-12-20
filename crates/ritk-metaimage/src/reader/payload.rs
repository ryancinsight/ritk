//! Payload decoding for the MetaImage reader: binary (raw or zlib-inflated)
//! and ASCII (`BinaryData = False`) voxel data.

use crate::error::MetaImageError;
use ritk_codecs::{decode_bytes_to_f32, ByteOrder};
use std::io::Read;

/// Shape of a binary payload: element layout plus the counts `DimSize` implies.
pub(super) struct BinarySpec {
    pub(super) elem_size: usize,
    pub(super) signed: bool,
    pub(super) is_float: bool,
    pub(super) total_voxels: usize,
    pub(super) expected_payload_bytes: usize,
}

/// Inflate a binary payload when `compressed`, check its length against
/// `DimSize` and decode it to `f32` in `byte_order`.
pub(super) fn decode_binary_payload(
    payload: Vec<u8>,
    compressed: bool,
    byte_order: ByteOrder,
    spec: BinarySpec,
    element_type: String,
) -> Result<Vec<f32>, MetaImageError> {
    let BinarySpec {
        elem_size,
        signed,
        is_float,
        total_voxels,
        expected_payload_bytes,
    } = spec;
    let raw_bytes: Vec<u8> = if compressed {
        // `read_to_end` grows the buffer to the true inflated size; `take`
        // stops it one byte past the header-declared size, which the length
        // check below reports as a mismatch.
        let output_limit = u64::try_from(expected_payload_bytes)
            .unwrap_or(u64::MAX)
            .saturating_add(1);
        let mut out = Vec::new();
        flate2::read::ZlibDecoder::new(&payload[..])
            .take(output_limit)
            .read_to_end(&mut out)
            .map_err(|source| MetaImageError::Inflate { source })?;
        out
    } else {
        payload
    };
    if raw_bytes.len() != expected_payload_bytes {
        return Err(MetaImageError::PayloadLengthMismatch {
            expected: expected_payload_bytes,
            actual: raw_bytes.len(),
            voxels: total_voxels,
            elem_size,
            element_type,
        });
    }
    decode_bytes_to_f32(
        &raw_bytes,
        elem_size,
        signed,
        is_float,
        byte_order,
        total_voxels,
        &element_type,
    )
    .map_err(|source| MetaImageError::Decode { source })
}

/// How one ASCII token converts to an `f32` sample for the element type.
#[derive(Clone, Copy)]
pub(super) enum AsciiSample {
    /// An integral value within `[min, max]`, both exact in `f64`.
    Integer { min: f64, max: f64 },
    /// `MET_FLOAT`: parsed straight to `f32`, so it rounds once.
    Float32,
    /// `MET_DOUBLE`: parsed to `f64`, then narrowed like the binary path.
    Float64,
}

impl AsciiSample {
    pub(super) fn new(elem_size: usize, signed: bool, is_float: bool) -> Self {
        if is_float {
            return if elem_size == 4 {
                Self::Float32
            } else {
                Self::Float64
            };
        }
        // `element_type_spec` yields integer widths of 1, 2 or 4 bytes, whose
        // bounds are exact in `f64`.
        let bits = 8 * elem_size as u32;
        let (min, max) = if signed {
            (-(1_i128 << (bits - 1)), (1_i128 << (bits - 1)) - 1)
        } else {
            (0, (1_i128 << bits) - 1)
        };
        Self::Integer {
            min: min as f64,
            max: max as f64,
        }
    }

    /// MetaIO reads each value as a `double` (`>>`) and casts it to the
    /// element type; a value the cast cannot hold exactly is rejected here
    /// rather than truncated or wrapped.
    fn parse(self, token: &str) -> Option<f32> {
        match self {
            Self::Float32 => token.parse::<f32>().ok(),
            Self::Float64 => token.parse::<f64>().ok().map(|v| v as f32),
            Self::Integer { min, max } => token
                .parse::<f64>()
                .ok()
                .filter(|v| v.fract() == 0.0 && (min..=max).contains(v))
                .map(|v| v as f32),
        }
    }
}

/// C `isspace` in the "C" locale, which separates MetaIO ASCII values.
const fn is_c_whitespace(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c)
}

/// Decode `BinaryData = False` voxel text: exactly `expected` whitespace-separated
/// values, each converted by `sample`.
pub(super) fn decode_ascii_payload(
    payload: &[u8],
    sample: AsciiSample,
    expected: usize,
    element_type: &str,
) -> Result<Vec<f32>, MetaImageError> {
    let mut tokens = payload
        .split(|&byte| is_c_whitespace(byte))
        .filter(|token| !token.is_empty());
    // Every value takes at least one byte and one separator, so the payload
    // bounds the allocation even when `DimSize` is hostile.
    let mut data = Vec::with_capacity(expected.min(payload.len() / 2 + 1));
    for index in 0..expected {
        let Some(token) = tokens.next() else {
            return Err(MetaImageError::AsciiSampleCount {
                expected,
                actual: index,
            });
        };
        let value = std::str::from_utf8(token)
            .ok()
            .and_then(|text| sample.parse(text))
            .ok_or_else(|| MetaImageError::InvalidAsciiSample {
                index,
                token: String::from_utf8_lossy(token).into_owned(),
                element_type: element_type.to_owned(),
            })?;
        data.push(value);
    }
    let surplus = tokens.count();
    if surplus > 0 {
        return Err(MetaImageError::AsciiSampleCount {
            expected,
            actual: expected + surplus,
        });
    }
    Ok(data)
}
