//! Shared byte-decoding and whitespace-parse helpers.
//!
//! Single source of truth for the low-level format-agnostic primitives that
//! were previously duplicated across [`ritk-metaimage`], [`ritk-nrrd`],
//! [`ritk-vtk`], and [`ritk-minc`]:
//!
//! - [`ByteOrder`] — multi-byte element byte-order discriminant.
//! - [`parse_metaio_bool`] — MetaIO's first-character boolean header rule.
//! - [`decode_bytes_to_f32`] — convert a raw byte buffer to `Vec<f32>` given
//!   element size, signedness, and float-or-integer flavour. Used by every
//!   format reader that targets RITK's `f32` tensor contract.
//! - [`require_bytes`] — bounds check for the above.
//! - [`parse_floats`] — whitespace-separated list of `FromStr`-parseable
//!   scalars with length validation. Used for header / metadata parsing.
//! - [`parse_usize_vec`] — `parse_floats` specialised to `usize`.
//!
//! [`ritk-metaimage`]: https://docs.rs/ritk-metaimage
//! [`ritk-nrrd`]: https://docs.rs/ritk-nrrd
//! [`ritk-vtk`]: https://docs.rs/ritk-vtk
//! [`ritk-minc`]: https://docs.rs/ritk-minc

use anyhow::{anyhow, Context, Result};
use thiserror::Error;

/// Byte order for multi-byte element data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ByteOrder {
    /// Most-significant byte first (big-endian).
    MostSignificantByteFirst,
    /// Least-significant byte first (little-endian).
    LeastSignificantByteFirst,
}

impl ByteOrder {
    /// Parse a MetaImage `BinaryDataByteOrderMSB` / `ElementByteOrderMSB`
    /// value: true per [`parse_metaio_bool`] is big-endian, anything else
    /// little-endian. NRRD markers go through [`ByteOrder::from_nrrd`].
    pub fn from_metaimage_msb(value: &str) -> Self {
        if parse_metaio_bool(value) {
            Self::MostSignificantByteFirst
        } else {
            Self::LeastSignificantByteFirst
        }
    }

    /// Parse the NRRD `endian` marker. Missing markers are handled by the
    /// format reader; an explicit value must be `big` or `little`.
    ///
    /// # Errors
    ///
    /// Returns [`NrrdByteOrderError`] when the explicit marker is unknown.
    pub fn from_nrrd(value: &str) -> Result<Self, NrrdByteOrderError> {
        if value.trim().eq_ignore_ascii_case("big") {
            Ok(Self::MostSignificantByteFirst)
        } else if value.trim().eq_ignore_ascii_case("little") {
            Ok(Self::LeastSignificantByteFirst)
        } else {
            Err(NrrdByteOrderError::InvalidMarker {
                value: value.to_owned(),
            })
        }
    }
}

/// Parse a MetaIO boolean header value (`BinaryData`, `CompressedData`,
/// `ElementByteOrderMSB`, `BinaryDataByteOrderMSB`, ...).
///
/// MetaIO (`metaObject.cxx` `M_Read`) looks only at the first character of
/// the value after the separator's whitespace: `T`, `t` or `1` is true and
/// anything else, including an empty value, is false. So `True`, `true`,
/// `T` and `1` are true; `False`, `F`, `0`, `yes` and `` are false.
///
/// ```
/// use ritk_codecs::parse_metaio_bool;
///
/// assert!(parse_metaio_bool("True") && parse_metaio_bool("1") && parse_metaio_bool("t"));
/// assert!(!parse_metaio_bool("False") && !parse_metaio_bool("0") && !parse_metaio_bool(""));
/// ```
pub fn parse_metaio_bool(value: &str) -> bool {
    matches!(
        value.trim_start().as_bytes().first(),
        Some(b'T' | b't' | b'1')
    )
}

/// An explicit NRRD byte-order marker is not recognized.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum NrrdByteOrderError {
    /// The NRRD `endian` field is neither `big` nor `little`.
    #[error("invalid NRRD endian marker {value:?}; expected 'big' or 'little'")]
    InvalidMarker {
        /// The original marker from the NRRD header.
        value: String,
    },
}

/// Verify that a buffer has at least `count * elem_size` bytes available.
///
/// Returns a context-bearing error otherwise; the type name is included in
/// the message for easier debugging.
pub fn require_bytes(have: usize, count: usize, elem_size: usize, type_name: &str) -> Result<()> {
    let need = count * elem_size;
    if have < need {
        Err(anyhow!(
            "Insufficient data for type '{}': need {} bytes, got {}",
            type_name,
            need,
            have
        ))
    } else {
        Ok(())
    }
}

/// Decode a raw byte buffer into `Vec<f32>`.
///
/// Generic over the (element size, signedness, float-or-integer) triple so
/// format readers can translate their type-name strings into a single
/// parameter pack. Exactly `count` values are produced; surplus bytes are
/// ignored.
///
/// # Errors
/// - Buffer is shorter than `count * elem_size` (delegated to
///   [`require_bytes`])
/// - `is_float` is true but `elem_size` is not 4 or 8
/// - `is_float` is false but `elem_size` is not 1, 2, 4, or 8
pub fn decode_bytes_to_f32(
    bytes: &[u8],
    elem_size: usize,
    signed: bool,
    is_float: bool,
    byte_order: ByteOrder,
    count: usize,
    type_name: &str,
) -> Result<Vec<f32>> {
    require_bytes(bytes.len(), count, elem_size, type_name)?;
    let be = byte_order == ByteOrder::MostSignificantByteFirst;

    if is_float {
        match elem_size {
            4 => Ok(bytes
                .chunks_exact(4)
                .take(count)
                .map(|c| {
                    let b = [c[0], c[1], c[2], c[3]];
                    if be {
                        f32::from_be_bytes(b)
                    } else {
                        f32::from_le_bytes(b)
                    }
                })
                .collect()),
            8 => Ok(bytes
                .chunks_exact(8)
                .take(count)
                .map(|c| {
                    let b = [c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]];
                    let v = if be {
                        f64::from_be_bytes(b)
                    } else {
                        f64::from_le_bytes(b)
                    };
                    v as f32
                })
                .collect()),
            other => Err(anyhow!(
                "Unsupported float element size {} for type '{}'",
                other,
                type_name
            )),
        }
    } else {
        // Integer path
        Ok(match (elem_size, signed) {
            (1, false) => bytes[..count].iter().map(|&b| b as f32).collect(),
            (1, true) => bytes[..count].iter().map(|&b| (b as i8) as f32).collect(),
            (2, true) => bytes
                .chunks_exact(2)
                .take(count)
                .map(|c| {
                    let b = [c[0], c[1]];
                    let v = if be {
                        i16::from_be_bytes(b)
                    } else {
                        i16::from_le_bytes(b)
                    };
                    v as f32
                })
                .collect(),
            (2, false) => bytes
                .chunks_exact(2)
                .take(count)
                .map(|c| {
                    let b = [c[0], c[1]];
                    let v = if be {
                        u16::from_be_bytes(b)
                    } else {
                        u16::from_le_bytes(b)
                    };
                    v as f32
                })
                .collect(),
            (4, true) => bytes
                .chunks_exact(4)
                .take(count)
                .map(|c| {
                    let b = [c[0], c[1], c[2], c[3]];
                    let v = if be {
                        i32::from_be_bytes(b)
                    } else {
                        i32::from_le_bytes(b)
                    };
                    v as f32
                })
                .collect(),
            (4, false) => bytes
                .chunks_exact(4)
                .take(count)
                .map(|c| {
                    let b = [c[0], c[1], c[2], c[3]];
                    let v = if be {
                        u32::from_be_bytes(b)
                    } else {
                        u32::from_le_bytes(b)
                    };
                    v as f32
                })
                .collect(),
            (8, true) => bytes
                .chunks_exact(8)
                .take(count)
                .map(|c| {
                    let b = [c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]];
                    let v = if be {
                        i64::from_be_bytes(b)
                    } else {
                        i64::from_le_bytes(b)
                    };
                    v as f32
                })
                .collect(),
            (8, false) => bytes
                .chunks_exact(8)
                .take(count)
                .map(|c| {
                    let b = [c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]];
                    let v = if be {
                        u64::from_be_bytes(b)
                    } else {
                        u64::from_le_bytes(b)
                    };
                    v as f32
                })
                .collect(),
            (other, _) => {
                return Err(anyhow!(
                    "Unsupported integer element size {} for type '{}'",
                    other,
                    type_name
                ));
            }
        })
    }
}

/// Parse a whitespace-separated list of exactly `expected` values of `T`.
///
/// Generic over `T: FromStr`; the error is annotated with the field name and
/// the offending token for easier debugging. Surplus or deficit tokens both
/// return an error.
pub fn parse_floats<T>(s: &str, field: &str, expected: usize) -> Result<Vec<T>>
where
    T: std::str::FromStr,
    <T as std::str::FromStr>::Err: std::error::Error + Send + Sync + 'static,
{
    let vals: Vec<T> = s
        .split_whitespace()
        .map(|t| {
            t.parse::<T>()
                .with_context(|| format!("Invalid value in '{}': '{}'", field, t))
        })
        .collect::<Result<Vec<_>>>()?;

    if vals.len() != expected {
        return Err(anyhow!(
            "'{}' must have {} components, got {}",
            field,
            expected,
            vals.len()
        ));
    }
    Ok(vals)
}

/// `parse_floats` specialised to `usize` — common case in header parsers
/// (dimension sizes, component counts). Saves the per-call-site turbofish.
pub fn parse_usize_vec(s: &str, field: &str, expected: usize) -> Result<Vec<usize>> {
    parse_floats(s, field, expected)
}

/// `parse_floats` specialised to `f64` — common case in header parsers
/// (spacings, origins, transform-matrix entries). Saves the per-call-site
/// turbofish.
pub fn parse_f64_vec(s: &str, field: &str, expected: usize) -> Result<Vec<f64>> {
    parse_floats(s, field, expected)
}

#[cfg(test)]
#[path = "tests_byte_decode.rs"]
mod tests;

#[cfg(test)]
#[path = "tests_byte_decode_int.rs"]
mod tests_int;
