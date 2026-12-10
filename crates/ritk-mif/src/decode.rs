//! Byte decoding for MRtrix `.mif` binary payloads.

use crate::MifError;

/// Decode raw bytes into `f32` values.
///
/// `elem_size`, `signed` and `float` come from the `datatype` key, so
/// `UInt16`, `Int32` and `UInt32` are decoded as integers (not as `Int16` or
/// float bit patterns). `is_big_endian` selects the byte order.
pub(crate) fn decode_bytes(
    raw: &[u8],
    elem_size: usize,
    signed: bool,
    float: bool,
    expected_count: usize,
    is_big_endian: bool,
) -> Result<Vec<f32>, MifError> {
    let expected_bytes =
        expected_count
            .checked_mul(elem_size)
            .ok_or(MifError::ByteCountOverflow {
                count: expected_count,
                elem_size,
            })?;
    if raw.len() != expected_bytes {
        return Err(MifError::PayloadSizeMismatch {
            expected_count,
            expected_bytes,
            actual: raw.len(),
        });
    }

    macro_rules! conv {
        ($t:ty) => {
            raw.chunks_exact(std::mem::size_of::<$t>())
                .map(|chunk| {
                    let arr = chunk.try_into().expect("fixed-width byte field");
                    let v = if is_big_endian {
                        <$t>::from_be_bytes(arr)
                    } else {
                        <$t>::from_le_bytes(arr)
                    };
                    v as f32
                })
                .collect()
        };
    }

    Ok(match (elem_size, float, signed) {
        (1, false, true) => conv!(i8),
        (1, false, false) => conv!(u8),
        (2, false, true) => conv!(i16),
        (2, false, false) => conv!(u16),
        (4, false, true) => conv!(i32),
        (4, false, false) => conv!(u32),
        (4, true, _) => conv!(f32),
        (8, false, true) => conv!(i64),
        (8, false, false) => conv!(u64),
        (8, true, _) => conv!(f64),
        _ => return Err(MifError::UnsupportedElementSize { elem_size }),
    })
}
