//! Level 5 MAT-file reader: tagged data elements after a 128-byte header.

use consus_core::{read_integer, ByteOrder};

use super::{element_count, latin1, scalar, slice, MatArray, MatFileError};

mod compressed;

/// Bytes in the Level 5 file header.
const HEADER_LEN: usize = 128;
/// `miMATRIX`: an array with its flags, dimensions, name and data.
const MI_MATRIX: u32 = 14;
/// `miCOMPRESSED`: a zlib stream holding further elements (MATLAB v7).
const MI_COMPRESSED: u32 = 15;
/// `mxDOUBLE_CLASS` through `mxUINT64_CLASS`: the numeric array classes.
const NUMERIC_CLASSES: std::ops::RangeInclusive<u32> = 6..=15;
/// Array flag bits for complex and logical arrays.
const FLAG_COMPLEX: u32 = 0x0800;
const FLAG_LOGICAL: u32 = 0x0200;

/// One tagged element: its type, payload, and the offset after it.
struct Element<'a> {
    data_type: u32,
    data: &'a [u8],
    offset: usize,
    next: usize,
}

/// Reads the numeric variables of a Level 5 file.
pub(super) fn read(bytes: &[u8]) -> Result<Vec<MatArray>, MatFileError> {
    read_with_inflate_limit(bytes, compressed::INFLATE_LIMIT)
}

/// [`read`] with at most `inflate_limit` bytes inflated from the file's
/// compressed elements together.
fn read_with_inflate_limit(
    bytes: &[u8],
    inflate_limit: usize,
) -> Result<Vec<MatArray>, MatFileError> {
    let header = slice(bytes, 0, HEADER_LEN, "Level 5 file header")?;
    let order = match &header[126..] {
        b"IM" => ByteOrder::LittleEndian,
        b"MI" => ByteOrder::BigEndian,
        _ => {
            return Err(MatFileError::Malformed {
                offset: 126,
                reason: "the endian indicator is neither IM nor MI".to_owned(),
            })
        }
    };
    let version: u16 = read_integer(&header[124..], order).expect("invariant: two version bytes");
    if version != 0x0100 {
        return Err(MatFileError::Unsupported {
            offset: 124,
            reason: format!(
                "version {version:#06x}; only Level 5 (0x0100, MATLAB v5 to v7) is read, \
                 not a MATLAB v7.3 HDF5 container; save with -v7 or -v6"
            ),
        });
    }

    let mut arrays = Vec::new();
    let mut budget = inflate_limit;
    let mut offset = HEADER_LEN;
    while offset < bytes.len() {
        let element = next_element(bytes, offset, order)?;
        match element.data_type {
            MI_MATRIX => arrays.extend(read_matrix(element.data, element.offset, order)?),
            MI_COMPRESSED => {
                arrays.extend(compressed::read(element.data, offset, order, &mut budget)?);
                // MATLAB does not pad compressed data, and scipy steps over
                // exactly the declared bytes.
                offset = element.offset + element.data.len();
                continue;
            }
            _ => {}
        }
        offset = element.next;
    }
    Ok(arrays)
}

/// Reads the tagged element at `offset` of `bytes`.
///
/// A tag whose upper 16 bits are non-zero is the small element format: type
/// and byte count share the first four bytes and up to four data bytes follow.
/// A regular element's data is padded to a multiple of eight bytes; padding
/// missing at the very end of the input is tolerated.
fn next_element(
    bytes: &[u8],
    offset: usize,
    order: ByteOrder,
) -> Result<Element<'_>, MatFileError> {
    let tag = slice(bytes, offset, 8, "Level 5 element tag")?;
    let first: u32 = read_integer(tag, order).expect("invariant: eight tag bytes");
    if first >> 16 != 0 {
        let len = (first >> 16) as usize;
        if len > 4 {
            return Err(MatFileError::Malformed {
                offset,
                reason: format!("a small element declares {len} bytes; at most 4 fit"),
            });
        }
        return Ok(Element {
            data_type: first & 0xFFFF,
            data: &tag[4..4 + len],
            offset: offset + 4,
            next: offset + 8,
        });
    }
    let declared: u32 = read_integer(&tag[4..], order).expect("invariant: eight tag bytes");
    let len = declared as usize;
    let data = slice(bytes, offset + 8, len, "Level 5 element data")?;
    let padded = len.div_ceil(8) * 8;
    Ok(Element {
        data_type: first,
        data,
        offset: offset + 8,
        next: (offset + 8).saturating_add(padded).min(bytes.len()),
    })
}

/// Reads an `miMATRIX` payload when it is a real, non-logical numeric array.
fn read_matrix(
    data: &[u8],
    base: usize,
    order: ByteOrder,
) -> Result<Option<MatArray>, MatFileError> {
    if data.is_empty() {
        // An empty miMATRIX is MATLAB's placeholder for an empty array.
        return Ok(None);
    }
    let mut cursor = 0;
    let malformed = |offset: usize, reason: String| MatFileError::Malformed {
        offset: base + offset,
        reason,
    };

    let flags = sub_element(data, &mut cursor, base, order, "array flags")?;
    if flags.data_type != 6 || flags.data.len() != 8 {
        return Err(malformed(
            flags.offset,
            "array flags are not two miUINT32".to_owned(),
        ));
    }
    let flag_word: u32 = read_integer(flags.data, order).expect("invariant: eight flag bytes");
    let class = flag_word & 0xFF;
    if !NUMERIC_CLASSES.contains(&class) || flag_word & (FLAG_COMPLEX | FLAG_LOGICAL) != 0 {
        return Ok(None);
    }

    let dims_element = sub_element(data, &mut cursor, base, order, "dimensions array")?;
    if dims_element.data_type != 5
        || dims_element.data.len() % 4 != 0
        || dims_element.data.len() < 8
    {
        return Err(malformed(
            dims_element.offset,
            "dimensions are not two or more miINT32".to_owned(),
        ));
    }
    let dims = dims_element
        .data
        .chunks_exact(4)
        .map(|chunk| usize::try_from(scalar::<i32>(chunk, order)))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| malformed(dims_element.offset, "a dimension is negative".to_owned()))?;

    let name_element = sub_element(data, &mut cursor, base, order, "array name")?;
    if name_element.data_type != 1 {
        return Err(malformed(
            name_element.offset,
            "the array name is not miINT8".to_owned(),
        ));
    }
    let name = latin1(name_element.data);

    let real = sub_element(data, &mut cursor, base, order, "real part")?;
    let element = NumericElement::from_type(real.data_type).ok_or_else(|| {
        malformed(
            real.offset,
            format!("data type {} is not numeric", real.data_type),
        )
    })?;
    let count = element_count(&dims).ok_or_else(|| {
        malformed(
            dims_element.offset,
            "the element count overflows".to_owned(),
        )
    })?;
    if real.data.len() != count.saturating_mul(element.width()) {
        return Err(malformed(
            real.offset,
            format!(
                "{} data bytes do not hold {count} elements of {} bytes",
                real.data.len(),
                element.width()
            ),
        ));
    }
    let values = real
        .data
        .chunks_exact(element.width())
        .map(|chunk| element.decode(chunk, order))
        .collect();
    Ok(MatArray::from_parts(name, dims, values))
}

/// Reads the next sub-element of an `miMATRIX` payload at `*cursor`.
fn sub_element<'a>(
    data: &'a [u8],
    cursor: &mut usize,
    base: usize,
    order: ByteOrder,
    what: &'static str,
) -> Result<Element<'a>, MatFileError> {
    if *cursor >= data.len() {
        return Err(super::truncated(what, base + *cursor, 8));
    }
    let element = next_element(data, *cursor, order).map_err(|error| rebase(error, base))?;
    *cursor = element.next;
    Ok(element)
}

/// Moves an error's offset from a sub-element slice into file coordinates.
fn rebase(error: MatFileError, base: usize) -> MatFileError {
    match error {
        MatFileError::Truncated {
            what,
            offset,
            needed,
        } => MatFileError::Truncated {
            what,
            offset: base + offset,
            needed,
        },
        MatFileError::Malformed { offset, reason } => MatFileError::Malformed {
            offset: base + offset,
            reason,
        },
        other => other,
    }
}

/// Storage type of a numeric data element. MATLAB stores a `double` array in
/// the narrowest type that holds its values exactly, so any of these can
/// carry the real part of any numeric class.
#[derive(Clone, Copy)]
enum NumericElement {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    F32,
    F64,
    I64,
    U64,
}

impl NumericElement {
    const fn from_type(data_type: u32) -> Option<Self> {
        Some(match data_type {
            1 => Self::I8,
            2 => Self::U8,
            3 => Self::I16,
            4 => Self::U16,
            5 => Self::I32,
            6 => Self::U32,
            7 => Self::F32,
            9 => Self::F64,
            12 => Self::I64,
            13 => Self::U64,
            _ => return None,
        })
    }

    const fn width(self) -> usize {
        match self {
            Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::F64 | Self::I64 | Self::U64 => 8,
        }
    }

    /// Widens one element to `f64`; 64-bit integers above 2^53 round.
    fn decode(self, bytes: &[u8], order: ByteOrder) -> f64 {
        match self {
            Self::I8 => f64::from(scalar::<i8>(bytes, order)),
            Self::U8 => f64::from(bytes[0]),
            Self::I16 => f64::from(scalar::<i16>(bytes, order)),
            Self::U16 => f64::from(scalar::<u16>(bytes, order)),
            Self::I32 => f64::from(scalar::<i32>(bytes, order)),
            Self::U32 => f64::from(scalar::<u32>(bytes, order)),
            Self::F32 => f64::from(scalar::<f32>(bytes, order)),
            Self::F64 => scalar::<f64>(bytes, order),
            Self::I64 => scalar::<i64>(bytes, order) as f64,
            Self::U64 => scalar::<u64>(bytes, order) as f64,
        }
    }
}

#[cfg(test)]
mod tests;
