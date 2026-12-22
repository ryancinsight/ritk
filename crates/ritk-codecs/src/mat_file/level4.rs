//! Level 4 MAT-file reader: a header, a name and column-major data per
//! variable.

use consus_core::{read_integer, ByteOrder};

use super::{latin1, scalar, slice, MatArray, MatFileError};

/// Bytes in a Level 4 variable header: five `i32` values.
const HEADER_LEN: usize = 20;

/// Reads consecutive Level 4 variables until the input ends.
pub(super) fn read(bytes: &[u8]) -> Result<Vec<MatArray>, MatFileError> {
    let mut arrays = Vec::new();
    let mut offset = 0;
    while offset < bytes.len() {
        let (array, next) = read_variable(bytes, offset)?;
        arrays.extend(array);
        offset = next;
    }
    Ok(arrays)
}

/// Reads the Level 4 variable at `start`, returning it when it is a real full
/// numeric matrix, and the offset of the next variable.
fn read_variable(bytes: &[u8], start: usize) -> Result<(Option<MatArray>, usize), MatFileError> {
    let header = slice(bytes, start, HEADER_LEN, "Level 4 variable header")?;
    let order = byte_order(header, start)?;
    let field = |index: usize| -> i32 {
        read_integer(&header[index * 4..], order).expect("invariant: the header holds five i32")
    };
    let type_code = field(0);
    let malformed = |reason: String| MatFileError::Malformed {
        offset: start,
        reason,
    };
    let (zero, precision, class) = (
        (type_code / 100) % 10,
        (type_code / 10) % 10,
        type_code % 10,
    );
    if zero != 0 || precision > 5 || class > 2 {
        return Err(malformed(format!("type {type_code} is not a Level 4 code")));
    }
    let non_negative = |value: i32, what: &str| {
        usize::try_from(value).map_err(|_| malformed(format!("{what} {value} is negative")))
    };
    let rows = non_negative(field(1), "row count")?;
    let cols = non_negative(field(2), "column count")?;
    let imaginary = match field(3) {
        0 => false,
        1 => true,
        other => return Err(malformed(format!("imagf {other} is neither 0 nor 1"))),
    };
    let name_len = non_negative(field(4), "name length")?;
    if name_len == 0 {
        return Err(malformed(
            "name length 0 leaves no NUL terminator".to_owned(),
        ));
    }

    let name_start = start + HEADER_LEN;
    let name_bytes = slice(bytes, name_start, name_len, "Level 4 variable name")?;
    let name = latin1(
        name_bytes
            .split(|&byte| byte == 0)
            .next()
            .unwrap_or_default(),
    );

    let element = Level4Element::from_precision(precision);
    let data_start = name_start + name_len;
    let data_len = rows
        .checked_mul(cols)
        .and_then(|count| count.checked_mul(element.width()))
        .and_then(|len| len.checked_mul(if imaginary { 2 } else { 1 }))
        .ok_or_else(|| malformed(format!("a {rows} x {cols} matrix overflows usize")))?;
    let data = slice(bytes, data_start, data_len, "Level 4 variable data")?;
    let next = data_start + data_len;
    if class != 0 || imaginary {
        return Ok((None, next));
    }
    let values = data
        .chunks_exact(element.width())
        .map(|chunk| element.decode(chunk, order))
        .collect();
    let array = MatArray::from_parts(name, vec![rows, cols], values)
        .expect("invariant: the value count is rows x cols");
    Ok((Some(array), next))
}

/// Detects a Level 4 variable's byte order from its `type` field.
///
/// The field is below 5000, so read in the wrong order it is negative or far
/// above 5000; read in the right one, its thousands digit names the order.
fn byte_order(header: &[u8], offset: usize) -> Result<ByteOrder, MatFileError> {
    for (order, machine) in [(ByteOrder::LittleEndian, 0), (ByteOrder::BigEndian, 1)] {
        let type_code: i32 = read_integer(header, order).expect("invariant: four header bytes");
        if (0..5000).contains(&type_code) {
            return match type_code / 1000 {
                digit if digit == machine => Ok(order),
                2..=4 => Err(MatFileError::Unsupported {
                    offset,
                    reason: format!("type {type_code} uses VAX or Cray numbers"),
                }),
                _ => continue,
            };
        }
    }
    Err(MatFileError::Malformed {
        offset,
        reason: "type is not a Level 4 code in either byte order".to_owned(),
    })
}

/// Level 4 element precision, the `P` digit of `type`.
#[derive(Clone, Copy)]
enum Level4Element {
    F64,
    F32,
    I32,
    I16,
    U16,
    U8,
}

impl Level4Element {
    /// Maps a validated `P` digit in `0..=5`.
    fn from_precision(precision: i32) -> Self {
        match precision {
            0 => Self::F64,
            1 => Self::F32,
            2 => Self::I32,
            3 => Self::I16,
            4 => Self::U16,
            _ => Self::U8,
        }
    }

    const fn width(self) -> usize {
        match self {
            Self::F64 => 8,
            Self::F32 | Self::I32 => 4,
            Self::I16 | Self::U16 => 2,
            Self::U8 => 1,
        }
    }

    fn decode(self, bytes: &[u8], order: ByteOrder) -> f64 {
        match self {
            Self::F64 => scalar::<f64>(bytes, order),
            Self::F32 => f64::from(scalar::<f32>(bytes, order)),
            Self::I32 => f64::from(scalar::<i32>(bytes, order)),
            Self::I16 => f64::from(scalar::<i16>(bytes, order)),
            Self::U16 => f64::from(scalar::<u16>(bytes, order)),
            Self::U8 => f64::from(bytes[0]),
        }
    }
}
