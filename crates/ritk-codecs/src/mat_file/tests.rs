//! Byte-level tests for the MAT-file codec.

use super::*;

pub(super) const LE: ByteOrder = ByteOrder::LeastSignificantByteFirst;
pub(super) const BE: ByteOrder = ByteOrder::MostSignificantByteFirst;

pub(super) fn order_bytes<const N: usize>(le: [u8; N], order: ByteOrder) -> [u8; N] {
    let mut bytes = le;
    if order == BE {
        bytes.reverse();
    }
    bytes
}

fn matrix(name: &str, rows: usize, cols: usize, values: &[f64]) -> MatArray {
    MatArray::matrix(name, rows, cols, values.to_vec()).expect("valid fixture matrix")
}

/// A Level 4 header for `name`, as `[type, mrows, ncols, imagf, namlen]`.
fn level4_header(fields: [i32; 5], name: &str, order: ByteOrder) -> Vec<u8> {
    let mut out: Vec<u8> = fields
        .iter()
        .flat_map(|field| order_bytes(field.to_le_bytes(), order))
        .collect();
    out.extend_from_slice(name.as_bytes());
    out.push(0);
    out
}

#[test]
fn level4_little_endian_bytes_follow_the_documented_layout() -> Result<(), MatFileError> {
    let bytes = write_mat4(&[matrix("M", 2, 1, &[1.5, -2.0])], LE)?;
    let mut expected = level4_header([0, 2, 1, 0, 2], "M", LE);
    expected.extend_from_slice(&1.5_f64.to_le_bytes());
    expected.extend_from_slice(&(-2.0_f64).to_le_bytes());
    assert_eq!(bytes, expected);
    Ok(())
}

#[test]
fn level4_big_endian_marks_type_1000_and_swaps_every_field() -> Result<(), MatFileError> {
    let bytes = write_mat4(&[matrix("mat", 1, 1, &[0.25])], BE)?;
    let mut expected = level4_header([1000, 1, 1, 0, 4], "mat", BE);
    expected.extend_from_slice(&0.25_f64.to_be_bytes());
    assert_eq!(bytes, expected);
    assert_eq!(&bytes[..4], &[0, 0, 0x03, 0xE8]);
    Ok(())
}

#[test]
fn level4_round_trips_in_both_byte_orders() -> Result<(), MatFileError> {
    let ramp: Vec<f64> = (0..16).map(|v| f64::from(v) - 7.5).collect();
    let arrays = vec![
        matrix("M", 4, 4, &ramp),
        matrix("mat", 2, 3, &[1e-300, -0.0, f64::MAX, 3.0, -4.25, 5.0]),
        matrix("empty", 0, 0, &[]),
    ];
    for order in [LE, BE] {
        let decoded = read_mat(&write_mat4(&arrays, order)?)?;
        assert_eq!(decoded, arrays, "{order:?}");
    }
    Ok(())
}

#[test]
fn level4_reads_narrow_precisions_and_skips_text_and_complex() -> Result<(), MatFileError> {
    // P = 3 (i16), column-major 2 x 1 in big-endian: type 1030.
    let mut bytes = level4_header([1030, 2, 1, 0, 2], "a", BE);
    bytes.extend_from_slice(&(-3_i16).to_be_bytes());
    bytes.extend_from_slice(&7_i16.to_be_bytes());
    // Text (T = 1, P = 5 u8): skipped.
    bytes.extend(level4_header([51, 1, 2, 0, 2], "t", LE));
    bytes.extend_from_slice(b"hi");
    // Complex double: real then imaginary part, skipped.
    bytes.extend(level4_header([0, 1, 1, 1, 2], "z", LE));
    bytes.extend_from_slice(&1.0_f64.to_le_bytes());
    bytes.extend_from_slice(&2.0_f64.to_le_bytes());
    // Single precision (P = 1).
    bytes.extend(level4_header([10, 1, 1, 0, 2], "s", LE));
    bytes.extend_from_slice(&0.5_f32.to_le_bytes());

    let arrays = read_mat(&bytes)?;
    assert_eq!(
        arrays,
        vec![matrix("a", 2, 1, &[-3.0, 7.0]), matrix("s", 1, 1, &[0.5])]
    );
    Ok(())
}

#[test]
fn every_truncated_prefix_is_an_error() -> Result<(), MatFileError> {
    let bytes = write_mat4(&[matrix("mat", 4, 4, &[1.0; 16])], LE)?;
    for len in 1..bytes.len() {
        assert!(read_mat(&bytes[..len]).is_err(), "prefix of {len} bytes");
    }
    assert_eq!(read_mat(&bytes)?.len(), 1);
    assert_eq!(read_mat(&[])?, Vec::new());
    Ok(())
}

#[test]
fn oversized_and_malformed_level4_headers_are_errors() {
    // A claim larger than the input is caught before any allocation.
    let huge = level4_header([0, i32::MAX, 1, 0, 2], "h", LE);
    assert!(matches!(
        read_mat(&huge),
        Err(MatFileError::Truncated { .. })
    ));
    let overflowing = level4_header([0, i32::MAX, i32::MAX, 1, 2], "h", LE);
    assert!(matches!(
        read_mat(&overflowing),
        Err(MatFileError::Malformed { .. })
    ));
    for (fields, reason) in [
        ([0, -1, 1, 0, 2], "negative"),
        ([0, 1, 1, 2, 2], "imagf"),
        ([0, 1, 1, 0, 0], "NUL"),
        ([60, 1, 1, 0, 2], "Level 4 code"),
        ([103, 1, 1, 0, 2], "Level 4 code"),
    ] {
        let error = read_mat(&level4_header(fields, "x", LE)).expect_err("malformed header");
        assert!(
            matches!(&error, MatFileError::Malformed { reason: r, .. } if r.contains(reason)),
            "{fields:?}: {error}"
        );
    }
    let vax = read_mat(&level4_header([2000, 1, 1, 0, 2], "v", LE)).expect_err("VAX");
    assert!(matches!(vax, MatFileError::Unsupported { .. }), "{vax}");
}

#[test]
fn invalid_arrays_are_refused_before_encoding() {
    for name in ["", "1abc", "has space", "naïve"] {
        assert!(MatArray::matrix(name, 1, 1, vec![0.0]).is_err(), "{name:?}");
    }
    assert!(MatArray::matrix("m", 2, 2, vec![0.0; 3]).is_err());
    let cube = MatArray::from_parts("c".to_owned(), vec![1, 1, 2], vec![0.0; 2])
        .expect("valid three-dimensional array");
    assert!(matches!(
        write_mat4(&[cube], LE),
        Err(MatFileError::InvalidArray { .. })
    ));
}
