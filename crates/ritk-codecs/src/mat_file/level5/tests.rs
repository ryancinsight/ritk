//! Byte-level tests for the Level 5 reader.

use crate::mat_file::tests::{order_bytes, BE, LE};
use crate::mat_file::{read_mat, MatArray, MatFileError};
use crate::ByteOrder;

/// A regular Level 5 element: tag, data, zero padding to eight bytes.
fn level5_element(data_type: u32, data: &[u8], order: ByteOrder) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&order_bytes(data_type.to_le_bytes(), order));
    let len = u32::try_from(data.len()).expect("fixture element fits u32");
    out.extend_from_slice(&order_bytes(len.to_le_bytes(), order));
    out.extend_from_slice(data);
    out.resize(out.len().div_ceil(8) * 8, 0);
    out
}

/// A small-format element: type and length share four bytes.
fn level5_small(data_type: u32, data: &[u8], order: ByteOrder) -> Vec<u8> {
    let len = u32::try_from(data.len()).expect("small element");
    let mut out = order_bytes(((len << 16) | data_type).to_le_bytes(), order).to_vec();
    out.extend_from_slice(data);
    out.resize(8, 0);
    out
}

/// An `miMATRIX` of `class` whose real part is stored as `data_type`.
fn level5_matrix(
    class: u32,
    name: &str,
    dims: &[i32],
    (data_type, data): (u32, &[u8]),
    order: ByteOrder,
) -> Vec<u8> {
    let flags = [order_bytes(class.to_le_bytes(), order), [0; 4]].concat();
    let mut body = level5_element(6, &flags, order);
    let dims: Vec<u8> = dims
        .iter()
        .flat_map(|dim| order_bytes(dim.to_le_bytes(), order))
        .collect();
    body.extend(level5_element(5, &dims, order));
    if name.len() <= 4 {
        body.extend(level5_small(1, name.as_bytes(), order));
    } else {
        body.extend(level5_element(1, name.as_bytes(), order));
    }
    body.extend(level5_element(data_type, data, order));
    level5_element(14, &body, order)
}

/// An `miCOMPRESSED` element: tag, then `zlib` bytes without padding, as
/// MATLAB v7 writes it.
fn compressed_element(zlib: &[u8], order: ByteOrder) -> Vec<u8> {
    let mut out = order_bytes(15_u32.to_le_bytes(), order).to_vec();
    let len = u32::try_from(zlib.len()).expect("fixture element fits u32");
    out.extend_from_slice(&order_bytes(len.to_le_bytes(), order));
    out.extend_from_slice(zlib);
    out
}

/// `elements` deflated into one `miCOMPRESSED` element.
fn compress(elements: &[u8], order: ByteOrder) -> Vec<u8> {
    compress_at(elements, order, flate2::Compression::default())
}

/// `elements` in one `miCOMPRESSED` element at `level`. Level 0 writes stored
/// deflate blocks, so the zlib stream is exactly 2 + 5 + len + 4 bytes
/// whichever deflate backend the build links; other levels' lengths depend
/// on the backend.
fn compress_at(elements: &[u8], order: ByteOrder, level: flate2::Compression) -> Vec<u8> {
    use std::io::Write;
    let mut encoder = flate2::write::ZlibEncoder::new(Vec::new(), level);
    encoder.write_all(elements).expect("in-memory deflate");
    compressed_element(&encoder.finish().expect("in-memory deflate"), order)
}

fn level5_double(name: &str, dims: &[i32], values: &[f64], order: ByteOrder) -> Vec<u8> {
    let data: Vec<u8> = values
        .iter()
        .flat_map(|value| order_bytes(value.to_le_bytes(), order))
        .collect();
    level5_matrix(6, name, dims, (9, &data), order)
}

fn level5_file(order: ByteOrder, elements: &[Vec<u8>]) -> Vec<u8> {
    let mut out = b"MATLAB 5.0 MAT-file, written by a test".to_vec();
    out.resize(124, b' ');
    out.extend_from_slice(&order_bytes(0x0100_u16.to_le_bytes(), order));
    out.extend_from_slice(if order == LE { b"IM" } else { b"MI" });
    for element in elements {
        out.extend_from_slice(element);
    }
    out
}

#[test]
fn level5_reads_numeric_arrays_in_both_byte_orders() -> Result<(), MatFileError> {
    for order in [LE, BE] {
        let affine: Vec<f64> = (0..16).map(|v| f64::from(v) * 0.5 - 1.0).collect();
        let text = [
            order_bytes(0x68_u16.to_le_bytes(), order),
            order_bytes(0x69_u16.to_le_bytes(), order),
        ]
        .concat();
        let bytes = level5_file(
            order,
            &[
                level5_double("mat", &[4, 4], &affine, order),
                // A char array (class 4, UTF-16 data) is skipped.
                level5_matrix(4, "label", &[1, 2], (4, &text), order),
                // MATLAB stores whole-valued doubles in the narrowest type: u8 here.
                level5_matrix(6, "small", &[1, 3], (2, &[1, 2, 255]), order),
                level5_double("pages", &[2, 1, 2], &[1.0, 2.0, 3.0, 4.0], order),
            ],
        );
        let arrays = read_mat(&bytes)?;
        let names: Vec<&str> = arrays.iter().map(MatArray::name).collect();
        assert_eq!(names, ["mat", "small", "pages"], "{order:?}");
        assert_eq!(arrays[0].values(), affine.as_slice());
        assert_eq!(arrays[0].get(1, 2), Some(affine[2 * 4 + 1]));
        assert_eq!(arrays[1].values(), &[1.0, 2.0, 255.0]);
        assert_eq!(arrays[2].dims(), &[2, 1, 2]);
        assert_eq!(arrays[2].get(1, 0), Some(2.0));
        assert_eq!(arrays[2].get(0, 1), None);
    }
    Ok(())
}

#[test]
fn level5_refuses_bad_compression_hdf5_and_bad_headers() {
    // A zlib header with no stream after it.
    let compressed = level5_file(LE, &[compressed_element(&[0x78, 0x9C], LE)]);
    assert!(matches!(
        read_mat(&compressed),
        Err(MatFileError::Malformed { offset: 128, .. })
    ));

    let mut hdf5 = level5_file(LE, &[]);
    hdf5[124..126].copy_from_slice(&0x0200_u16.to_le_bytes());
    assert!(matches!(
        read_mat(&hdf5),
        Err(MatFileError::Unsupported { offset: 124, .. })
    ));

    let mut unknown = level5_file(LE, &[]);
    unknown[126..].copy_from_slice(b"XX");
    assert!(matches!(
        read_mat(&unknown),
        Err(MatFileError::Malformed { offset: 126, .. })
    ));

    // Two doubles of data for a 2 x 2 array.
    let short = level5_file(LE, &[level5_matrix(6, "m", &[2, 2], (9, &[0; 16]), LE)]);
    assert!(matches!(
        read_mat(&short),
        Err(MatFileError::Malformed { .. })
    ));

    let negative = level5_file(LE, &[level5_double("m", &[-1, 2], &[], LE)]);
    assert!(matches!(
        read_mat(&negative),
        Err(MatFileError::Malformed { .. })
    ));

    // A regular element that claims more bytes than the file holds.
    let mut oversized = level5_file(LE, &[]);
    oversized.extend_from_slice(&14_u32.to_le_bytes());
    oversized.extend_from_slice(&u32::MAX.to_le_bytes());
    assert!(matches!(
        read_mat(&oversized),
        Err(MatFileError::Truncated { .. })
    ));
}

#[test]
fn every_truncated_level5_prefix_is_an_error() -> Result<(), MatFileError> {
    let bytes = level5_file(
        LE,
        &[level5_double("mat", &[2, 2], &[1.0, 2.0, 3.0, 4.0], LE)],
    );
    for len in 1..bytes.len() {
        // The 128-byte header alone is a valid file with no variables.
        let prefix = read_mat(&bytes[..len]);
        if len == 128 {
            assert_eq!(prefix, Ok(Vec::new()));
        } else {
            assert!(
                matches!(
                    prefix,
                    Err(MatFileError::Truncated { .. } | MatFileError::Malformed { .. })
                ),
                "prefix of {len} bytes: {prefix:?}"
            );
        }
    }
    assert_eq!(read_mat(&bytes)?.len(), 1);
    Ok(())
}

/// MATLAB v7 compresses each variable into its own unpadded `miCOMPRESSED`
/// element; each is inflated and read like an uncompressed one, in order
/// with plain `miMATRIX` elements, in both byte orders.
#[test]
fn level5_inflates_compressed_variables() -> Result<(), MatFileError> {
    for order in [LE, BE] {
        let affine: Vec<f64> = (0..16).map(|v| f64::from(v) - 7.5).collect();
        let matrix = level5_double("mat", &[4, 4], &affine, order);
        // Stored blocks fix the length at tag + zlib = 8 + (len + 11), and a
        // Level 5 element length is a multiple of 8, so the next element
        // starts 3 bytes past an 8-byte boundary: unpadded.
        let first = compress_at(&matrix, order, flate2::Compression::none());
        assert_eq!(first.len(), 8 + matrix.len() + 11);
        assert_eq!(first.len() % 8, 3, "the next element starts unpadded");
        let bytes = level5_file(
            order,
            &[
                first,
                level5_double("plain", &[1, 2], &[1.0, 2.0], order),
                compress(&level5_double("M", &[1, 1], &[3.0], order), order),
            ],
        );
        let arrays = read_mat(&bytes)?;
        let names: Vec<&str> = arrays.iter().map(MatArray::name).collect();
        assert_eq!(names, ["mat", "plain", "M"], "{order:?}");
        assert_eq!(arrays[0].values(), affine.as_slice());
        assert_eq!(arrays[2].values(), &[3.0]);
    }
    Ok(())
}

/// The compressed elements of one file share one inflate budget, and a
/// malformed element inside a stream names the compressed element.
#[test]
fn level5_bounds_and_checks_inflated_data() {
    let element = level5_double("mat", &[4, 4], &[0.0; 16], LE);
    let bytes = level5_file(LE, &[compress(&element, LE), compress(&element, LE)]);
    assert_eq!(
        super::read_with_inflate_limit(&bytes, 2 * element.len()).map(|arrays| arrays.len()),
        Ok(2)
    );
    assert!(matches!(
        super::read_with_inflate_limit(&bytes, 2 * element.len() - 1),
        Err(MatFileError::Unsupported { .. })
    ));

    let short = level5_matrix(6, "m", &[2, 2], (9, &[0; 16]), LE);
    let error = read_mat(&level5_file(LE, &[compress(&short, LE)]));
    assert!(
        matches!(&error, Err(MatFileError::Malformed { offset: 128, reason }) if reason.contains("inside the compressed element")),
        "{error:?}"
    );
}
