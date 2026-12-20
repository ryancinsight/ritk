//! MetaIO boolean header fields (#1667) and `BinaryData = False` ASCII voxel
//! data (#1668).
//!
//! MetaIO (`metaObject.cxx` `M_Read`) decides `BinaryData`, `CompressedData`,
//! `ElementByteOrderMSB` and `BinaryDataByteOrderMSB` by the first character
//! of the value: `T`, `t` or `1` is true, anything else false.
use std::io::Write;

use anyhow::Result;
use coeus_core::SequentialBackend;
use flate2::{write::ZlibEncoder, Compression};

use crate::MetaImageError;

/// Write a `.mha` with `DimSize = {dims}`, `ElementType = {element_type}`,
/// the extra header `lines` and the inline `payload`.
fn write_mha(
    path: &std::path::Path,
    dims: &str,
    element_type: &str,
    lines: &[&str],
    payload: &[u8],
) -> Result<()> {
    let mut f = std::fs::File::create(path)?;
    writeln!(f, "ObjectType = Image\nNDims = 3\nDimSize = {dims}")?;
    for line in lines {
        writeln!(f, "{line}")?;
    }
    writeln!(f, "ElementType = {element_type}\nElementDataFile = LOCAL")?;
    f.write_all(payload)?;
    Ok(())
}

fn read_values(path: &std::path::Path) -> Result<Vec<f32>> {
    let image = crate::read_metaimage(path, &SequentialBackend)?;
    Ok(image.data_slice().expect("host pixels").to_vec())
}

fn read_error(path: &std::path::Path) -> MetaImageError {
    match crate::read_metaimage(path, &SequentialBackend) {
        Ok(_) => panic!("{path:?} must not decode"),
        Err(error) => error,
    }
}

const SAMPLES: [i16; 2] = [258, -2];

fn short_bytes(big: bool) -> Vec<u8> {
    SAMPLES
        .iter()
        .flat_map(|s| {
            if big {
                s.to_be_bytes()
            } else {
                s.to_le_bytes()
            }
        })
        .collect()
}

fn zlib(raw: &[u8]) -> Result<Vec<u8>> {
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(raw)?;
    Ok(encoder.finish()?)
}

/// Every true spelling selects big-endian for either byte-order key; every
/// false spelling (and an empty value) keeps little-endian. Big-endian
/// `[258, -2]` is `01 02 FF FE`; read as little-endian it would be
/// `[513, -257]`.
#[test]
fn byte_order_fields_follow_the_first_character_rule() -> Result<()> {
    let root = tempfile::tempdir()?;
    let path = root.path().join("order.mha");
    for key in ["BinaryDataByteOrderMSB", "ElementByteOrderMSB"] {
        for (value, big) in [
            ("1", true),
            ("T", true),
            ("t", true),
            ("True", true),
            ("true", true),
            ("0", false),
            ("F", false),
            ("False", false),
            ("", false),
        ] {
            let line = format!("{key} = {value}");
            write_mha(&path, "2 1 1", "MET_SHORT", &[&line], &short_bytes(big))?;
            assert_eq!(
                read_values(&path)?,
                SAMPLES.map(f32::from),
                "{key} = {value:?}"
            );
        }
    }
    // The decision really is endianness, not a no-op: big-endian bytes
    // under a false marker read byte-swapped.
    write_mha(
        &path,
        "2 1 1",
        "MET_SHORT",
        &["BinaryDataByteOrderMSB = 0"],
        &short_bytes(true),
    )?;
    assert_eq!(read_values(&path)?, vec![513.0, -257.0]);
    Ok(())
}

/// `CompressedData = 1` / `T` / `t` inflates the zlib payload; `0` / `F`
/// reads it raw.
#[test]
fn compressed_data_follows_the_first_character_rule() -> Result<()> {
    let root = tempfile::tempdir()?;
    let path = root.path().join("compressed.mha");
    let raw = short_bytes(true);
    let deflated = zlib(&raw)?;
    for (value, compressed) in [
        ("1", true),
        ("T", true),
        ("t", true),
        ("True", true),
        ("0", false),
        ("F", false),
        ("False", false),
    ] {
        let line = format!("CompressedData = {value}");
        let payload = if compressed { &deflated } else { &raw };
        write_mha(
            &path,
            "2 1 1",
            "MET_SHORT",
            &[&line, "BinaryDataByteOrderMSB = 1"],
            payload,
        )?;
        assert_eq!(
            read_values(&path)?,
            SAMPLES.map(f32::from),
            "CompressedData = {value:?}"
        );
    }
    Ok(())
}

/// `BinaryData = 1` / `T` keeps the binary path.
#[test]
fn binary_data_true_spellings_read_binary() -> Result<()> {
    let root = tempfile::tempdir()?;
    let path = root.path().join("binary.mha");
    for value in ["1", "T", "t", "True"] {
        let line = format!("BinaryData = {value}");
        write_mha(&path, "2 1 1", "MET_SHORT", &[&line], &short_bytes(false))?;
        assert_eq!(read_values(&path)?, SAMPLES.map(f32::from), "{value:?}");
    }
    Ok(())
}

/// The #1668 case: `"1 2\n"` is four bytes, exactly the binary size of two
/// `MET_SHORT`s, and used to read as `[8241, 2610]`.
#[test]
fn ascii_short_values_parse_as_numbers() -> Result<()> {
    let root = tempfile::tempdir()?;
    let path = root.path().join("ascii.mha");
    for value in ["False", "F", "f", "0"] {
        let line = format!("BinaryData = {value}");
        write_mha(&path, "2 1 1", "MET_SHORT", &[&line], b"1 2\n")?;
        assert_eq!(read_values(&path)?, vec![1.0, 2.0], "BinaryData = {value}");
    }
    // Byte order is irrelevant to text, and any C whitespace separates.
    write_mha(
        &path,
        "3 2 1",
        "MET_SHORT",
        &["BinaryData = False", "BinaryDataByteOrderMSB = True"],
        b"\n -32768\t32767\r\n0 +5\x0b-1\x0c 1e3 ",
    )?;
    assert_eq!(
        read_values(&path)?,
        vec![-32768.0, 32767.0, 0.0, 5.0, -1.0, 1000.0]
    );
    Ok(())
}

/// Float element types take decimals and scientific notation in either case.
#[test]
fn ascii_float_values_with_exponents() -> Result<()> {
    let root = tempfile::tempdir()?;
    let path = root.path().join("ascii_float.mha");
    let text = b"1.5e2 -2.5E-1 3e0 .5 -7 6.02214076e23 1E-3 2.\n";
    let expected = [150.0_f32, -0.25, 3.0, 0.5, -7.0, 6.022_140_8e23, 0.001, 2.0];
    for element_type in ["MET_FLOAT", "MET_DOUBLE"] {
        write_mha(&path, "4 2 1", element_type, &["BinaryData = False"], text)?;
        assert_eq!(read_values(&path)?, expected, "{element_type}");
    }
    Ok(())
}

/// A detached ASCII data file honours a positive `HeaderSize`.
#[test]
fn ascii_detached_file_with_header_size() -> Result<()> {
    let root = tempfile::tempdir()?;
    let path = root.path().join("ascii.mhd");
    std::fs::write(root.path().join("ascii.txt"), b"skip7 8 9")?;
    let mut f = std::fs::File::create(&path)?;
    writeln!(f, "ObjectType = Image\nNDims = 2\nDimSize = 3 1\nBinaryData = F\nHeaderSize = 4\nElementType = MET_UCHAR\nElementDataFile = ascii.txt")?;
    drop(f);
    assert_eq!(read_values(&path)?, vec![7.0, 8.0, 9.0]);
    Ok(())
}

#[test]
fn ascii_value_count_must_match_dim_size() -> Result<()> {
    let root = tempfile::tempdir()?;
    let path = root.path().join("count.mha");
    for (text, actual) in [
        (&b"1\n"[..], 1),
        (b"", 0),
        (b"1 2 3\n", 3),
        (b"1 2 3 4 5", 5),
    ] {
        write_mha(&path, "2 1 1", "MET_SHORT", &["BinaryData = False"], text)?;
        let error = read_error(&path);
        assert!(
            matches!(
                error,
                MetaImageError::AsciiSampleCount { expected: 2, actual: a } if a == actual
            ),
            "{text:?}: {error}"
        );
    }
    Ok(())
}

#[test]
fn ascii_malformed_or_unrepresentable_tokens_error() -> Result<()> {
    let root = tempfile::tempdir()?;
    let path = root.path().join("bad.mha");
    for (element_type, text, index, token) in [
        ("MET_SHORT", "1 x", 1, "x"),
        ("MET_SHORT", "1,2 3", 0, "1,2"),
        ("MET_SHORT", "1.5 2", 0, "1.5"),
        ("MET_SHORT", "1 32768", 1, "32768"),
        ("MET_SHORT", "-32769 1", 0, "-32769"),
        ("MET_UCHAR", "-1 0", 0, "-1"),
        ("MET_UCHAR", "1 256", 1, "256"),
        ("MET_UINT", "nan 1", 0, "nan"),
        ("MET_INT", "inf 1", 0, "inf"),
        ("MET_FLOAT", "1.0 2..0", 1, "2..0"),
        ("MET_DOUBLE", "0x10 1", 0, "0x10"),
        ("MET_FLOAT", "1e 2", 0, "1e"),
    ] {
        write_mha(
            &path,
            "2 1 1",
            element_type,
            &["BinaryData = False"],
            text.as_bytes(),
        )?;
        let error = read_error(&path);
        assert!(
            matches!(
                &error,
                MetaImageError::InvalidAsciiSample { index: i, token: t, element_type: e }
                    if *i == index && t == token && e == element_type
            ),
            "{element_type} {text:?}: {error}"
        );
    }
    Ok(())
}

#[test]
fn ascii_data_cannot_be_compressed_or_trailing() -> Result<()> {
    let root = tempfile::tempdir()?;
    let path = root.path().join("conflict.mha");
    write_mha(
        &path,
        "2 1 1",
        "MET_SHORT",
        &["BinaryData = False", "CompressedData = True"],
        &zlib(b"1 2\n")?,
    )?;
    assert!(matches!(
        read_error(&path),
        MetaImageError::InvalidField {
            field: "CompressedData",
            ..
        }
    ));
    write_mha(
        &path,
        "2 1 1",
        "MET_SHORT",
        &["BinaryData = False", "HeaderSize = -1"],
        b"1 2\n",
    )?;
    assert!(matches!(
        read_error(&path),
        MetaImageError::InvalidField {
            field: "HeaderSize",
            ..
        }
    ));
    Ok(())
}

/// A hostile `DimSize` over a short ASCII payload fails on the count, not
/// on an allocation sized from the header.
#[test]
fn ascii_hostile_dim_size_errors_without_oom() -> Result<()> {
    let root = tempfile::tempdir()?;
    let path = root.path().join("hostile.mha");
    write_mha(
        &path,
        "1000000 1000000 1000",
        "MET_FLOAT",
        &["BinaryData = False"],
        b"1 2 3",
    )?;
    assert!(matches!(
        read_error(&path),
        MetaImageError::AsciiSampleCount { actual: 3, .. }
    ));
    Ok(())
}
