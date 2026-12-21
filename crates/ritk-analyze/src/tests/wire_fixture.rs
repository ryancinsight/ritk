//! Independent fixed-wire header regression.

use anyhow::Result;
use ritk_spatial::{Point, Spacing};

/// Encoded wire bytes checked against independent literal Analyze offsets,
/// rather than round-tripping through the same shared layout constants.
#[test]
fn analyze_header_matches_fixed_wire_fixture() -> Result<()> {
    use crate::header::{encode, AnalyzeDatatype, AnalyzeHeaderFields};

    let encoded = encode(&AnalyzeHeaderFields {
        shape: [2, 3, 4],
        spacing: &Spacing::new([1.25, 2.5, 3.75]),
        origin: &Point::new([7.5, 5.0, 3.75]),
        datatype: AnalyzeDatatype::SignedShort,
        scale: 2.5,
        description: b"wire fixture",
    })?;

    let mut expected = [0_u8; 348];
    expected[..4].copy_from_slice(&348_i32.to_le_bytes());
    expected[32..36].copy_from_slice(&16_384_i32.to_le_bytes());
    expected[38] = b'r';
    for (offset, value) in [
        (40, 4_i16),
        (42, 4),
        (44, 3),
        (46, 2),
        (48, 1),
        (70, 4),
        (72, 16),
    ] {
        expected[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
    }
    for (offset, value) in [
        (76, 4.0_f32),
        (80, 3.75),
        (84, 2.5),
        (88, 1.25),
        (92, 1.0),
        (112, 2.5),
    ] {
        expected[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    expected[148..160].copy_from_slice(b"wire fixture");
    // SPM originator with file Y advancing in LPS -y (#1677).
    for (offset, value) in [(253, -1_i16), (255, 3), (257, -2)] {
        expected[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
    }
    assert_eq!(encoded, expected);
    Ok(())
}
