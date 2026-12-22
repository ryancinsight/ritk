//! Tests for the `.mif` header parser.
#![expect(clippy::unwrap_used, reason = "ratchet RITK-UNWRAP-1")]

use ritk_core::rejection::assert_rejects;
use std::io::Cursor;

use super::*;

#[test]
fn parse_minimal_single_volume_header() {
    let input = "\
mrtrix image: version 3.0
dim: 128 128 60
vox: 1.0 1.0 2.0
layout: +0,+1,+2
datatype: Float32LE
file: . 0
END
";
    let mut reader = Cursor::new(input.as_bytes());
    let header = parse_mif_header(&mut reader).expect("test header parses");

    assert_eq!(header.entries.get("dim").unwrap().as_line(), "128 128 60");
    assert_eq!(
        header.entries.get("datatype").unwrap().as_line(),
        "Float32LE"
    );
    assert_eq!(header.entries.get("layout").unwrap().as_line(), "+0,+1,+2");
    assert_eq!(header.entries.get("vox").unwrap().as_line(), "1.0 1.0 2.0");
    assert!(header.entries.contains_key("mrtrix image"));
}

#[test]
fn parse_transform_block() {
    let input = "\
mrtrix image: version 3.0
dim: 128 128 60
datatype: Float32LE
transform: 1.0 0.0 0.0 -64.0
 0.0 1.0 0.0 -64.0
 0.0 0.0 1.0 -30.0
 0.0 0.0 0.0 1.0
file: . 0
END
";
    let mut reader = Cursor::new(input.as_bytes());
    let header = parse_mif_header(&mut reader).expect("test header parses");

    let transform = header.entries.get("transform").unwrap();
    assert!(transform.is_block(), "transform should be a block");
    let rows = transform.as_block();
    assert_eq!(rows.len(), 4, "transform should have 4 rows");
    assert!(rows[0].contains("1.0 0.0 0.0 -64.0"));
}

#[test]
fn parse_multiframe_header() {
    let input = "\
mrtrix image: version 3.0
dim: 128 128 60 33
vox: 1.7 1.7 2.2
layout: +0,+1,+2,+3
datatype: Float32LE
DW_scheme: 2,4
0,0,0,0
1,0,0,1000
file: . 0
END
";
    let mut reader = Cursor::new(input.as_bytes());
    let header = parse_mif_header(&mut reader).expect("test header parses");

    assert_eq!(
        header.entries.get("dim").unwrap().as_line(),
        "128 128 60 33"
    );
    assert_eq!(
        header.entries.get("layout").unwrap().as_line(),
        "+0,+1,+2,+3"
    );
    assert!(header.entries.contains_key("dw_scheme"));
}

#[test]
fn backslash_continuation_lines() {
    let input = "\
mrtrix image: version 3.0
dim: 128 128 60 33
datatype: Float32LE
comments: this is a very long comment line that is \
 continued across multiple\
 physical lines in the header
file: . 0
END
";
    let mut reader = Cursor::new(input.as_bytes());
    let header = parse_mif_header(&mut reader).expect("test header parses");

    let comments = header.entries.get("comments").unwrap().as_line();
    assert!(comments.contains("very long comment"));
    assert!(comments.contains("continued across multiple"));
    assert!(comments.contains("physical lines"));
}

#[test]
fn eof_before_end_is_error() {
    let input = "mrtrix image: version 3.0\ndim: 10 10 10\n";
    let mut reader = Cursor::new(input.as_bytes());
    let result = parse_mif_header(&mut reader);
    assert!(result
        .unwrap_err()
        .to_string()
        .contains("EOF before END marker"));
}

#[test]
fn parse_dim() {
    assert_eq!(
        super::parse_dim("128 128 60", 3).unwrap(),
        vec![128, 128, 60]
    );
    assert_eq!(
        super::parse_dim("128 128 60 33", 3).unwrap(),
        vec![128, 128, 60, 33]
    );
}

#[test]
fn parse_dim_too_few_components() {
    let result = super::parse_dim("128 128", 3);
    assert_rejects(
        result,
        "dim: expected at least 3 values, got 2 ([128, 128])",
    );
}

#[test]
fn parse_f64_vec_basic() {
    assert_eq!(
        super::parse_f64_vec("1.0 1.5 2.0").unwrap(),
        vec![1.0, 1.5, 2.0]
    );
}

#[test]
fn parse_layout_contiguous() {
    let ranks: Vec<(usize, bool)> = super::parse_layout("+0,+1,+2,+3")
        .unwrap()
        .into_iter()
        .map(|a| (a.rank, a.reversed))
        .collect();
    assert_eq!(ranks, vec![(0, false), (1, false), (2, false), (3, false)]);
}

/// MRtrix3 docs example: comma lists, repeated `transform:` keys, signed
/// layout ranks (#1193).
#[test]
fn parse_mrtrix3_documentation_header() {
    let input = "\
mrtrix image
dim: 96,96,60
vox: 2.5,2.5,2.5
layout: -0,-1,+2
datatype: Int16LE
transform: 0.994,2.3e-08,0.105,-125.8
transform: -0.0,1,0,-120.3
transform: -0.105,0,0.994,-31.7
file: . 512
END
";
    let header =
        parse_mif_header(&mut Cursor::new(input.as_bytes())).expect("the documented header parses");
    assert_eq!(
        super::parse_dim(header.entries["dim"].as_line(), 3).expect("comma-separated dim"),
        vec![96, 96, 60]
    );
    assert_eq!(
        super::parse_f64_vec(header.entries["vox"].as_line()).expect("comma-separated vox"),
        vec![2.5, 2.5, 2.5]
    );
    let rows = header.entries["transform"].as_block();
    assert_eq!(rows.len(), 3, "each transform: line is one row");
    let m = super::parse_transform(&rows).expect("three transform rows");
    assert_eq!(m[0], [0.994, 2.3e-08, 0.105, -125.8]);
    assert_eq!(m[3], [0.0, 0.0, 0.0, 1.0]);
    let layout =
        super::parse_layout(header.entries["layout"].as_line()).expect("signed layout ranks");
    assert_eq!(
        layout,
        vec![
            LayoutAxis {
                rank: 0,
                reversed: true
            },
            LayoutAxis {
                rank: 1,
                reversed: true
            },
            LayoutAxis {
                rank: 2,
                reversed: false
            },
        ]
    );
}

#[test]
fn parse_datatype_float32le() {
    let (size, signed, float) = super::parse_datatype("Float32LE").unwrap();
    assert_eq!(size, 4);
    assert!(signed);
    assert!(float);
}

#[test]
fn parse_datatype_int16be() {
    let (size, signed, float) = super::parse_datatype("Int16BE").unwrap();
    assert_eq!(size, 2);
    assert!(signed);
    assert!(!float);
}

#[test]
fn parse_datatype_uint8() {
    let (size, signed, float) = super::parse_datatype("UInt8").unwrap();
    assert_eq!(size, 1);
    assert!(!signed);
    assert!(!float);
}

#[test]
fn parse_transform_identity() {
    let rows = vec![
        "1 0 0 -64".to_string(),
        "0 1 0 -64".to_string(),
        "0 0 1 -30".to_string(),
        "0 0 0 1".to_string(),
    ];
    let matrix = super::parse_transform(&rows).unwrap();
    assert_eq!(matrix[0], [1.0, 0.0, 0.0, -64.0]);
    assert_eq!(matrix[3], [0.0, 0.0, 0.0, 1.0]);
}

/// MRtrix3 `KeyValue::next` drops everything from the first `#`, so a
/// trailing comment never reaches a value, a comment-only line is skipped,
/// and `END` may carry a comment (#1666).
#[test]
fn trailing_comments_are_stripped_before_key_and_value_split() {
    let input = "\
mrtrix image # magic
dim: 4,3,2 # x,y,z
vox: 2,2,2 # millimetres
   # indented comment-only line
layout: +0,+1,+2#tight
transform: 1,0,0,0 # row 0
transform: 0,1,0,0
transform: 0,0,1,0 # row 2
file: data.dat 16 # detached
END # end of header
trailing bytes";
    let mut reader = Cursor::new(input.as_bytes());
    let header = parse_mif_header(&mut reader).expect("test header parses");
    let entry = |key: &str| header.entries.get(key).expect("test fixture is valid");

    assert_eq!(entry("dim").as_line(), "4,3,2");
    assert_eq!(
        super::parse_dim(entry("dim").as_line(), 3).expect("test fixture is valid"),
        vec![4, 3, 2]
    );
    assert_eq!(
        parse_f64_vec(entry("vox").as_line()).expect("test fixture is valid"),
        vec![2.0, 2.0, 2.0]
    );
    assert_eq!(entry("layout").as_line(), "+0,+1,+2");
    assert_eq!(entry("file").as_line(), "data.dat 16");
    let transform = parse_transform(&entry("transform").as_block()).expect("test fixture is valid");
    assert_eq!(transform[0], [1.0, 0.0, 0.0, 0.0]);
    assert_eq!(transform[2], [0.0, 0.0, 1.0, 0.0]);
    // The comment-only line added no key, and nothing after END was read.
    assert_eq!(header.entries.len(), 5);
    assert_eq!(
        reader.position() as usize,
        input.len() - "trailing bytes".len()
    );
}
