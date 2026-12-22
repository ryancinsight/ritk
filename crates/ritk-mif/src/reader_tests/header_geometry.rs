//! Header geometry that is invalid as file content (#1664) and header lines
//! that carry trailing comments (#1666).

use super::*;

const IDENTITY_TRANSFORM: &str = "transform: 1,0,0,0\ntransform: 0,1,0,0\ntransform: 0,0,1,0\n";

/// A 2×2×2 Float32 header with the given `vox` line and optional transform,
/// with its payload inline right after `END`.
fn geometry_fixture(vox: &str, transform: &str) -> PathBuf {
    let body = format!(
        "mrtrix image\ndim: 2,2,2\n{vox}layout: +0,+1,+2\ndatatype: Float32LE\n{transform}END\n"
    );
    write_raw_mif(&body, &[0u8; 8 * 4])
}

/// Read `path` with both readers and return the single-volume error, after
/// checking that the series reader fails with the same field.
fn read_both(path: &PathBuf) -> MifError {
    let backend = SequentialBackend;
    let series = read_mif_series(path, &backend);
    let single = read_mif(path, &backend);
    let _ = std::fs::remove_file(path);
    let series_field = match series {
        Err(MifError::InvalidField { field, .. }) => field,
        other => panic!("series reader: expected InvalidField, got {other:?}"),
    };
    let error = single.expect_err("single-volume reader must fail");
    match &error {
        MifError::InvalidField { field, .. } => assert_eq!(*field, series_field),
        other => panic!("single-volume reader: expected InvalidField, got {other:?}"),
    }
    error
}

fn assert_invalid(error: &MifError, expected_field: &str, expected_text: &str) {
    let MifError::InvalidField { field, source } = error else {
        panic!("expected InvalidField, got {error:?}");
    };
    assert_eq!(*field, expected_field);
    let message = format!("{source:#}");
    assert!(
        message.contains(expected_text),
        "expected {expected_text:?} in {message:?}"
    );
}

#[test]
fn a_zero_negative_or_non_finite_vox_is_an_error_with_or_without_transform() {
    // Each value lands on a different header axis, so the message must name
    // the axis the file gave it on, not the reversed RITK axis.
    let cases = [
        ("vox: 0,1,1\n", "the x voxel size is 0"),
        ("vox: 1,-2,1\n", "the y voxel size is -2"),
        ("vox: 1,1,nan\n", "the z voxel size is NaN"),
        ("vox: inf,1,1\n", "the x voxel size is inf"),
    ];
    for transform in ["", IDENTITY_TRANSFORM] {
        for (vox, expected) in cases {
            let error = read_both(&geometry_fixture(vox, transform));
            assert_invalid(&error, "vox", expected);
        }
    }
}

#[test]
fn a_non_finite_transform_entry_is_an_error() {
    for (transform, expected) in [
        (
            "transform: 1,0,0,nan\ntransform: 0,1,0,0\ntransform: 0,0,1,0\n",
            "row 0 entry 3 is NaN",
        ),
        (
            "transform: 1,0,0,0\ntransform: 0,inf,0,0\ntransform: 0,0,1,0\n",
            "row 1 entry 1 is inf",
        ),
    ] {
        let error = read_both(&geometry_fixture("vox: 1,1,1\n", transform));
        assert_invalid(&error, "transform", expected);
    }
}

/// Without `vox`, the spacing came from the column norms and a zero column
/// became spacing 1 with a made-up axis. A zero, overflowing or repeated
/// column has no direction, so each is an error instead.
#[test]
fn a_degenerate_transform_is_an_error_without_vox() {
    for (transform, expected) in [
        (
            "transform: 0,0,0,0\ntransform: 0,1,0,0\ntransform: 0,0,1,0\n",
            "column 0 has length 0",
        ),
        (
            "transform: 1.5e308,0,0,0\ntransform: 1.5e308,1,0,0\ntransform: 0,0,1,0\n",
            "column 0 has length inf",
        ),
        (
            "transform: 1,1,0,0\ntransform: 0,0,0,0\ntransform: 0,0,1,0\n",
            "linearly dependent",
        ),
    ] {
        let error = read_both(&geometry_fixture("", transform));
        assert_invalid(&error, "transform", expected);
    }
}

/// Spacing folded into the columns (older ritk-mif files) still yields the
/// column norms as spacing and unit directions.
#[test]
fn a_transform_without_vox_takes_spacing_from_the_column_norms() {
    let backend = SequentialBackend;
    let path = geometry_fixture(
        "",
        "transform: 2,0,0,5\ntransform: 0,3,0,6\ntransform: 0,0,4,7\n",
    );
    let image = read_mif(&path, &backend).expect("valid header");
    let _ = std::fs::remove_file(&path);
    assert_eq!(image.spacing().to_array(), [4.0, 3.0, 2.0]);
    assert_eq!(image.origin().to_array(), [-5.0, -6.0, 7.0]);
    let d = image.direction();
    // RITK columns are file [z, y, x]; x and y flip sign from RAS to LPS.
    for (r, c, expected) in [(2, 0, 1.0), (1, 1, -1.0), (0, 2, -1.0)] {
        assert_eq!(d.0[(r, c)], expected, "direction[{r}][{c}]");
    }
}

/// MRtrix3 strips everything from the first `#` on every header line, so a
/// trailing comment on any numeric key leaves its value intact.
#[test]
fn trailing_comments_on_header_lines_are_ignored() {
    let backend = SequentialBackend;
    // Unique voxel values in file order (x fastest), so a misread layout or
    // offset shows up as a wrong value.
    let payload: Vec<u8> = (0..8u8)
        .flat_map(|v| f32::from(v + 1).to_le_bytes())
        .collect();
    let mut header = String::from(
        "mrtrix image # magic\n\
         # a whole-line comment\n\
         dim: 2,2,2 # x, y, z\n\
         vox: 2,3,4# millimetres\n\
         layout: +0,+1,+2 # x fastest\n\
         datatype: Float32LE #\n\
         transform: 1,0,0,10 # row 0\n\
         transform: 0,1,0,20 # row 1\n\
         transform: 0,0,1,30 # row 2\n\
         scaling: 1,2 # offset, scale\n",
    );
    let offset = (header.len() + 64).next_multiple_of(16);
    header.push_str(&format!("file: . {offset} # inline\nEND # done\n"));
    let mut bytes = header.into_bytes();
    assert!(bytes.len() <= offset);
    bytes.resize(offset, 0);
    bytes.extend_from_slice(&payload);
    let path = temp_mif_path();
    std::fs::write(&path, &bytes).expect("write fixture");

    let image = read_mif(&path, &backend).expect("commented header parses");
    let _ = std::fs::remove_file(&path);

    assert_eq!(image.shape(), [2, 2, 2]);
    assert_eq!(image.spacing().to_array(), [4.0, 3.0, 2.0]);
    assert_eq!(image.origin().to_array(), [-10.0, -20.0, 30.0]);
    let values = image.data_cow_on(&backend).expect("host data").to_vec();
    // scaling 1,2 maps v to 1 + 2 v.
    let expected: Vec<f32> = (1..=8).map(|v| 1.0 + 2.0 * v as f32).collect();
    assert_eq!(values, expected);
}
