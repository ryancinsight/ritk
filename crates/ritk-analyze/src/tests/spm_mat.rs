//! The SPM `.mat` sidecar: exact geometry beside the whole-voxel header (#1670).

use anyhow::Result;
use coeus_core::SequentialBackend;
use ritk_image::file_axes_direction;
use tempfile::tempdir;

use super::{analyze_header, write_analyze_fixture};
use crate::codec::write_le;
use crate::{read_analyze, DT_FLOAT};

/// Level 4 bytes for `(name, rows)` 4 × 4 variables, laid out as
/// `scipy.io.savemat(..., format='4')` writes them for nibabel, in either
/// byte order.
fn nibabel_mat(variables: &[(&str, [[f64; 4]; 4])], big_endian: bool) -> Vec<u8> {
    let mut out = Vec::new();
    for (name, rows) in variables {
        let name_len = i32::try_from(name.len() + 1).expect("short name");
        let header = [if big_endian { 1000 } else { 0 }, 4, 4, 0, name_len];
        for value in header {
            out.extend(if big_endian {
                value.to_be_bytes()
            } else {
                value.to_le_bytes()
            });
        }
        out.extend_from_slice(name.as_bytes());
        out.push(0);
        for col in 0..4 {
            for row in rows {
                let value = row[col];
                out.extend(if big_endian {
                    value.to_be_bytes()
                } else {
                    value.to_le_bytes()
                });
            }
        }
    }
    out
}

fn assert_close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 1e-12,
        "{actual} differs from {expected}"
    );
}

/// A sidecar written by nibabel for the SPM MNI 2 mm template places voxel 0
/// where the header-only reading of `originator = 46 64 37` does
/// (`spm_originator.rs`), whichever variable the reader takes, so the frame
/// agrees with the header path; the header's own 1 mm `pixdim` and zero
/// originator are overridden.
#[test]
fn a_nibabel_sidecar_overrides_the_header() -> Result<()> {
    // nibabel `img.affine` (RAS, 0-based) diag(-2, 2, 2) with translation
    // (90, -126, -72); `mat` = affine · from_111, `M` = diag(-1, 1, 1, 1) · mat.
    let mat = [
        [-2.0, 0.0, 0.0, 92.0],
        [0.0, 2.0, 0.0, -128.0],
        [0.0, 0.0, 2.0, -74.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let mut m = mat;
    m[0] = [2.0, 0.0, 0.0, -92.0];
    let directory = tempdir()?;
    let path = directory.path().join("mni.hdr");
    let payload = vec![0_u8; 8 * 4];
    write_analyze_fixture(&path, &analyze_header(DT_FLOAT, 32, [2, 2, 2]), &payload)?;

    for (variables, big_endian) in [
        (vec![("M", m), ("mat", mat)], false),
        (vec![("mat", mat)], true),
        (vec![("M", m)], false),
    ] {
        std::fs::write(
            path.with_extension("mat"),
            nibabel_mat(&variables, big_endian),
        )?;
        let image = read_analyze(&path, &SequentialBackend)?;
        assert_eq!(image.origin().to_array(), [-90.0, -126.0, -72.0]);
        assert_eq!(image.spacing().to_array(), [2.0; 3]);
        assert_eq!(*image.direction(), file_axes_direction());
    }
    Ok(())
}

/// An oblique nibabel `mat` sets the direction: file X steps 2 mm along
/// (0.6, 0.8, 0) and file Y 3 mm along (-0.8, 0.6, 0) in RITK's frame, which
/// is RAS with X negated.
#[test]
fn an_oblique_sidecar_sets_spacing_and_direction() -> Result<()> {
    let ritk = [
        [1.2, -2.4, 0.0, 10.0],
        [1.6, 1.8, 0.0, 20.0],
        [0.0, 0.0, 4.0, 30.0],
    ];
    let mut mat = [[0.0, 0.0, 0.0, 1.0]; 4];
    for (row, line) in ritk.iter().enumerate() {
        let sign = if row == 0 { -1.0 } else { 1.0 };
        let shift = line[0] + line[1] + line[2];
        mat[row] = [line[0], line[1], line[2], line[3] - shift].map(|value| sign * value);
    }
    let directory = tempdir()?;
    let path = directory.path().join("oblique.hdr");
    write_analyze_fixture(
        &path,
        &analyze_header(DT_FLOAT, 32, [1, 1, 1]),
        &0.0_f32.to_le_bytes(),
    )?;
    std::fs::write(
        path.with_extension("mat"),
        nibabel_mat(&[("mat", mat)], false),
    )?;

    let image = read_analyze(&path, &SequentialBackend)?;
    for (actual, expected) in image
        .origin()
        .to_array()
        .into_iter()
        .zip([10.0, 20.0, 30.0])
    {
        assert_close(actual, expected);
    }
    for (actual, expected) in image.spacing().to_array().into_iter().zip([4.0, 3.0, 2.0]) {
        assert_close(actual, expected);
    }
    let expected = [[0.0, -0.8, 0.6], [0.0, 0.6, 0.8], [1.0, 0.0, 0.0]];
    for (row, line) in expected.iter().enumerate() {
        for (col, &value) in line.iter().enumerate() {
            assert_close(image.direction()[(row, col)], value);
        }
    }
    Ok(())
}

/// An empty sidecar leaves the header in force, as nibabel does; one that is
/// not a MAT-file, or holds neither `mat` nor `M`, is an error.
#[test]
fn empty_and_invalid_sidecars() -> Result<()> {
    let directory = tempdir()?;
    let path = directory.path().join("sidecar.hdr");
    let mut header = analyze_header(DT_FLOAT, 32, [1, 1, 1]);
    for (offset, value) in [(253, 3_i16), (255, 1), (257, 1)] {
        write_le::<i16>(&mut header, offset, value);
    }
    write_analyze_fixture(&path, &header, &0.0_f32.to_le_bytes())?;

    std::fs::write(path.with_extension("mat"), [])?;
    let image = read_analyze(&path, &SequentialBackend)?;
    assert_eq!(image.origin().to_array(), [-2.0, 0.0, 0.0]);

    for (bytes, expected) in [
        (vec![0_u8; 7], "truncated"),
        (nibabel_mat(&[("other", [[0.0; 4]; 4])], false), "neither"),
        (nibabel_mat(&[("mat", [[0.0; 4]; 4])], false), "not affine"),
    ] {
        std::fs::write(path.with_extension("mat"), bytes)?;
        let error = read_analyze(&path, &SequentialBackend).expect_err("invalid sidecar");
        assert!(format!("{error:#}").contains(expected), "{error:#}");
    }
    Ok(())
}
