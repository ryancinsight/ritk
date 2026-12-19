//! The SPM `.mat` sidecar: exact geometry beside the whole-voxel header (#1670).

use crate::analyze_direction;
use anyhow::Result;
use coeus_core::SequentialBackend;
use ritk_image::Image;
use ritk_spatial::{Direction, Point, Spacing};
use std::path::Path;
use tempfile::tempdir;

use super::{analyze_header, make_image, write_analyze_fixture};
use crate::codec::{read_le, write_le};
use crate::{read_analyze, write_analyze, DT_FLOAT};

/// Between voxels on every axis at file spacing `[1.5, 2, 3]` mm.
const OFF_GRID: [f64; 3] = [-0.4, -10.3, 5.25];
/// Tensor-axis spacing `[sz, sy, sx]`.
const SPACING: [f64; 3] = [3.0, 2.0, 1.5];

/// Parses a little-endian Level 4 MAT-file by its documented layout, without
/// the codec: per variable `type, mrows, ncols, imagf, namlen`, the name and
/// its NUL, then column-major `f64` data.
pub(super) fn level4_variables(bytes: &[u8]) -> Vec<(String, [[f64; 4]; 4])> {
    let field = |offset: usize| {
        i32::from_le_bytes(bytes[offset..offset + 4].try_into().expect("four bytes"))
    };
    let mut variables = Vec::new();
    let mut offset = 0;
    while offset < bytes.len() {
        assert_eq!(
            [0, 1, 2, 3].map(|index| field(offset + 4 * index)),
            [0, 4, 4, 0],
            "little-endian full double 4 x 4"
        );
        let name_len = usize::try_from(field(offset + 16)).expect("positive name length");
        let name_start = offset + 20;
        assert_eq!(bytes[name_start + name_len - 1], 0, "NUL-terminated name");
        let name = String::from_utf8(bytes[name_start..name_start + name_len - 1].to_vec())
            .expect("ASCII name");
        let data = name_start + name_len;
        let mut matrix = [[0.0; 4]; 4];
        for col in 0..4 {
            for (row, line) in matrix.iter_mut().enumerate() {
                let at = data + 8 * (col * 4 + row);
                line[col] = f64::from_le_bytes(bytes[at..at + 8].try_into().expect("eight bytes"));
            }
        }
        variables.push((name, matrix));
        offset = data + 128;
    }
    variables
}

/// Level 4 bytes for `(name, rows)` 4 × 4 variables, laid out as
/// `scipy.io.savemat(..., format='4')` writes them for nibabel, in either
/// byte order.
pub(super) fn nibabel_mat(variables: &[(&str, [[f64; 4]; 4])], big_endian: bool) -> Vec<u8> {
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

fn originator(path: &Path) -> Result<[i16; 3]> {
    let header = std::fs::read(path)?;
    Ok([253, 255, 257].map(|offset| read_le::<i16>(&header, offset)))
}

fn assert_close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 1e-12,
        "{actual} differs from {expected}"
    );
}

/// The issue #1670 origin reads back bit for bit, and the sidecar holds
/// nibabel's `M` and `mat` bit for bit, `+0.0` included (#1675). By hand:
/// LPS voxel 0 `(-0.4, -10.3, 5.25)` with steps `+1.5 x`, `-2 y`, `+3 z` is
/// the RAS affine `ritk_affine` = `[[-1.5, 0, 0, 0.4], [0, 2, 0, 10.3],
/// [0, 0, 3, 5.25]]`; `mat` subtracts each row's step sum from its
/// translation, `(0.4 + 1.5, 10.3 - 2, 5.25 - 3)`, and `M` is `mat` with its
/// first row negated, as nibabel's `np.dot` computes them.
#[test]
fn an_off_grid_origin_round_trips_through_the_compute_writer() -> Result<()> {
    let directory = tempdir()?;
    let path = directory.path().join("off-grid.hdr");
    let values: Vec<f32> = (0..24u8).map(f32::from).collect();
    let image = make_image(
        values.clone(),
        [2, 3, 4],
        Point::new(OFF_GRID),
        Spacing::new(SPACING),
        &SequentialBackend,
    )?;
    write_analyze(&path, &image, &SequentialBackend)?;

    let loaded = read_analyze(&path, &SequentialBackend)?;
    assert_eq!(
        loaded.origin().to_array().map(f64::to_bits),
        OFF_GRID.map(f64::to_bits)
    );
    assert_eq!(loaded.spacing().to_array(), SPACING);
    assert_eq!(*loaded.direction(), analyze_direction());
    assert_eq!(loaded.data_slice()?, values.as_slice());

    let variables = level4_variables(&std::fs::read(path.with_extension("mat"))?);
    let names: Vec<&str> = variables.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(names, ["M", "mat", "ritk_affine"]);
    let ras = [
        [-1.5, 0.0, 0.0, 0.4],
        [0.0, 2.0, 0.0, 10.3],
        [0.0, 0.0, 3.0, 5.25],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let mat = [
        [-1.5, 0.0, 0.0, 0.4 + 1.5],
        [0.0, 2.0, 0.0, 10.3 - 2.0],
        [0.0, 0.0, 3.0, 5.25 - 3.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let mut m = mat;
    m[0] = [1.5, 0.0, 0.0, -0.4 - 1.5];
    for ((name, actual), expected) in variables.iter().zip([m, mat, ras]) {
        assert_eq!(
            actual.map(|row| row.map(f64::to_bits)),
            expected.map(|row| row.map(f64::to_bits)),
            "{name} is nibabel's, bit for bit"
        );
    }

    // The header keeps the nearest whole voxel: round(-origin / step) + 1
    // with steps (1.5, -2, 3).
    assert_eq!(originator(&path)?, [1, -4, -1]);
    std::fs::remove_file(path.with_extension("mat"))?;
    let header_only = read_analyze(&path, &SequentialBackend)?;
    assert_eq!(
        header_only.origin().to_array().map(f64::to_bits),
        [0.0, -10.0, 6.0].map(f64::to_bits),
        "originator 1 is +0.0, not -0.0"
    );
    Ok(())
}

/// A sidecar written by nibabel for the SPM MNI 2 mm template places voxel 0
/// where the header-only reading of `originator = 46 64 37` does
/// (`spm_originator.rs`), whichever variable the reader takes: RAS
/// `(90, -126, -72)`, LPS `(-90, 126, -72)` (#1675). The header's own 1 mm
/// `pixdim` and zero originator are overridden.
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
        assert_eq!(image.origin().to_array(), [-90.0, 126.0, -72.0]);
        assert_eq!(image.spacing().to_array(), [2.0; 3]);
        assert_eq!(*image.direction(), analyze_direction());
    }
    Ok(())
}

/// An oblique nibabel `mat` sets the direction: file X steps 2 mm along
/// (0.6, 0.8, 0) and file Y 3 mm along (-0.8, 0.6, 0) in RITK's LPS world,
/// so `mat`, which is RAS, negates the first two rows.
#[test]
fn an_oblique_sidecar_sets_spacing_and_direction() -> Result<()> {
    let ritk = [
        [1.2, -2.4, 0.0, 10.0],
        [1.6, 1.8, 0.0, 20.0],
        [0.0, 0.0, 4.0, 30.0],
    ];
    let mut mat = [[0.0, 0.0, 0.0, 1.0]; 4];
    for (row, line) in ritk.iter().enumerate() {
        let sign = if row < 2 { -1.0 } else { 1.0 };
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
        (
            nibabel_mat(
                &[(
                    "mat",
                    [
                        [-2.0, -2.0, 0.0, 6.0],
                        [0.0, 0.0, 4.0, -6.0],
                        [0.0, 0.0, 0.0, -16.0],
                        [0.0, 0.0, 0.0, 1.0],
                    ],
                )],
                false,
            ),
            "singular",
        ),
    ] {
        std::fs::write(path.with_extension("mat"), bytes)?;
        let error = read_analyze(&path, &SequentialBackend).expect_err("invalid sidecar");
        assert!(format!("{error:#}").contains(expected), "{error:#}");
    }
    Ok(())
}

/// An oblique direction is written exactly to the sidecar; the voxels are
/// relabeled onto the nearest file axes, so the header's whole-voxel origin
/// puts world zero at the voxel nearest it.
#[test]
fn an_oblique_image_round_trips_through_the_sidecar() -> Result<()> {
    let (sin, cos) = 20_f64.to_radians().sin_cos();
    // 20 degrees from `analyze_direction` about z, so no voxel moves.
    let direction = Direction::from_rows([[0.0, sin, cos], [0.0, -cos, sin], [1.0, 0.0, 0.0]]);
    let origin = Point::new([-7.0, 3.0, 12.0]);
    let image = Image::from_flat_on(
        (0..24u8).map(f32::from).collect(),
        [2, 3, 4],
        origin,
        Spacing::new([3.0, 2.0, 1.5]),
        direction,
        &SequentialBackend,
    )?;
    let directory = tempdir()?;
    let path = directory.path().join("oblique.hdr");
    write_analyze(&path, &image, &SequentialBackend)?;

    let loaded = read_analyze(&path, &SequentialBackend)?;
    assert_eq!(loaded.shape(), [2, 3, 4]);
    assert_eq!(loaded.data_slice()?, image.data_slice()?);
    for (actual, expected) in loaded
        .origin()
        .to_array()
        .into_iter()
        .zip(origin.to_array())
    {
        assert_close(actual, expected);
    }
    for (actual, expected) in loaded.spacing().to_array().into_iter().zip([3.0, 2.0, 1.5]) {
        assert_close(actual, expected);
    }
    for (actual, expected) in loaded.direction().iter().zip(direction.iter()) {
        assert_close(*actual, *expected);
    }

    // World zero sits at file index (x, y, z) = (3.70…, 2.61…, -4): file X
    // steps 1.5 along (cos, sin) and file Y 2 along (sin, -cos) from (-7, 3),
    // so the header stores round(index) + 1.
    let x = (7.0 * cos - 3.0 * sin) / 1.5;
    let y = (7.0 * sin + 3.0 * cos) / 2.0;
    assert_eq!(
        originator(&path)?,
        [x, y, -4.0].map(|index| index.round() as i16 + 1)
    );
    Ok(())
}

/// An origin beyond the `originator` range saturates the header and still
/// reads back exactly from the sidecar.
#[test]
fn an_origin_beyond_the_originator_range_saturates_the_header() -> Result<()> {
    let directory = tempdir()?;
    let path = directory.path().join("far.hdr");
    // File Y steps -y, so a large +y origin puts world zero beyond +i16::MAX.
    let origin = Point::new([0.0, f64::from(i16::MAX) + 10.0, 1e6]);
    let image = make_image(
        vec![1.0],
        [1, 1, 1],
        origin,
        Spacing::new([1.0; 3]),
        &SequentialBackend,
    )?;
    write_analyze(&path, &image, &SequentialBackend)?;
    assert_eq!(originator(&path)?, [1, i16::MAX, i16::MIN]);
    assert_eq!(*read_analyze(&path, &SequentialBackend)?.origin(), origin);
    Ok(())
}
