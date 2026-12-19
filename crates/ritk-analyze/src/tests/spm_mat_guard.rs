//! `ritk_affine` counts only while it is the exact form of the sidecar's
//! `mat`: SPM and nibabel rewrite `mat` and ignore it (#1670).

use anyhow::Result;
use coeus_core::SequentialBackend;
use ritk_codecs::{write_mat4, ByteOrder, MatArray};
use ritk_spatial::{Point, Spacing};
use tempfile::tempdir;

use super::spm_mat::{level4_variables, nibabel_mat};
use super::{analyze_header, make_image, write_analyze_fixture};
use crate::{read_analyze, write_analyze, DT_FLOAT};

/// A tool that rewrites `mat` (SPM's reorient, nibabel's `set_qform`) and
/// keeps every other variable leaves a stale `ritk_affine` behind: the
/// geometry comes from the new `mat`.
///
/// The pair is written with LPS voxel 0 at `(-0.4, -10.3, 5.25)` and file X
/// stepping 1.5 mm, so `mat`'s RAS x translation is `0.4 + 1.5 = 1.9`. The
/// new `mat` moves it to `11.5`, so voxel 0 is RAS x `11.5 - 1.5 = 10`,
/// LPS x `-10`; the other rows are unchanged.
#[test]
fn a_rewritten_mat_overrides_a_stale_ritk_affine() -> Result<()> {
    let directory = tempdir()?;
    let path = directory.path().join("rewritten.hdr");
    let image = make_image(
        vec![0.0; 24],
        [2, 3, 4],
        Point::new([-0.4, -10.3, 5.25]),
        Spacing::new([3.0, 2.0, 1.5]),
        &SequentialBackend,
    )?;
    write_analyze(&path, &image, &SequentialBackend)?;

    let mut variables = level4_variables(&std::fs::read(path.with_extension("mat"))?);
    let names: Vec<&str> = variables.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(names, ["M", "mat", "ritk_affine"]);
    variables[1].1[0][3] = 11.5;
    let rewritten: Vec<(&str, [[f64; 4]; 4])> = variables
        .iter()
        .map(|(name, rows)| (name.as_str(), *rows))
        .collect();
    std::fs::write(path.with_extension("mat"), nibabel_mat(&rewritten, false))?;

    let loaded = read_analyze(&path, &SequentialBackend)?;
    let origin = loaded.origin().to_array();
    assert_eq!(origin[0], -10.0, "x comes from the new mat");
    for (actual, expected) in origin[1..].iter().zip([-10.3, 5.25]) {
        assert!((actual - expected).abs() <= 1e-12, "{origin:?}");
    }
    assert_eq!(loaded.spacing().to_array(), [3.0, 2.0, 1.5]);
    Ok(())
}

/// A `ritk_affine` that is not a 4 × 4 affine, or holds a NaN, is ignored
/// and `mat` gives the geometry. By hand: `mat` with steps `(-2, 3, 4)` and
/// 1-based translation `(6, -6, -16)` puts voxel 0 at RAS
/// `(6 - 2, -6 + 3, -16 + 4) = (4, -3, -12)`, LPS `(-4, 3, -12)`.
#[test]
fn a_malformed_ritk_affine_falls_back_to_mat() -> Result<()> {
    let mat = [
        [-2.0, 0.0, 0.0, 6.0],
        [0.0, 3.0, 0.0, -6.0],
        [0.0, 0.0, 4.0, -16.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let column_major = |rows: &[[f64; 4]]| -> Vec<f64> {
        (0..4)
            .flat_map(|col| rows.iter().map(move |row| row[col]))
            .collect()
    };
    let mut nan = mat;
    nan[0][3] = f64::NAN;
    let mut not_affine = mat;
    not_affine[3] = [0.0, 0.0, 1.0, 1.0];
    let malformed = [
        MatArray::matrix("ritk_affine", 3, 4, column_major(&mat[..3]))?,
        MatArray::matrix("ritk_affine", 4, 4, column_major(&nan))?,
        MatArray::matrix("ritk_affine", 4, 4, column_major(&not_affine))?,
    ];

    let directory = tempdir()?;
    let path = directory.path().join("malformed.hdr");
    write_analyze_fixture(
        &path,
        &analyze_header(DT_FLOAT, 32, [1, 1, 1]),
        &0.0_f32.to_le_bytes(),
    )?;
    for exact in malformed {
        let dims = exact.dims().to_vec();
        let sidecar = write_mat4(
            &[MatArray::matrix("mat", 4, 4, column_major(&mat))?, exact],
            ByteOrder::LeastSignificantByteFirst,
        )?;
        std::fs::write(path.with_extension("mat"), sidecar)?;
        let image = read_analyze(&path, &SequentialBackend)?;
        assert_eq!(image.origin().to_array(), [-4.0, 3.0, -12.0], "{dims:?}");
        assert_eq!(image.spacing().to_array(), [4.0, 3.0, 2.0], "{dims:?}");
    }
    Ok(())
}
