//! Upper-case pairs: `NAME.HDR` goes with `NAME.IMG` and `NAME.MAT`, as
//! SPM's `read_extras` and nibabel name the members.

use anyhow::Result;
use coeus_core::SequentialBackend;
use ritk_spatial::{Point, Spacing};
use std::path::Path;
use tempfile::tempdir;

use super::spm_mat::nibabel_mat;
use super::{analyze_header, make_image, write_analyze_fixture};
use crate::codec::sibling;
use crate::{read_analyze, write_analyze, DT_FLOAT};

#[test]
fn members_follow_the_case_of_the_given_extension() {
    for (given, expected) in [
        ("brain.HDR", "brain.MAT"),
        ("brain.IMG", "brain.MAT"),
        ("brain.hdr", "brain.mat"),
        ("brain.Hdr", "brain.mat"),
        ("brain", "brain.mat"),
    ] {
        assert_eq!(sibling(Path::new(given), "mat"), Path::new(expected));
    }
}

/// A hand-built `NAME.HDR`/`NAME.IMG` pair reads its geometry from
/// `NAME.MAT`, through either member: the nibabel MNI `mat` puts voxel 0 at
/// RAS `(92 - 2, -128 + 2, -74 + 2) = (90, -126, -72)`, LPS
/// `(-90, 126, -72)`, against the header's zero originator.
#[test]
fn an_upper_case_pair_reads_its_upper_case_sidecar() -> Result<()> {
    let directory = tempdir()?;
    let path = directory.path().join("MNI.HDR");
    write_analyze_fixture(
        &path,
        &analyze_header(DT_FLOAT, 32, [1, 1, 1]),
        &0.0_f32.to_le_bytes(),
    )?;
    std::fs::rename(path.with_extension("img"), path.with_extension("IMG"))?;
    let mat = [
        [-2.0, 0.0, 0.0, 92.0],
        [0.0, 2.0, 0.0, -128.0],
        [0.0, 0.0, 2.0, -74.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    std::fs::write(
        path.with_extension("MAT"),
        nibabel_mat(&[("mat", mat)], false),
    )?;

    for member in ["HDR", "IMG"] {
        let image = read_analyze(path.with_extension(member), &SequentialBackend)?;
        assert_eq!(image.origin().to_array(), [-90.0, 126.0, -72.0], "{member}");
        assert_eq!(image.spacing().to_array(), [2.0; 3], "{member}");
    }
    Ok(())
}

/// Writing `NAME.HDR` writes `NAME.IMG` and `NAME.MAT`, so the pair reads
/// back with its exact origin between voxels.
#[test]
fn writing_an_upper_case_pair_names_every_member_in_upper_case() -> Result<()> {
    let directory = tempdir()?;
    let path = directory.path().join("OFF.HDR");
    let origin = Point::new([-0.4, -10.3, 5.25]);
    let image = make_image(
        vec![0.0; 8],
        [2, 2, 2],
        origin,
        Spacing::new([3.0, 2.0, 1.5]),
        &SequentialBackend,
    )?;
    write_analyze(&path, &image, &SequentialBackend)?;

    let mut names: Vec<String> = std::fs::read_dir(directory.path())?
        .map(|entry| Ok(entry?.file_name().to_string_lossy().into_owned()))
        .collect::<Result<_>>()?;
    names.sort();
    assert_eq!(names, ["OFF.HDR", "OFF.IMG", "OFF.MAT"]);
    assert_eq!(*read_analyze(&path, &SequentialBackend)?.origin(), origin);
    Ok(())
}
