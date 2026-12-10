//! The SPM originator: the 1-based voxel of world zero, on read and write.

use anyhow::Result;
use coeus_core::SequentialBackend;
use ritk_spatial::{Point, Spacing};
use tempfile::tempdir;

use super::{analyze_header, make_image, write_analyze_fixture};
use crate::codec::write_le;
use crate::{read_analyze, write_analyze, DT_FLOAT};

/// The SPM MNI152 2 mm template header (issue #1190): `originator = 46 64 37`
/// is the 1-based voxel of world zero, so 0-based voxel (45, 63, 36) sits at
/// the origin and voxel 0 at `-(originator - 1) * 2` = (-90, -126, -72) mm,
/// as nibabel `Spm99AnalyzeHeader.get_origin_affine` gives.
#[test]
fn spm_originator_is_the_one_based_voxel_of_world_zero() -> Result<()> {
    let directory = tempdir()?;
    let path = directory.path().join("mni.hdr");
    let mut header = analyze_header(DT_FLOAT, 32, [2, 2, 2]);
    for offset in [80, 84, 88] {
        write_le::<f32>(&mut header, offset, 2.0);
    }
    for (offset, value) in [(253, 46_i16), (255, 64), (257, 37)] {
        write_le::<i16>(&mut header, offset, value);
    }
    let payload: Vec<u8> = [0.0_f32; 8]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    write_analyze_fixture(&path, &header, &payload)?;

    let image = read_analyze(&path, &SequentialBackend)?;
    assert_eq!(*image.origin(), Point::new([-90.0, -126.0, -72.0]));

    // Writing it back stores the same SPM originator.
    let out = directory.path().join("again.hdr");
    write_analyze(&out, &image, &SequentialBackend)?;
    let written = std::fs::read(&out)?;
    let originator = [253, 255, 257].map(|offset| crate::codec::read_le::<i16>(&written, offset));
    assert_eq!(originator, [46, 64, 37]);
    Ok(())
}

/// An origin whose SPM originator would be all zeros (unset) is refused
/// rather than silently read back as a zero origin.
#[test]
fn origin_encoding_as_unset_originator_is_refused() -> Result<()> {
    let directory = tempdir()?;
    let path = directory.path().join("unset.hdr");
    let spacing = Spacing::new([2.0, 2.0, 2.0]);
    let image = make_image(
        vec![0.0; 8],
        [2, 2, 2],
        Point::new([2.0, 2.0, 2.0]),
        spacing,
        &SequentialBackend,
    )?;
    let error = write_analyze(&path, &image, &SequentialBackend).unwrap_err();
    assert!(error.to_string().contains("unset"), "{error:#}");
    Ok(())
}
