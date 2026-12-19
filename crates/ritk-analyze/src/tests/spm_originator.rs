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
/// the origin. nibabel `Spm99AnalyzeHeader.get_origin_affine` puts voxel 0 at
/// RAS `-(originator - 1) * (-2, 2, 2)` = (90, -126, -72) mm, which is LPS
/// (-90, 126, -72): posterior, inside the MNI box (#1675).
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
    assert_eq!(*image.origin(), Point::new([-90.0, 126.0, -72.0]));

    // Writing it back stores the same SPM originator.
    let out = directory.path().join("again.hdr");
    write_analyze(&out, &image, &SequentialBackend)?;
    let written = std::fs::read(&out)?;
    let originator = [253, 255, 257].map(|offset| crate::codec::read_le::<i16>(&written, offset));
    assert_eq!(originator, [46, 64, 37]);
    Ok(())
}

/// An origin whose nearest SPM originator is all zeros, which readers take as
/// unset, moves the one axis that costs least by a voxel; the `.mat` sidecar
/// still reads back the exact origin.
#[test]
fn origin_rounding_to_an_unset_originator_moves_one_axis() -> Result<()> {
    let directory = tempdir()?;
    let path = directory.path().join("unset.hdr");
    let origin = Point::new([2.0, -2.0, 2.6]);
    let image = make_image(
        vec![0.0; 8],
        [2, 2, 2],
        origin,
        Spacing::new([2.0, 2.0, 2.0]),
        &SequentialBackend,
    )?;
    write_analyze(&path, &image, &SequentialBackend)?;

    // round(-origin / step) + 1 with steps (2, -2, 2) is (0, 0, 0); z is
    // furthest from its rounding (-1.3 against -1), so it moves to -1,
    // voxel 0 at z = 4 mm.
    let written = std::fs::read(&path)?;
    let originator = [253, 255, 257].map(|offset| crate::codec::read_le::<i16>(&written, offset));
    assert_eq!(originator, [0, 0, -1]);
    assert_eq!(*read_analyze(&path, &SequentialBackend)?.origin(), origin);

    std::fs::remove_file(path.with_extension("mat"))?;
    assert_eq!(
        *read_analyze(&path, &SequentialBackend)?.origin(),
        Point::new([2.0, -2.0, 4.0])
    );
    Ok(())
}
