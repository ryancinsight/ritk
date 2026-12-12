//! MetaIO header grammar (issue #1197): key separators, field synonyms,
//! optional geometry defaults and `HeaderSize`.
use anyhow::Result;
use coeus_core::SequentialBackend;
use ritk_spatial::{Direction, Point, Spacing};
use tempfile::tempdir;

/// Write a 2×1×1 `MET_UCHAR` `.mha` whose header lines are `lines`.
fn write_uchar_mha(path: &std::path::Path, lines: &[&str]) -> Result<()> {
    use std::io::Write;
    let mut f = std::fs::File::create(path)?;
    writeln!(f, "ObjectType = Image\nNDims = 3\nDimSize = 2 1 1")?;
    for line in lines {
        writeln!(f, "{line}")?;
    }
    writeln!(f, "ElementType = MET_UCHAR\nElementDataFile = LOCAL")?;
    f.write_all(&[7, 9])?;
    Ok(())
}

/// MetaIO ends a key at `=` or `:` with optional whitespace, and reads
/// `Rotation` / `Orientation` as `TransformMatrix`: every spelling yields the
/// same x↔y-swapped direction, never a silent identity.
#[test]
fn orientation_synonyms_and_separators_all_set_the_direction() -> Result<()> {
    let dir = tempdir()?;
    let reference = dir.path().join("reference.mha");
    write_uchar_mha(&reference, &["TransformMatrix = 0 1 0 1 0 0 0 0 1"])?;
    let expected = *crate::read_metaimage(&reference, &SequentialBackend)?.direction();
    assert_ne!(expected, Direction::identity());

    for line in [
        "Rotation = 0 1 0 1 0 0 0 0 1",
        "Orientation = 0 1 0 1 0 0 0 0 1",
        "TransformMatrix=0 1 0 1 0 0 0 0 1",
        "TransformMatrix: 0 1 0 1 0 0 0 0 1",
        "  TransformMatrix   =   0 1 0 1 0 0 0 0 1",
    ] {
        let path = dir.path().join("variant.mha");
        write_uchar_mha(&path, &[line])?;
        let image = crate::read_metaimage(&path, &SequentialBackend)?;
        assert_eq!(*image.direction(), expected, "{line}");
        assert_eq!(image.data_slice()?, &[7.0, 9.0], "{line}");
    }
    Ok(())
}

/// `Origin` / `Position` are `Offset`, and the optional `Offset` and
/// `ElementSpacing` default to 0 and 1 (or `ElementSize`).
#[test]
fn origin_synonyms_and_optional_geometry_fields() -> Result<()> {
    let dir = tempdir()?;
    let path = dir.path().join("origin.mha");

    write_uchar_mha(&path, &["Origin = -90 -126 -72", "ElementSpacing = 2 2 2"])?;
    let image = crate::read_metaimage(&path, &SequentialBackend)?;
    assert_eq!(*image.origin(), Point::new([-90.0, -126.0, -72.0]));

    write_uchar_mha(&path, &["Position = 1 2 3"])?;
    let image = crate::read_metaimage(&path, &SequentialBackend)?;
    assert_eq!(*image.origin(), Point::new([1.0, 2.0, 3.0]));
    assert_eq!(*image.spacing(), Spacing::new([1.0, 1.0, 1.0]));

    write_uchar_mha(&path, &[])?;
    let image = crate::read_metaimage(&path, &SequentialBackend)?;
    assert_eq!(*image.origin(), Point::new([0.0, 0.0, 0.0]));
    // An absent matrix is the file-axis identity.
    assert_eq!(*image.direction(), ritk_image::file_axes_direction());

    // `ElementSize` stands in for a missing `ElementSpacing` (file X, Y, Z;
    // RITK spacing is per tensor axis Z, Y, X).
    write_uchar_mha(&path, &["ElementSize = 0.5 2 4"])?;
    let image = crate::read_metaimage(&path, &SequentialBackend)?;
    assert_eq!(*image.spacing(), Spacing::new([4.0, 2.0, 0.5]));
    Ok(())
}

/// `HeaderSize = N` skips a preamble at the start of a detached data file;
/// `HeaderSize = -1` takes the data from the end of it.
#[test]
fn header_size_locates_detached_data() -> Result<()> {
    use std::io::Write;
    let dir = tempdir()?;
    let raw = dir.path().join("wrapped.raw");
    let mut bytes = vec![0xAB_u8; 16];
    bytes.extend_from_slice(&[7, 9]);
    std::fs::write(&raw, &bytes)?;

    for header_size in ["16", "-1"] {
        let mhd = dir.path().join("wrapped.mhd");
        let mut f = std::fs::File::create(&mhd)?;
        writeln!(f, "ObjectType = Image\nNDims = 3\nDimSize = 2 1 1")?;
        writeln!(f, "HeaderSize = {header_size}")?;
        writeln!(f, "ElementType = MET_UCHAR\nElementDataFile = wrapped.raw")?;
        drop(f);
        let image = crate::read_metaimage(&mhd, &SequentialBackend)?;
        assert_eq!(
            image.data_slice()?,
            &[7.0, 9.0],
            "HeaderSize = {header_size}"
        );
    }
    Ok(())
}
