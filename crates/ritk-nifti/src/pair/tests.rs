use crate::{read_nifti, read_nifti_from_bytes, write_nifti_labels, NiftiDocument};
use anyhow::Result;
use coeus_core::SequentialBackend;
use std::fs;
use std::path::Path;

fn fixture(path: &Path) -> Result<()> {
    write_nifti_labels(
        path,
        &[42],
        [1; 3],
        [0.; 3],
        [1.; 3],
        [1., 0., 0., 0., 1., 0., 0., 0., 1.],
    )
}

#[test]
fn reject_invalid_pair_framing() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let hdr = dir.path().join("x.hdr");
    let img = hdr.with_extension("img");
    fixture(&img)?;
    let original = fs::read(&hdr)?;
    assert!(read_nifti_from_bytes(&original, &SequentialBackend).is_err());
    for offset in [-1., 0.5, f32::INFINITY, f32::NAN, 1., 1e30] {
        let mut bytes = original.clone();
        bytes[108..112].copy_from_slice(&offset.to_le_bytes());
        fs::write(&hdr, bytes)?;
        assert!(NiftiDocument::read(&hdr).is_err());
    }
    for magic in [*b"n+1\0", [0; 4]] {
        let mut bytes = original.clone();
        bytes[344..348].copy_from_slice(&magic);
        fs::write(&hdr, bytes)?;
        assert!(read_nifti(&img, &SequentialBackend).is_err());
    }
    fs::write(&hdr, original)?;
    fs::write(&img, [0; 3])?;
    assert!(read_nifti(&hdr, &SequentialBackend).is_err());
    fs::remove_file(&img)?;
    assert!(NiftiDocument::read(&hdr).is_err());
    Ok(())
}

#[test]
fn pair_write_conflicts_and_gzip_integrity() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let hdr = dir.path().join("x.hdr.gz");
    let img = dir.path().join("x.img.gz");
    fixture(&hdr)?;
    let before = fs::read(&img)?;
    assert!(fixture(&img).is_err());
    assert!(fixture(&dir.path().join("x.hdr")).is_err());
    assert_eq!(fs::read(&img)?, before);
    for path in [&hdr, &img] {
        let bytes = fs::read(path)?;
        fs::write(path, &bytes[..bytes.len() - 1])?;
        assert!(NiftiDocument::read(&hdr).is_err());
        fs::write(path, bytes)?;
    }
    NiftiDocument::read(&img)?;
    Ok(())
}
