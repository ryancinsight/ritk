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
    let mut padded = original.clone();
    padded[108..112].copy_from_slice(&3_f32.to_le_bytes());
    fs::write(&hdr, padded)?;
    fs::write(&img, [1, 2, 3, 42, 0, 0, 0])?;
    assert_eq!(NiftiDocument::read(&img)?.sample_bytes(), &[42, 0, 0, 0]);
    fs::write(&hdr, original)?;
    fs::write(&img, [0; 3])?;
    assert!(read_nifti(&hdr, &SequentialBackend).is_err());
    fs::remove_file(&img)?;
    assert!(NiftiDocument::read(&hdr).is_err());
    let Err(missing) = read_nifti(&hdr, &SequentialBackend) else {
        anyhow::bail!("accepted missing payload");
    };
    assert_eq!(missing.chain().count(), 1);
    assert_eq!(missing.to_string(), "Failed to read NIfTI file");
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

#[test]
fn uppercase_pair_opens_from_either_member() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let hdr = dir.path().join("multi.part.HDR.GZ");
    let img = dir.path().join("multi.part.IMG.GZ");
    fixture(&hdr)?;
    let doc = NiftiDocument::read(&img)?;
    assert_eq!(
        doc.sample_bytes(),
        NiftiDocument::read(&hdr)?.sample_bytes()
    );
    let mixed = dir.path().join("mixed.HDR.GZ");
    let raw = dir.path().join("mixed.IMG");
    doc.write_pair(&mixed, &raw)?;
    assert_eq!(doc.sample_bytes(), NiftiDocument::read(raw)?.sample_bytes());
    Ok(())
}

#[test]
fn orphan_must_not_borrow_another_pairs_header() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let raw = dir.path().join("scan.HdR");
    let compressed = dir.path().join("other.ImG.gz");
    fixture(&raw)?;
    fixture(&compressed)?;
    let orphan = dir.path().join("scan.ImG.gz");
    fs::rename(compressed, &orphan)?;
    assert!(NiftiDocument::read(orphan).is_err());
    NiftiDocument::read(raw)?;
    Ok(())
}

#[test]
fn duplicate_gzip_spellings_cannot_supply_a_mixed_companion() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let first = dir.path().join("scan.img.gz");
    let other = dir.path().join("scan.img.GZ");
    fixture(&first)?;
    if other.try_exists()? {
        // Both spellings resolve to one file on a case-insensitive volume.
        NiftiDocument::read(other)?;
        return Ok(());
    }
    fs::copy(&first, &other)?;
    assert!(NiftiDocument::read(&other).is_err());
    NiftiDocument::read(&first)?;
    let raw = dir.path().join("scan.hdr");
    fs::remove_file(dir.path().join("scan.hdr.gz"))?;
    fixture(&dir.path().join("new.hdr"))?;
    fs::rename(dir.path().join("new.hdr"), &raw)?;
    assert!(NiftiDocument::read(raw).is_err());
    Ok(())
}
