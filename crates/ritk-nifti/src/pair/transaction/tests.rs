use super::*;
use crate::{write_nifti_labels, NiftiDocument};
use tempfile::tempdir;

fn fixture(path: &Path, value: u32) -> Result<NiftiDocument> {
    write_nifti_labels(
        path,
        &[value],
        [1; 3],
        [value as f32, 0., 0.],
        [1.; 3],
        [1., 0., 0., 0., 1., 0., 0., 0., 1.],
    )?;
    Ok(NiftiDocument::read(path)?)
}

#[test]
fn publication_failure_preserves_existing_members() -> Result<()> {
    let dir = tempdir()?;
    let pair = Pair::at(&dir.path().join("scan.hdr")).expect("pair");
    fixture(&pair.header, 3)?;
    let header = fs::read(&pair.header)?;
    let image = fs::read(&pair.image)?;
    let result = pair.publish(
        &header,
        |out| {
            out.write_all(&[99])?;
            anyhow::bail!("injected payload failure")
        },
        true,
    );
    let error = result.expect_err("injected writer failure must abort publication");
    assert_eq!(error.to_string(), "injected payload failure");
    assert_eq!(fs::read(&pair.header)?, header);
    assert_eq!(fs::read(&pair.image)?, image);
    assert!(!Journal::new(&pair).dir.exists());
    Ok(())
}

#[test]
fn recover_all_interrupted_replacement_boundaries() -> Result<()> {
    for step in 0..=4 {
        let dir = tempdir()?;
        let pair = Pair::at(&dir.path().join("scan.hdr.gz")).expect("pair");
        let old = fixture(&pair.header, 3)?;
        let new = fixture(&dir.path().join("next.hdr.gz"), 7)?;
        let journal = Journal::new(&pair);
        journal.begin()?;
        fs::copy(dir.path().join("next.hdr.gz"), &journal.header)?;
        fs::copy(dir.path().join("next.img.gz"), &journal.image)?;
        File::create_new(journal.marker(true))?;
        for (from, to) in [
            (&pair.header, &journal.old_header),
            (&pair.image, &journal.old_image),
            (&journal.image, &pair.image),
            (&journal.header, &pair.header),
        ]
        .into_iter()
        .take(step)
        {
            fs::rename(from, to)?;
        }
        assert!(NiftiDocument::read(&pair.image).is_err());
        assert!(NiftiDocument::recover_pair(&pair.header, plain(&pair.image)).is_err());
        for _ in 0..2 {
            NiftiDocument::recover_pair(&pair.header, &pair.image)?;
        }
        let expected = if step == 4 { new } else { old };
        assert_eq!(NiftiDocument::read(&pair.image)?, expected);
        assert!(!journal.dir.exists());
    }
    Ok(())
}

#[test]
fn incomplete_creation_is_removed() -> Result<()> {
    let dir = tempdir()?;
    let pair = Pair::at(&dir.path().join("scan.hdr")).expect("pair");
    let journal = Journal::new(&pair);
    journal.begin()?;
    fs::write(&journal.header, [0])?;
    File::create_new(journal.marker(false))?;
    fs::write(&pair.image, [1])?;
    pair.recover()?;
    assert!(!pair.image.exists());
    assert!(!pair.header.exists());
    let restored = fixture(&pair.header, 17)?;
    assert_eq!(restored.sample_bytes(), &17_u32.to_le_bytes());
    assert_eq!(NiftiDocument::read(&pair.image)?, restored);
    Ok(())
}

#[test]
fn readers_observe_only_complete_generations() -> Result<()> {
    let dir = tempdir()?;
    let old = fixture(&dir.path().join("old.nii"), 1)?;
    let new = fixture(&dir.path().join("new.nii"), 2)?;
    let hdr = dir.path().join("scan.hdr.gz");
    let img = dir.path().join("scan.img");
    old.write_pair(&hdr, &img)?;
    let gate = std::sync::Barrier::new(2);
    std::thread::scope(|scope| -> Result<()> {
        let reader = scope.spawn(|| -> Result<()> {
            gate.wait();
            for _ in 0..64 {
                let actual = NiftiDocument::read(&img)?;
                assert!(actual == old || actual == new);
            }
            Ok(())
        });
        gate.wait();
        for generation in [&new, &old, &new, &old, &new] {
            generation.replace_pair(&hdr, &img)?;
        }
        reader.join().expect("reader thread")
    })?;
    assert_eq!(NiftiDocument::read(hdr)?, new);
    Ok(())
}

#[cfg(unix)]
#[test]
fn create_never_replaces_dangling_links() -> Result<()> {
    let dir = tempdir()?;
    let path = dir.path().join("scan.img");
    std::os::unix::fs::symlink("absent", &path)?;
    assert!(fixture(&path, 1).is_err());
    assert_eq!(fs::read_link(&path)?, Path::new("absent"));
    assert!(!path.with_extension("hdr").exists());
    Ok(())
}

#[test]
fn inconsistent_publication_retains_backups() -> Result<()> {
    let dir = tempdir()?;
    let pair = Pair::at(&dir.path().join("scan.hdr")).expect("pair");
    let old = fixture(&pair.header, 4)?;
    let journal = Journal::new(&pair);
    journal.begin()?;
    File::create_new(journal.marker(true))?;
    fs::rename(&pair.header, &journal.old_header)?;
    fs::rename(&pair.image, &journal.old_image)?;
    fs::write(&journal.header, [0])?;
    fs::write(&pair.header, [1])?;
    assert!(pair.recover().is_err());
    fs::write(&pair.image, [2])?;
    assert!(pair.recover().is_err());
    assert!(journal.old_header.is_file() && journal.old_image.is_file());
    fs::remove_file(&pair.header)?;
    pair.recover()?;
    assert_eq!(NiftiDocument::read(pair.image)?, old);
    Ok(())
}
