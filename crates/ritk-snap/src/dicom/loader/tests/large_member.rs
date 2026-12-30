//! Exercise both catalog APIs and the viewer without changing process settings.
use super::super::{
    disk_budget, load_dicom_volume, load_volume_from_series_uid, scan_folder_for_series,
};
use super::fixtures::{write_multiframe, MULTIFRAME_SERIES_UID as UID};
use anyhow::{Context, Result};
use ritk_io::{DicomReadBudget, DicomStudyCatalog};
use std::io::{Seek, SeekFrom, Write};

#[test]
fn exact_member_and_first_excess_reach_the_same_catalog_checks() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let (name, bytes) = write_multiframe(dir.path(), 2, None)?;
    let path = dir.path().join(name);
    let mut parser = disk_budget().parser();
    parser.max_alloc_bytes = bytes.len();
    let budget = DicomReadBudget::try_new_with_max_instances(parser, bytes.len(), 1024, 1)?;
    let rows = DicomStudyCatalog::display_entries_with_budget(dir.path(), &budget)?;
    let mut events = 0;
    assert_eq!(
        rows,
        DicomStudyCatalog::display_entries_with_progress_and_budget(
            dir.path(),
            &budget,
            |_, _, frames| {
                assert_eq!(frames, Some(2));
                events += 1;
                Ok(())
            }
        )?
    );
    assert_eq!(events, 1);
    let metadata = ritk_io::read_dicom_display_metadata_with_budget(&path, UID, &budget)?;
    assert!(metadata.slices[0].part10_bytes.is_none());
    assert!(ritk_io::read_dicom_display_metadata_with_budget(&path, "1.2.3", &budget).is_err());
    let owned = bytes.clone();
    let ptr = owned.as_ptr();
    let strict =
        ritk_io::scan_dicom_part10_owned_with_budget(vec![("input.dcm".into(), owned)], &budget)?;
    assert_eq!(
        strict.metadata.slices[0]
            .part10_bytes
            .as_ref()
            .context("retained")?
            .as_ptr(),
        ptr
    );
    let selected =
        ritk_io::scan_dicom_stack_from_files_with_budget(&rows[0].file_paths, &path, &budget)?;
    assert_eq!(
        selected.metadata.slices[0].part10_bytes.as_deref(),
        Some(bytes.as_slice())
    );
    let mut append = std::fs::OpenOptions::new().append(true).open(&path)?;
    append.write_all(&[0])?;
    let err = DicomStudyCatalog::display_entries_with_budget(dir.path(), &budget)
        .expect_err("oversized member");
    assert!(format!("{err:#}").contains("exceeds parse budget"));
    assert!(
        DicomStudyCatalog::visit_display_entries_with_budget(dir.path(), &budget, |_| {
            panic!("oversize input was published")
        })
        .is_err()
    );
    assert!(
        ritk_io::scan_dicom_stack_from_files_with_budget(&rows[0].file_paths, &path, &budget)
            .is_err()
    );
    Ok(())
}

#[test]
#[ignore = "large native import qualification, run serially"]
fn large_native_multiframe_open_and_reload() -> Result<()> {
    const PLANES: usize = 257;
    const SIDE: usize = 512;
    const SAMPLES: usize = PLANES * SIDE * SIDE;
    let dir = tempfile::tempdir()?;
    // Expand only the synthetic fixture. Preserve its calibration and orientation.
    let (name, mut bytes) = write_multiframe(dir.path(), 2, None)?;
    let count = bytes
        .windows(8)
        .position(|w| w == [0x28, 0, 0x08, 0, b'I', b'S', 2, 0])
        .context("frame count")?
        + 6;
    bytes.splice(count..count + 4, [4, 0, b'2', b'5', b'7', b' ']);
    for element in [0x10, 0x11] {
        let tag = [0x28, 0, element, 0, b'U', b'S', 2, 0, 2, 0];
        let start = bytes
            .windows(tag.len())
            .position(|w| w == tag)
            .context("dimension")?
            + 8;
        bytes[start..start + 2].copy_from_slice(&512u16.to_le_bytes());
    }
    let pixel = bytes
        .windows(8)
        .position(|w| w == [0xe0, 0x7f, 0x10, 0, b'O', b'B', 0, 0])
        .context("pixel data")?;
    bytes.truncate(pixel + 8);
    bytes.extend_from_slice(&u32::try_from(SAMPLES)?.to_le_bytes());
    let path = dir.path().join(name);
    let mut file = std::fs::File::create(&path)?;
    file.write_all(&bytes)?;
    file.seek(SeekFrom::Current(i64::try_from(SAMPLES - 1)?))?;
    file.write_all(&[101])?;
    drop(file);
    assert!(DicomStudyCatalog::display_entries(dir.path()).is_err());
    assert_eq!(scan_folder_for_series(dir.path())?.total_series(), 1);
    // Both callers start together. Keep both returned volumes alive so a
    // decoder cannot save scratch by discarding the already active image.
    let (direct, reloaded) = std::thread::scope(|scope| -> Result<_> {
        let first = scope.spawn(|| load_dicom_volume(&path));
        let second = load_volume_from_series_uid(dir.path(), UID)?;
        Ok((first.join().expect("file worker")?, second))
    })?;
    assert_eq!(direct.data.as_slice(), reloaded.data.as_slice());
    for volume in [direct, reloaded] {
        assert_eq!(volume.shape, [PLANES, SIDE, SIDE]);
        assert_eq!(volume.spacing, [2.0, 1.5, 0.5]);
        assert_eq!(volume.data.len(), SAMPLES);
        assert!(
            volume.metadata.as_ref().context("source metadata")?.slices[0]
                .part10_bytes
                .is_none()
        );
        assert_eq!(volume.data.capacity(), SAMPLES);
        assert_eq!(volume.pixel_at(0, 0, 0), -10.);
        assert_eq!(volume.pixel_at(PLANES - 1, SIDE - 1, SIDE - 1), 192.);
    }
    {
        use crate::dicom::study_open::{stream::Import, StudyOpenStatus};
        let mut open = Import::start(dir.path().to_owned(), false);
        let status = open.worker.wait();
        assert!(matches!(status, StudyOpenStatus::Ready(())), "{status:?}");
        let study = open.take()?.first.context("streamed acquisition")?;
        assert_eq!(study.volume.shape, [PLANES, SIDE, SIDE]);
        assert_eq!(study.volume.pixel_at(PLANES - 1, SIDE - 1, SIDE - 1), 192.);
    }
    // A standard Data Set Trailing Padding element reaches the exact
    // native limit without changing the frame layout or decoded output.
    let limit = disk_budget().parser().max_alloc_bytes;
    // On Windows append-only handles do not grant permission to resize a file.
    let mut file = std::fs::OpenOptions::new().write(true).open(&path)?;
    let end = file.seek(SeekFrom::End(0))?;
    let padding = limit - usize::try_from(end)? - 12;
    file.write_all(&[0xfc, 0xff, 0xfc, 0xff, b'O', b'B', 0, 0])?;
    file.write_all(&u32::try_from(padding)?.to_le_bytes())?;
    file.set_len(u64::try_from(limit)?)
        .context("extend synthetic member to the native limit")?;
    drop(file);
    assert_eq!(
        DicomStudyCatalog::display_entries_with_budget(dir.path(), disk_budget())?.len(),
        1
    );
    std::fs::OpenOptions::new()
        .append(true)
        .open(&path)?
        .write_all(&[0])
        .context("append the first excessive byte")?;
    let error = scan_folder_for_series(dir.path())
        .err()
        .context("admitted oversize input")?;
    assert!(format!("{error:#}").contains("exceeds parse budget"));
    Ok(())
}
