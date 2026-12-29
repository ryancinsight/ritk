//! A directory can contain thousands of extensionless Part 10 instances.
//! Check ordering of real filesystem reads without relying on a timer.
use super::*;
use ritk_io::{DicomDisplayEvent, DicomStudyCatalog};
use std::fs;

#[test]
fn first_header_precedes_the_next_extensionless_probe() -> Result<()> {
    let _trace = crate::tests::trace();
    let arrange = info_span!("arrange").entered();
    let source = tempfile::tempdir()?;
    let root = tempfile::tempdir()?;
    let uid = "2.25.764";
    let slices = fixtures::write_study(source.path(), "CT", uid, &fixtures::SAMPLES)?;
    assert_eq!(slices.len(), 3);
    let paths = ["IM01", "IM02", "IM03"].map(|name| root.path().join(name));
    fs::write(&paths[0], &slices[0].1)?;
    // The names already exist. Make each next prefix recognizable only
    // after the preceding callback to distinguish a bulk probe from a stream.
    for path in &paths[1..] {
        fs::write(path, b"pending")?;
    }
    fs::write(root.path().join("IM02.txt"), b"sidecar")?;
    drop(arrange);

    let act = info_span!("act").entered();
    let mut seen = 0;
    let mut ready = vec![];
    DicomStudyCatalog::visit_display_entries(root.path(), |event| {
        let _event = info_span!("assert", seen).entered();
        match event {
            DicomDisplayEvent::Image {
                uid: id, frames, ..
            } => {
                assert!(ready.is_empty());
                assert_eq!((id, frames), (uid, Some(1)));
                seen += 1;
                if let Some(next) = paths.get(seen) {
                    fs::write(next, &slices[seen].1)?;
                }
            }
            DicomDisplayEvent::Ready(rows) => ready.extend(rows),
        }
        Ok(())
    })?;
    drop(act);

    let _assert = info_span!("assert").entered();
    assert_eq!(seen, paths.len());
    assert_eq!(ready.len(), 1);
    assert_eq!(ready[0].file_paths, paths);
    assert_eq!(ready, DicomStudyCatalog::display_entries(root.path())?);
    Ok(())
}

#[test]
fn a_disappearing_extensionless_instance_cannot_leave_a_shorter_ready_stack() -> Result<()> {
    let _trace = crate::tests::trace();
    let arrange = info_span!("arrange").entered();
    let root = tempfile::tempdir()?;
    let paths = fixtures::write_study(root.path(), "CT", "2.25.765", &fixtures::SAMPLES)?;
    for (i, (name, _)) in paths.iter().enumerate() {
        fs::rename(root.path().join(name), root.path().join(format!("IM{i}")))?;
    }
    drop(arrange);
    let mut seen = 0;
    let mut ready = 0;
    let outcome = info_span!("act").in_scope(|| {
        DicomStudyCatalog::visit_display_entries(root.path(), |event| {
            match event {
                DicomDisplayEvent::Image { .. } => {
                    seen += 1;
                    if seen == 1 {
                        fs::remove_file(root.path().join("IM2"))?;
                    }
                }
                DicomDisplayEvent::Ready(rows) => ready += rows.len(),
            }
            Ok(())
        })
    });
    let _check = info_span!("assert").entered();
    assert_eq!((seen, ready), (2, 0));
    assert_eq!(
        outcome
            .expect_err("missing member")
            .downcast_ref::<std::io::Error>()
            .map(std::io::Error::kind),
        Some(std::io::ErrorKind::NotFound)
    );
    Ok(())
}
