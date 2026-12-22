//! Only an authoritative, validated membership list can certify an early stack.
use super::*;
use ritk_io::file_set_index_fixture::{write_file_set_index, FileSetIdentity, FileSetMember};

fn indexed() -> Result<tempfile::TempDir> {
    let root = tempfile::tempdir()?;
    let mut records = Vec::new();
    for (i, uid) in ["2.25.31", "2.25.32"].iter().enumerate() {
        let files = fixtures::write_study(root.path(), "CT", uid, &fixtures::SAMPLES)?;
        for (j, (path, _)) in files.into_iter().enumerate() {
            let name = format!("SLICE{j}{i}");
            std::fs::rename(root.path().join(path), root.path().join(&name))?;
            records.push((name, format!("{uid}.{}", j + 1)));
        }
    }
    // Do not trust the parent record as a series boundary. Some exporters
    // place multiple UIDs underneath the same SERIES directory record.
    let mut members: Vec<_> = records
        .iter()
        .map(|(name, sop)| FileSetMember {
            file_id: name,
            sop_class_uid: "1.2.840.10008.5.1.4.1.1.2",
            sop_instance_uid: sop,
            transfer_syntax_uid: "1.2.840.10008.1.2.1",
        })
        .collect();
    members.push(members[0]);
    write_file_set_index(
        &root.path().join("DICOMDIR"),
        FileSetIdentity {
            study_instance_uid: "2.25.20260905",
            series_instance_uid: "2.25.31",
            modality: "CT",
        },
        &members,
    );
    std::fs::write(root.path().join("ignored.dcm"), b"unlisted")?;
    Ok(root)
}

#[test]
fn indexed_interleaving_releases_exact_membership_while_other_images_are_pending() -> Result<()> {
    let _trace = crate::tests::trace();
    let arrange = info_span!("arrange").entered();
    let root = indexed()?;
    let all = ritk_io::DicomStudyCatalog::display_entries(root.path())?;
    assert_eq!(all.len(), 2);
    let (mut v, _old) = session();
    let (job, headers, resume) = stepping(root.path(), false);
    drop(arrange);
    let act = info_span!("act").entered();
    v.begin_import(job)?;
    for n in 1..=6 {
        let counts = headers.recv_timeout(Duration::from_secs(5))?;
        v.handle_events(&[])?;
        let _check = info_span!("assert", n).entered();
        assert_eq!(counts.images(), (n, "slices"));
        if n < 6 {
            assert!(v.series_browser.is_none());
        } else {
            let b = v
                .series_browser
                .as_ref()
                .expect("first UID has all its members before the second finishes");
            assert_eq!(b.len(), 1);
            assert_eq!(*b.choice(0).expect("first").acquisition, all[0]);
            assert_eq!(v.window_chrome.progress, Some(counts));
            v.handle_events(&[WindowEvent::KeyDown {
                virtual_key: 0x28,
                repeated: false,
                modifiers: ModifierState::NONE,
            }])?;
            assert_eq!(v.app.displayed_plane(0), 2);
        }
        resume.send(())?;
    }
    v.wait_for_study_open();
    drop(act);
    let _check = info_span!("assert").entered();
    let b = v.series_browser.as_ref().expect("final catalog");
    assert_eq!(b.len(), 2);
    assert_eq!(*b.choice(1).expect("second").acquisition, all[1]);
    assert_eq!(v.app.displayed_plane(0), 2);
    Ok(())
}

#[test]
fn broken_last_index_reference_prevents_any_early_publication() -> Result<()> {
    let _trace = crate::tests::trace();
    let arrange = info_span!("arrange").entered();
    let root = indexed()?;
    std::fs::remove_file(root.path().join("SLICE21"))?;
    let (mut v, _old) = session();
    let original = Arc::clone(&v.app.loaded.as_ref().expect("original").data);
    drop(arrange);
    let act = info_span!("act").entered();
    v.begin_study_open_path(root.path().into())?;
    v.wait_for_study_open();
    drop(act);
    let _check = info_span!("assert").entered();
    assert!(v.series_browser.is_none());
    assert!(Arc::ptr_eq(
        &original,
        &v.app.loaded.as_ref().expect("retained").data
    ));
    Ok(())
}

#[test]
fn changing_membership_after_validation_cannot_publish_an_underfilled_group() -> Result<()> {
    use ritk_io::{DicomDisplayEvent, DicomStudyCatalog};
    let _trace = crate::tests::trace();
    let root = info_span!("arrange").in_scope(indexed)?;
    let mut headers = 0;
    let mut published = 0;
    let outcome = info_span!("act").in_scope(|| {
        DicomStudyCatalog::visit_display_entries(root.path(), |event| {
            match event {
                DicomDisplayEvent::Image { .. } => {
                    headers += 1;
                    if headers == 1 {
                        std::fs::copy(root.path().join("SLICE01"), root.path().join("SLICE10"))?;
                    }
                }
                DicomDisplayEvent::Ready(rows) => published += rows.len(),
            }
            Ok(())
        })
    });
    let _check = info_span!("assert").entered();
    assert!(outcome
        .expect_err("membership changed")
        .to_string()
        .contains("changed series"));
    assert_eq!((headers, published), (2, 0));
    Ok(())
}
