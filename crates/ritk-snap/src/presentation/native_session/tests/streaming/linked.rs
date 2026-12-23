//! A comparison remains usable across both catalog and volume publication.
use super::*;
use metis_platform::native::MouseButton;

fn key(virtual_key: u32) -> WindowEvent {
    WindowEvent::KeyDown {
        virtual_key,
        repeated: false,
        modifiers: ModifierState::NONE,
    }
}

fn paired_stacks() -> Result<tempfile::TempDir> {
    let root = tempfile::tempdir()?;
    for uid in ["2.25.11", "2.25.12", "2.25.13"] {
        fixtures::write_positioned_study(
            &root.path().join(uid),
            "CT",
            uid,
            &fixtures::SAMPLES,
            (Some([1.5, 0.5]), true),
            [10, 12, 14],
            Some("2.25.259"),
        )?;
    }
    Ok(root)
}

fn click(v: &mut NativeViewerSession, action: WindowAction) -> Result<()> {
    let (x, y) = super::super::support::control_center(v, None, action);
    let button = MouseButton::Left;
    v.handle_events(&[
        WindowEvent::PointerDown { x, y, button },
        WindowEvent::PointerUp { x, y, button },
    ])?;
    Ok(())
}

fn planes(v: &NativeViewerSession) -> [usize; 2] {
    [
        v.app.displayed_plane(0),
        v.compare_panels[0].app.displayed_plane(0),
    ]
}

#[test]
fn compare_while_importing_preserves_pixels_and_follows_the_reader() -> Result<()> {
    let _trace = crate::tests::trace();
    let arrange = info_span!("arrange").entered();
    let (mut v, _old) = session();
    let root = paired_stacks()?;
    second_patient(&root.path().join("B"), "2.25.99")?;
    let (import, headers, resume) = stepping(root.path(), false);
    drop(arrange);
    let act = info_span!("act").entered();
    v.begin_import(import)?;
    let mut pixels = None;
    for n in 1..=12 {
        let counts = headers.recv_timeout(Duration::from_secs(3))?;
        v.handle_events(&[])?;
        if n == 10 {
            assert_eq!(v.window_chrome.progress, Some(counts));
            assert_eq!(v.series_browser.as_ref().expect("cards").len(), 3);
            v.handle_events(&[key(0x26)])?;
            assert_eq!(v.app.displayed_plane(0), 0);
            let original = Arc::clone(&v.app.loaded.as_ref().expect("early volume").data);
            v.handle_events(&[key(0x73)])?;
            v.handle_events(&[
                key(0x20),
                key(0x28),
                key(0x20),
                key(0x28),
                key(0x20),
                key(0x0d),
            ])?;
            assert!(Arc::ptr_eq(
                &original,
                &v.app.loaded.as_ref().expect("retained primary").data
            ));
            v.wait_for_series_loads();
            v.refresh_frame()?;
            let _check = info_span!("assert").entered();
            assert_eq!(planes(&v), [0, 0]);
            assert!(v.series_panel_label(1)?.contains("Linked"));
            assert!(v.series_panel_label(2)?.contains("Linked"));
            let before = v.compare_panels[0].view.frame().rgba().to_vec();
            v.handle_events(&[key(0x28)])?;
            assert_eq!(planes(&v), [1, 1]);
            assert_ne!(v.compare_panels[0].view.frame().rgba(), before);
            v.handle_events(&[key(0x28)])?;
            assert_eq!(v.compare_panels[1].app.displayed_plane(0), 2);
            assert_eq!(v.window_chrome.progress, Some(counts));
            pixels = Some(original);
        }
        resume.send(())?;
    }
    v.wait_for_study_open();
    drop(act);
    let _check = info_span!("assert").entered();
    assert_eq!(v.series_browser.as_ref().expect("cards").len(), 4);
    assert_eq!(planes(&v), [2, 2]);
    assert_eq!(v.compare_panels[1].app.displayed_plane(0), 2);
    assert!(Arc::ptr_eq(
        &pixels.expect("early data"),
        &v.app.loaded.as_ref().expect("final").data
    ));
    Ok(())
}

#[test]
fn toolbar_links_immediately_and_manual_offsets_belong_to_the_current_pair() -> Result<()> {
    let _trace = crate::tests::trace();
    let arrange = info_span!("arrange").entered();
    let (mut v, _old) = session();
    let root = paired_stacks()?;
    v.open_study_path(root.path())?;
    v.open_selected_series(&[0, 1])?;
    v.wait_for_series_loads();
    v.refresh_frame()?;
    drop(arrange);
    let _act = info_span!("act").entered();
    click(&mut v, WindowAction::TogglePositionSync)?;
    v.handle_events(&[key(0x26)])?;
    assert_eq!(planes(&v), [0, 1]);
    assert!(!v.series_panel_label(1)?.contains("Linked"));
    click(&mut v, WindowAction::TogglePositionSync)?;
    assert_eq!(planes(&v), [0, 0]);
    v.handle_events(&[key(0x74), key(0x28)])?;
    assert_eq!(planes(&v), [1, 0]);
    click(&mut v, WindowAction::AlignCurrentSlices)?;
    v.handle_events(&[key(0x28)])?;
    assert_eq!(planes(&v), [2, 1]);
    assert!(v.series_panel_label(1)?.contains("Linked"));
    v.open_selected_series(&[0, 2])?;
    v.wait_for_series_loads();
    let _check = info_span!("assert").entered();
    assert_eq!(planes(&v), [2, 2]);
    Ok(())
}

#[test]
fn a_missing_member_ends_progress_and_leaves_the_survivor_scrollable() -> Result<()> {
    let _trace = crate::tests::trace();
    let arrange = info_span!("arrange").entered();
    let (mut v, _old) = session();
    let root = paired_stacks()?;
    v.open_study_path(root.path())?;
    let card = v
        .series_browser
        .as_ref()
        .expect("catalog")
        .choice(1)
        .expect("second");
    std::fs::remove_file(&card.acquisition.file_paths[1])?;
    drop(arrange);
    let act = info_span!("act").entered();
    v.open_selected_series(&[0, 1])?;
    v.wait_for_series_loads();
    drop(act);
    let _check = info_span!("assert").entered();
    assert_eq!(v.series_load_total, 0);
    assert!(v.app.status_message.contains("P2"));
    assert!(v.app.status_message.contains("failed"));
    assert!(v.compare_panels[0].app.loaded.is_none());
    v.handle_events(&[key(0x28)])?;
    assert_eq!(v.app.displayed_plane(0), 2);
    Ok(())
}

#[test]
fn retained_second_panel_drives_a_late_primary_without_losing_focus() -> Result<()> {
    let _trace = crate::tests::trace();
    let arrange = info_span!("arrange").entered();
    let (mut v, _old) = session();
    let root = paired_stacks()?;
    v.open_study_path(root.path())?;
    let old = Arc::clone(&v.app.loaded.as_ref().expect("primary").data);
    v.handle_events(&[key(0x28)])?;
    drop(arrange);
    let act = info_span!("act").entered();
    v.open_selected_series(&[1, 0])?;
    assert!(v.app.loaded.is_none());
    assert_eq!(v.active_panel, 1);
    assert!(Arc::ptr_eq(
        &old,
        &v.compare_panels[0]
            .app
            .loaded
            .as_ref()
            .expect("retained")
            .data
    ));
    v.wait_for_series_loads();
    drop(act);
    let _check = info_span!("assert").entered();
    assert_eq!(planes(&v), [2, 2]);
    assert_eq!(v.active_panel, 1);
    assert_eq!(
        v.series_browser.as_ref().expect("catalog").active_index(),
        0
    );
    Ok(())
}

#[test]
fn cancelling_a_comparison_frees_pending_cards_for_retry() -> Result<()> {
    let _trace = crate::tests::trace();
    let arrange = info_span!("arrange").entered();
    let (mut v, _old) = session();
    let root = paired_stacks()?;
    v.open_study_path(root.path())?;
    let retained = Arc::clone(&v.app.loaded.as_ref().expect("original").data);
    drop(arrange);
    let act = info_span!("act").entered();
    v.open_selected_series(&[0, 1])?;
    assert!(v.cancel_series_loads());
    v.wait_for_series_loads();
    drop(act);
    let _check = info_span!("assert").entered();
    assert!(Arc::ptr_eq(
        &retained,
        &v.app.loaded.as_ref().expect("original").data
    ));
    assert!(v.compare_panels[0].series_index.is_none());
    v.assign_series_to_panel(1, 1)?;
    let restored = &v.compare_panels[0];
    assert_eq!(restored.series_index, Some(1));
    assert_eq!(
        restored
            .app
            .loaded
            .as_ref()
            .expect("second stack")
            .data
            .as_slice(),
        fixtures::displayed_samples(&fixtures::SAMPLES)
    );
    Ok(())
}

/// The MRI-DIR phantom has 0.625 mm CT and 2.5 mm MR spacing. Select a
/// manual origin in each series, then verify travel in both directions.
#[test]
fn phantom_manual_links_move_four_ct_images_per_mr_image() -> Result<()> {
    let _trace = crate::tests::trace();
    let arrange = info_span!("arrange").entered();
    let (mut v, _old) = session();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../test_data");
    // Poll the real application while both imports share a single minute.
    // A stalled import still has the worker's ten-second no-progress limit.
    let start = Instant::now();
    for (row, study, expected) in [(0, "3_head_ct_mridir", 409), (1, "2_head_mri_t2", 94)] {
        let path = root.join(study).join("DICOM");
        if row == 0 {
            v.begin_study_open_path(path)?;
        } else {
            v.begin_add_study_path(path)?;
        }
        let mut last_count = 0;
        let mut last_change = Instant::now();
        while v.import.is_some() {
            v.handle_events(&[])?;
            if let Some(progress) = v.window_chrome.progress {
                let (count, unit) = progress.images();
                assert_eq!(unit, "slices");
                assert!((last_count..=expected).contains(&count));
                if count != last_count {
                    last_change = Instant::now();
                    last_count = count;
                }
            }
            assert!(
                last_change.elapsed() < Duration::from_secs(10),
                "stalled at {last_count} of {expected}"
            );
            assert!(
                start.elapsed() < Duration::from_secs(60),
                "study import deadline"
            );
            std::thread::yield_now();
        }
        let catalog = v.series_browser.as_ref().expect("imported study");
        assert!(!catalog.incomplete);
        assert_eq!(catalog.len(), row + 1);
        assert_eq!(
            catalog.choice(row).expect("study row").image_count,
            expected
        );
    }
    v.open_selected_series(&[0, 1])?;
    v.wait_for_series_loads();
    v.refresh_frame()?;
    drop(arrange);
    let act = info_span!("act").entered();
    click(&mut v, WindowAction::TogglePositionSync)?;
    let [ct, mr] = planes(&v);
    click(&mut v, WindowAction::AlignCurrentSlices)?;
    assert_eq!(planes(&v), [ct, mr]);
    for _ in 0..4 {
        v.handle_events(&[key(0x28)])?;
    }
    drop(act);
    let _check = info_span!("assert").entered();
    assert_eq!(planes(&v), [ct + 4, mr + 1]);
    assert!(v.series_panel_label(1)?.contains("Linked"));
    if let Some(dir) = std::env::var_os("RITK_MANUAL_CAPTURE_DIR") {
        save_capture(
            &v.framebuffer,
            &Path::new(&dir).join("dicom-native-linked.png"),
        )?;
    }
    v.handle_events(&[key(0x09), key(0x26)])?;
    assert_eq!(planes(&v), [ct, mr]);
    assert!(v.series_panel_label(0)?.contains("Linked"));
    Ok(())
}
