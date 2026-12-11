use super::*;

#[test]
fn native_study_navigator_retains_and_loads_each_discovered_series() {
    let (mut viewer, _initial_root) = session();
    let replacement = replacement_study();
    viewer
        .open_study_path(replacement.path())
        .expect("open replacement study");

    let browser = viewer.series_browser.as_ref().expect("study navigator");
    assert_eq!(browser.len(), 2);
    assert_eq!(browser.active_index(), 0);
    assert_eq!(
        viewer
            .app
            .loaded
            .as_ref()
            .expect("active volume")
            .modality
            .as_deref(),
        Some("CT")
    );

    click_series(&mut viewer, 1);

    assert_eq!(
        viewer
            .app
            .loaded
            .as_ref()
            .expect("selected volume")
            .metadata
            .as_ref()
            .expect("selected metadata")
            .series_instance_uid
            .as_deref(),
        Some(SECOND_SERIES_UID)
    );
    let browser = viewer.series_browser.as_ref().expect("retained navigator");
    assert_eq!(browser.len(), 2);
    assert_eq!(browser.active_index(), 1);
}

#[test]
fn opening_a_study_skips_an_undecodable_first_series() {
    let root = tempfile::tempdir().expect("study root");
    fixtures::grayscale::write_grayscale_presentation(root.path(), "MONOCHROME3", None)
        .expect("write a catalogued series with unsupported pixel presentation");
    fixtures::write_study(root.path(), "CT", fixtures::SERIES_UID, &fixtures::SAMPLES)
        .expect("write a valid later series");

    let (mut viewer, _initial_root) = session();
    viewer
        .open_study_path(root.path())
        .expect("load the first readable series after an earlier decode failure");

    let browser = viewer.series_browser.as_ref().expect("retained catalog");
    assert_eq!(browser.len(), 2);
    assert_eq!(
        browser
            .choice(0)
            .expect("first discovered series")
            .acquisition
            .series_instance_uid(),
        "2.25.20260905005"
    );
    assert_eq!(viewer.primary_series_index, Some(1));
    assert_eq!(
        viewer
            .app
            .loaded
            .as_ref()
            .and_then(|volume| volume.metadata.as_ref())
            .and_then(|metadata| metadata.series_instance_uid.as_deref()),
        Some(fixtures::SERIES_UID)
    );
    assert!(viewer
        .app
        .status_message
        .contains("skipped 1 unreadable series"));
}

#[test]
fn unopenable_replacement_study_preserves_every_populated_panel() {
    let (mut viewer, _initial_root) = session();
    let study = four_series_study();
    viewer
        .open_study_path(study.path())
        .expect("open four-series study");
    viewer
        .open_selected_series(&[0, 2])
        .expect("fill both comparison panels");
    viewer.wait_for_series_loads();
    let original_primary = viewer
        .app
        .loaded
        .as_ref()
        .and_then(|volume| volume.metadata.as_ref())
        .and_then(|metadata| metadata.series_instance_uid.as_deref())
        .expect("primary DICOM series")
        .to_owned();
    let original_secondary = viewer.compare_panels[0]
        .app
        .loaded
        .as_ref()
        .and_then(|volume| volume.metadata.as_ref())
        .and_then(|metadata| metadata.series_instance_uid.as_deref())
        .expect("comparison DICOM series")
        .to_owned();
    let original_layout = viewer.workspace_layout;

    let invalid = tempfile::tempdir().expect("invalid replacement study root");
    fixtures::grayscale::write_grayscale_presentation(invalid.path(), "MONOCHROME3", None)
        .expect("write an undecodable DICOM series");
    let error = viewer
        .open_study_path(invalid.path())
        .expect_err("reject a replacement with no readable series");

    assert!(error.to_string().contains("no series"));
    assert_eq!(viewer.workspace_layout, original_layout);
    assert_eq!(viewer.active_panel, 0);
    assert_eq!(viewer.compare_panels.len(), 1);
    assert_eq!(viewer.primary_series_index, Some(0));
    assert_eq!(viewer.compare_panels[0].series_index, Some(2));
    assert_eq!(
        viewer
            .app
            .loaded
            .as_ref()
            .and_then(|volume| volume.metadata.as_ref())
            .and_then(|metadata| metadata.series_instance_uid.as_deref()),
        Some(original_primary.as_str())
    );
    assert_eq!(
        viewer.compare_panels[0]
            .app
            .loaded
            .as_ref()
            .and_then(|volume| volume.metadata.as_ref())
            .and_then(|metadata| metadata.series_instance_uid.as_deref()),
        Some(original_secondary.as_str())
    );
    assert_eq!(
        viewer
            .series_browser
            .as_ref()
            .expect("current catalog remains active")
            .len(),
        4
    );
}

#[test]
fn failed_series_switch_preserves_the_active_volume_and_catalog() {
    let (mut viewer, _initial_root) = session();
    let replacement = replacement_study();
    viewer
        .open_study_path(replacement.path())
        .expect("open replacement study");
    let previous_volume = viewer.app.loaded.as_ref().expect("active volume");
    let previous_uid = previous_volume
        .metadata
        .as_ref()
        .expect("active metadata")
        .series_instance_uid;
    let previous_shape = previous_volume.shape;
    let missing_paths = viewer
        .series_browser
        .as_ref()
        .expect("study navigator")
        .choice(1)
        .expect("second series")
        .acquisition
        .file_paths
        .clone();
    for path in missing_paths {
        std::fs::remove_file(path).expect("remove selected series instance");
    }

    click_series(&mut viewer, 1);

    assert_eq!(
        viewer.app.loaded.as_ref().expect("active volume").shape,
        previous_shape
    );
    assert_eq!(
        viewer
            .app
            .loaded
            .as_ref()
            .expect("active volume")
            .metadata
            .as_ref()
            .expect("active metadata")
            .series_instance_uid,
        previous_uid
    );
    assert_eq!(
        viewer
            .series_browser
            .as_ref()
            .expect("retained navigator")
            .active_index(),
        0
    );
    assert!(viewer
        .app
        .status_message
        .contains("Series could not be opened"));
}

#[test]
fn study_browser_input_does_not_start_a_viewport_gesture() {
    let (mut viewer, _initial_root) = session();
    let flow = viewer
        .handle_events(&[WindowEvent::PointerDown {
            x: 100,
            y: 700,
            button: MouseButton::Left,
        }])
        .expect("navigator input");

    assert_eq!(flow, NativeFlow::Continue { repaint: false });
    assert_eq!(viewer.active_view, None);
}

#[test]
fn horizontal_keys_and_wheel_switch_between_study_series() {
    let (mut viewer, _initial_root) = session();
    let replacement = replacement_study();
    viewer
        .open_study_path(replacement.path())
        .expect("open replacement study");

    viewer
        .handle_events(&[WindowEvent::KeyDown {
            virtual_key: 0x27,
            repeated: false,
            modifiers: ModifierState::NONE,
        }])
        .expect("select the next series with the right arrow");
    assert_eq!(loaded_series_uid(&viewer.app), Some(SECOND_SERIES_UID));

    viewer
        .handle_events(&[WindowEvent::KeyDown {
            virtual_key: 0x25,
            repeated: true,
            modifiers: ModifierState::NONE,
        }])
        .expect("ignore a repeated left arrow");
    assert_eq!(loaded_series_uid(&viewer.app), Some(SECOND_SERIES_UID));

    let (x, y) = viewer.viewports[0].center();
    viewer
        .handle_events(&[WindowEvent::PointerWheel {
            x,
            y,
            delta_x: -120,
            delta_y: 0,
            modifiers: ModifierState::NONE,
        }])
        .expect("select the previous series with horizontal wheel input");
    assert_eq!(loaded_series_uid(&viewer.app), Some(fixtures::SERIES_UID));

    viewer
        .handle_events(&[WindowEvent::KeyDown {
            virtual_key: 0x23,
            repeated: false,
            modifiers: ModifierState::NONE,
        }])
        .expect("select the last series with End");
    assert_eq!(loaded_series_uid(&viewer.app), Some(SECOND_SERIES_UID));

    viewer
        .handle_events(&[WindowEvent::KeyDown {
            virtual_key: 0x24,
            repeated: false,
            modifiers: ModifierState::NONE,
        }])
        .expect("select the first series with Home");
    assert_eq!(loaded_series_uid(&viewer.app), Some(fixtures::SERIES_UID));
}

#[test]
fn native_startup_uses_first_readable_but_explicit_selection_still_fails() {
    let root = tempfile::tempdir().expect("study directory");
    fixtures::grayscale::write_grayscale_presentation(root.path(), "MONOCHROME3", None)
        .expect("unreadable series");
    fixtures::write_study(root.path(), "CT", fixtures::SERIES_UID, &fixtures::SAMPLES)
        .expect("second acquisition");
    let (mut viewer, _prior) = session();
    let open = super::super::super::startup::prepare_initial_study;
    let initial = open(&mut viewer.app, root.path(), None, false)
        .expect("default open")
        .expect("catalog");
    assert_eq!(initial.active_index(), 1);
    assert_eq!(loaded_series_uid(&viewer.app), Some(fixtures::SERIES_UID));
    assert!(open(
        &mut viewer.app,
        root.path(),
        Some("2.25.20260905005"),
        false
    )
    .is_err());
    assert_eq!(loaded_series_uid(&viewer.app), Some(fixtures::SERIES_UID));
}

#[test]
fn selected_mr_instance_reloads_only_its_echo_from_the_native_catalog() -> anyhow::Result<()> {
    use anyhow::Context;
    use ritk_dicom::{
        dataset::{DicomFile, VR},
        DicomTag,
    };
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let root = tempfile::tempdir()?;
    let files = fixtures::write_study(root.path(), "MR", fixtures::SERIES_UID, &fixtures::SAMPLES)?;
    let selected = tracing::info_span!("arrange").in_scope(|| -> anyhow::Result<_> {
        let mut selected = None;
        for (index, (name, _)) in files.iter().enumerate() {
            let path = root.path().join(name);
            let mut file = DicomFile::open(&path)?;
            let mr = "1.2.840.10008.5.1.4.1.1.4";
            file.update_meta(|m| m.media_storage_sop_class_uid = mr.into());
            file.put_value(DicomTag::new(8, 0x16), VR::UI, mr);
            file.put_value(DicomTag::new(0x18, 0x86), VR::IS, "1");
            file.write_to_file(path)?;
            let uid = format!("2.25.66002.{index}");
            file.update_meta(|m| m.media_storage_sop_instance_uid = uid.clone());
            file.put_value(DicomTag::new(8, 0x18), VR::UI, uid);
            file.put_value(DicomTag::new(0x18, 0x86), VR::IS, "2");
            let path = root.path().join(format!("echo2-{index}.dcm"));
            file.write_to_file(&path)?;
            selected = Some(path);
        }
        selected.context("fixture must contain at least one image")
    })?;
    let mut app = crate::app::SnapApp::default();
    let browser = tracing::info_span!("act")
        .in_scope(|| {
            super::super::super::startup::prepare_initial_study(&mut app, &selected, None, false)
        })?
        .context("study catalog")?;
    let _assert = tracing::info_span!("assert").entered();
    let choice = browser
        .choice(browser.active_index())
        .context("selected stack")?;
    assert_eq!(choice.image_count, files.len());
    assert!(choice.acquisition.file_paths.iter().all(|p| p
        .file_name()
        .is_some_and(|n| n.to_string_lossy().starts_with("echo2-"))));
    let reloaded = browser.load(browser.active_index())?;
    let original = app.loaded.as_ref().context("loaded stack")?;
    assert_eq!(reloaded.shape, original.shape);
    assert_eq!(reloaded.data.as_slice(), original.data.as_slice());
    assert_eq!(original.shape[0], 3);
    assert_eq!(original.spacing[0], 2.0);
    Ok(())
}
