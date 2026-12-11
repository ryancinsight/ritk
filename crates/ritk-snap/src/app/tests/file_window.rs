use super::{test_volume, SnapApp};
use crate::dicom::loader::{load_volume_from_path, tests::fixtures};
use crate::presentation::PresentationFrame;
use crate::render::grayscale::{file_window_for_plane, FileWindow};
use crate::render::{NamedColorMap, WindowLevel};
use crate::tools::kind::ToolKind;
use crate::AcquiredPlanes;
use anyhow::{Context, Result};
use ritk_io::{DicomObjectModel, DicomObjectNode, DicomReadMetadata, DicomSliceMetadata, DicomTag};

fn volume_with_windows(windows: [Option<(f64, f64)>; 3]) -> crate::LoadedVolume {
    let mut volume = test_volume([3, 2, 2]);
    volume.acquired_planes = AcquiredPlanes::SourceInstances;
    volume.metadata = Some(Box::new(DicomReadMetadata {
        dimensions: [2, 2, 3],
        slices: windows
            .into_iter()
            .map(|value| {
                let mut slice = DicomSliceMetadata::default();
                if let Some((center, width)) = value {
                    slice.window_center = Some(slice.value_unit.sample(center));
                    slice.window_width = Some(slice.value_unit.sample(width));
                }
                slice
            })
            .collect(),
        ..DicomReadMetadata::default()
    }));
    volume
}

#[test]
fn file_window_opens_on_displayed_slice() -> Result<()> {
    let root = tempfile::tempdir()?;
    fixtures::write_oriented_study_with_windows(
        root.path(),
        "MR",
        fixtures::SERIES_UID,
        &fixtures::SAMPLES,
        (Some([1.5, 0.5]), true),
        fixtures::PositionedSlices {
            origins: [[10, 20, 30], [12, 20, 30], [14, 20, 30]],
            orientation: "0\\1\\0\\0\\0\\1",
            frame: None,
        },
        [Some((300.0, 600.0)), Some((1200.0, 2400.0)), None],
    )?;
    let mut app = SnapApp::default();
    app.load_volume(load_volume_from_path(root.path())?, String::new());
    assert_eq!(app.viewer_state.slice_index, 1);
    assert_eq!(app.browser_window_level_values(), (1200.0, 2400.0));
    Ok(())
}

#[test]
fn file_window_restores_active_slice_and_preserves_manual_navigation() -> Result<()> {
    let mut primary = SnapApp::default();
    let mut comparison = SnapApp::default();
    let mut volume = volume_with_windows([Some((300.0, 600.0)), Some((1200.0, 2400.0)), None]);
    // 1200 is saturated by the first frame's window, but near gray in the
    // initial displayed frame's own window. Use the real frame renderer.
    volume.data = std::sync::Arc::new(vec![1200.0; 12]);
    primary.load_volume(volume, String::new());
    comparison.load_volume(
        volume_with_windows([Some((15.0, 30.0)), Some((45.0, 90.0)), None]),
        String::new(),
    );
    let initial = primary.browser_window_level_values();
    let frame = PresentationFrame::from_slice(
        primary.loaded.as_ref().context("primary image loaded")?,
        0,
        primary.viewer_state.slice_index,
        WindowLevel::new(f64::from(initial.0), f64::from(initial.1)),
        NamedColorMap::Grayscale,
    )?;
    assert_eq!(&frame.rgba()[..4], &[128, 128, 128, 255]);

    primary.apply_preset(crate::ui::window_presets::WindowPreset::ct_presets()[0]);
    let pinned = primary.browser_window_level_values();
    primary.set_slice_for_axis(0, 0);
    assert_eq!(primary.browser_window_level_values(), pinned);
    assert!(primary.reset_file_window());
    assert_eq!(primary.browser_window_level_values(), (300.0, 600.0));
    assert_eq!(comparison.browser_window_level_values(), (45.0, 90.0));

    primary.set_slice_for_axis(0, 2);
    assert!(!primary.reset_file_window());
    assert_eq!(primary.browser_window_level_values(), (300.0, 600.0));
    primary.axis = 1;
    assert!(!primary.reset_file_window());
    assert_eq!(primary.browser_window_level_values(), (300.0, 600.0));
    Ok(())
}

/// A one-object multi-frame volume stores its VOI on the single metadata slice.
fn single_object_frame_volume(frames: usize, acquired: bool) -> crate::LoadedVolume {
    let mut volume = test_volume([frames, 2, 2]);
    volume.acquired_planes = if acquired {
        AcquiredPlanes::ObjectFrames
    } else {
        AcquiredPlanes::Unqualified
    };
    let mut slice = DicomSliceMetadata::default();
    slice.window_center = Some(slice.value_unit.sample(40.0));
    slice.window_width = Some(slice.value_unit.sample(80.0));
    volume.metadata = Some(Box::new(DicomReadMetadata {
        dimensions: [2, 2, frames],
        slices: vec![slice],
        ..DicomReadMetadata::default()
    }));
    volume
}

#[test]
fn single_object_multiframe_uses_the_shared_file_window_on_every_frame() {
    let mut app = SnapApp::default();
    app.load_volume(single_object_frame_volume(4, true), String::new());
    assert_eq!(app.viewer_state.slice_index, 2);
    assert_eq!(app.browser_window_level_values(), (40.0, 80.0));
    assert!(app.reset_file_window());
    app.set_slice_for_axis(0, 0);
    assert_eq!(app.browser_window_level_values(), (40.0, 80.0));
    app.set_slice_for_axis(0, 3);
    assert_eq!(app.browser_window_level_values(), (40.0, 80.0));
    assert!(app.reset_file_window());
}

#[test]
fn single_object_volume_without_acquired_planes_keeps_the_protocol_window() {
    let mut app = SnapApp::default();
    app.load_volume(single_object_frame_volume(4, false), String::new());
    assert_eq!(app.viewer_state.slice_index, 2);
    assert_eq!(app.browser_window_level_values(), (60.0, 400.0));
    assert!(!app.reset_file_window());
    app.set_slice_for_axis(0, 0);
    assert_eq!(app.browser_window_level_values(), (60.0, 400.0));
}

#[test]
fn file_window_follows_the_displayed_slice_until_the_user_adjusts_it() {
    let mut app = SnapApp::default();
    app.load_volume(
        volume_with_windows([
            Some((300.0, 600.0)),
            Some((1200.0, 2400.0)),
            Some((40.0, 80.0)),
        ]),
        String::new(),
    );
    assert_eq!(app.viewer_state.slice_index, 1);
    assert_eq!(app.browser_window_level_values(), (1200.0, 2400.0));

    app.set_slice_for_axis(0, 2);
    assert_eq!(app.browser_window_level_values(), (40.0, 80.0));
    app.axis = 1;
    app.step_slice(-1);
    assert_eq!(
        app.browser_window_level_values(),
        (40.0, 80.0),
        "a reformat plane has no file window to follow"
    );
    app.axis = 0;

    // From the slice-2 window 40/80 the drag SSOT is `center - dy*4` and
    // `width + dx*4`. dx = 230 and dy = -115 land on 500/1000.
    app.begin_display_drag(ToolKind::WindowLevel, [100.0, 200.0], [1.0, 1.0]);
    app.update_display_drag([330.0, 85.0]);
    assert_eq!(app.browser_window_level_values(), (500.0, 1000.0));
    app.set_slice_for_axis(0, 0);
    assert_eq!(app.browser_window_level_values(), (500.0, 1000.0));

    assert!(app.reset_file_window());
    assert_eq!(app.browser_window_level_values(), (300.0, 600.0));
    app.set_slice_for_axis(0, 2);
    assert_eq!(app.browser_window_level_values(), (40.0, 80.0));
    app.set_slice_for_axis(0, 1);
    assert_eq!(app.browser_window_level_values(), (1200.0, 2400.0));
}

#[test]
fn multiframe_file_opens_on_its_top_level_window() -> Result<()> {
    let root = tempfile::tempdir()?;
    write_us_multiframe(root.path())?;
    let volume = load_volume_from_path(root.path())?;
    let metadata = volume.metadata.as_deref().context("DICOM metadata")?;
    assert_eq!(metadata.slices.len(), 1);
    assert_eq!(volume.shape[0], 4);
    assert_eq!(volume.acquired_planes, AcquiredPlanes::ObjectFrames);

    let mut app = SnapApp::default();
    app.load_volume(volume, String::new());
    assert_eq!(app.viewer_state.slice_index, 2);
    assert_eq!(app.browser_window_level_values(), (40.0, 80.0));
    assert!(app.reset_file_window());
    app.set_slice_for_axis(0, 0);
    assert_eq!(app.browser_window_level_values(), (40.0, 80.0));
    app.set_slice_for_axis(0, 3);
    assert_eq!(app.browser_window_level_values(), (40.0, 80.0));
    assert!(app.reset_file_window());
    Ok(())
}

/// Four-frame ultrasound secondary capture with a top-level window of 40/80.
fn write_us_multiframe(root: &std::path::Path) -> Result<()> {
    std::fs::create_dir_all(root)?;
    let mut model = DicomObjectModel::new();
    for (group, element, vr, value) in [
        (0x0008, 0x0016, "UI", "1.2.840.10008.5.1.4.1.1.7.3"),
        (0x0008, 0x0018, "UI", "2.25.20261210001.1"),
        (0x0008, 0x0060, "CS", "US"),
        (0x0008, 0x0064, "CS", "WSD"),
        (0x0020, 0x000D, "UI", "2.25.20261210001"),
        (0x0020, 0x000E, "UI", "2.25.20261210001.2"),
        (0x0020, 0x0032, "DS", "10\\20\\30"),
        (0x0020, 0x0037, "DS", "0\\1\\0\\0\\0\\1"),
        (0x0028, 0x0004, "CS", "MONOCHROME2"),
        (0x0028, 0x0008, "IS", "4"),
        (0x0028, 0x0030, "DS", "1.5\\0.5"),
        (0x0018, 0x0050, "DS", "2"),
        (0x0028, 0x1050, "DS", "40"),
        (0x0028, 0x1051, "DS", "80"),
        (0x0028, 0x1052, "DS", "-10"),
        (0x0028, 0x1053, "DS", "2"),
    ] {
        model.insert(DicomObjectNode::text(
            DicomTag::new(group, element),
            vr,
            value,
        ));
    }
    for (element, value) in [
        (0x0002, 1_u16),
        (0x0010, 2),
        (0x0011, 2),
        (0x0100, 8),
        (0x0101, 8),
        (0x0102, 7),
        (0x0103, 0),
    ] {
        model.insert(DicomObjectNode::with_value(
            DicomTag::new(0x0028, element),
            "US",
            value,
        ));
    }
    model.insert(DicomObjectNode::bytes(
        DicomTag::new(0x7FE0, 0x0010),
        "OB",
        (0_u8..16).collect(),
    ));
    ritk_io::write_dicom_object(&model, &root.join("us-multiframe.dcm"))
        .context("write ultrasound multi-frame object")
}

#[test]
fn file_window_does_not_assume_same_depth_means_acquired() -> Result<()> {
    let root = tempfile::tempdir()?;
    // Gap sizes 2 and 3 produce a target pitch of 2.5, so the synthesized
    // middle plane is not the original at x=12 although depth stays three.
    fixtures::write_positioned_study(
        root.path(),
        "CT",
        fixtures::SERIES_UID,
        &fixtures::SAMPLES,
        (Some([1.5, 0.5]), true),
        [10, 12, 15],
        None,
    )?;
    let mut volume = load_volume_from_path(root.path())?;
    assert_eq!(volume.shape[0], 3);
    assert_eq!(volume.acquired_planes, AcquiredPlanes::Unqualified);
    assert_eq!(
        volume.reconstructed_slice_label(0, 1),
        Some("Interpolated slice")
    );
    assert_eq!(volume.reconstructed_slice_label(0, 2), None);
    assert_eq!(volume.reconstructed_slice_label(1, 1), None);
    let metadata = volume.metadata.as_mut().context("DICOM metadata")?;
    assert_eq!(metadata.slices.len(), 3);
    let slice = &mut metadata.slices[1];
    slice.window_center = Some(slice.value_unit.sample(42.0));
    slice.window_width = Some(slice.value_unit.sample(84.0));

    let mut app = SnapApp::default();
    app.load_volume(volume, String::new());
    assert!(app.status_message.contains("Resampled DICOM stack"));
    assert_eq!(app.viewer_state.slice_index, 1);
    assert_eq!(app.browser_window_level_values(), (60.0, 400.0));
    assert!(!app.reset_file_window());
    Ok(())
}

/// One multi-frame object: a single metadata member whose top-level window
/// applies to every frame (PS3.3 C.11.2).
fn multiframe_with_window(frames: usize) -> crate::LoadedVolume {
    let mut volume = test_volume([frames, 2, 2]);
    volume.acquired_planes = AcquiredPlanes::ObjectFrames;
    let mut slice = DicomSliceMetadata::default();
    slice.window_center = Some(slice.value_unit.sample(40.0));
    slice.window_width = Some(slice.value_unit.sample(80.0));
    volume.metadata = Some(Box::new(DicomReadMetadata {
        dimensions: [2, 2, frames],
        slices: vec![slice],
        ..DicomReadMetadata::default()
    }));
    volume
}

#[test]
fn multiframe_object_window_applies_to_every_acquired_frame() {
    let frames = 5;
    let volume = multiframe_with_window(frames);
    for index in [0, frames / 2, frames - 1] {
        assert_eq!(
            file_window_for_plane(&volume, 0, index),
            FileWindow::try_new(40.0, 80.0)
        );
    }
    assert_eq!(file_window_for_plane(&volume, 0, frames), None);
    // Reformatted planes cross every frame and have no source instance.
    assert_eq!(file_window_for_plane(&volume, 1, 0), None);
    assert_eq!(file_window_for_plane(&volume, 2, 0), None);

    // The single object's window is not borrowed by a resampled grid, nor by
    // a stack that claims one instance per plane but retains only one.
    let mut resampled = multiframe_with_window(frames);
    resampled.acquired_planes = AcquiredPlanes::Unqualified;
    let mut mismatched = multiframe_with_window(frames);
    mismatched.acquired_planes = AcquiredPlanes::SourceInstances;
    for index in [0, frames / 2, frames - 1] {
        assert_eq!(file_window_for_plane(&resampled, 0, index), None);
        assert_eq!(file_window_for_plane(&mismatched, 0, index), None);
    }
}

#[test]
fn multiframe_file_window_opens_and_restores_on_every_frame() -> Result<()> {
    use ritk_dicom::dataset::{DicomFile, DicomTag, VR};

    let control_root = tempfile::tempdir()?;
    fixtures::write_multiframe(control_root.path(), fixtures::MULTIFRAME_SHAPE[0], None)?;
    let mut control = SnapApp::default();
    control.load_volume(load_volume_from_path(control_root.path())?, String::new());
    let protocol = control.browser_window_level_values();
    assert_ne!(protocol, (40.0, 80.0));

    let root = tempfile::tempdir()?;
    let (filename, _) =
        fixtures::write_multiframe(root.path(), fixtures::MULTIFRAME_SHAPE[0], None)?;
    let path = root.path().join(filename);
    let mut object = DicomFile::open(&path)?;
    object.put_value(DicomTag::new(0x0028, 0x1050), VR::DS, "40");
    object.put_value(DicomTag::new(0x0028, 0x1051), VR::DS, "80");
    object.write_to_file(&path)?;
    let volume = load_volume_from_path(root.path())?;
    assert_eq!(volume.shape, fixtures::MULTIFRAME_SHAPE);
    assert_eq!(volume.acquired_planes, AcquiredPlanes::ObjectFrames);
    assert_eq!(
        volume.metadata.as_ref().context("metadata")?.slices.len(),
        1
    );

    let mut app = SnapApp::default();
    app.load_volume(volume, String::new());
    assert_eq!(app.browser_window_level_values(), (40.0, 80.0));

    // RestoreFileWindow (key 0) returns to the object's window on each frame.
    for index in [0, fixtures::MULTIFRAME_SHAPE[0] - 1] {
        app.apply_preset(crate::ui::window_presets::WindowPreset::ct_presets()[2]);
        app.set_slice_for_axis(0, index);
        assert_ne!(app.browser_window_level_values(), (40.0, 80.0));
        assert!(app.reset_file_window());
        assert_eq!(app.browser_window_level_values(), (40.0, 80.0));
    }
    app.apply_preset(crate::ui::window_presets::WindowPreset::ct_presets()[2]);
    let pinned = app.browser_window_level_values();
    app.axis = 1;
    assert!(!app.reset_file_window());
    assert_eq!(app.browser_window_level_values(), pinned);
    Ok(())
}

#[test]
fn subunit_file_width_depends_on_the_preserved_voi_function() {
    let mut volume = volume_with_windows([Some((0.5, 0.5)); 3]);
    assert_eq!(file_window_for_plane(&volume, 0, 0), None);
    for name in ["LINEAR_EXACT", "SIGMOID"] {
        for slice in &mut volume.metadata.as_mut().expect("fixture metadata").slices {
            slice
                .preservation
                .object
                .insert(ritk_io::DicomObjectNode::text(
                    ritk_io::DicomTag::new(0x0028, 0x1056),
                    "CS",
                    name,
                ));
        }
        assert_eq!(
            file_window_for_plane(&volume, 0, 0),
            FileWindow::try_display(0.5, 0.5)
        );
    }
}
