use super::{test_volume, SnapApp};
use crate::dicom::loader::{load_volume_from_path, tests::fixtures};
use crate::presentation::PresentationFrame;
use crate::render::grayscale::file_window_for_plane;
use crate::render::{NamedColorMap, WindowLevel};
use crate::AcquiredPlanes;
use anyhow::{Context, Result};
use ritk_io::{DicomReadMetadata, DicomSliceMetadata};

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
        assert_eq!(file_window_for_plane(&volume, 0, index), Some((40.0, 80.0)));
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
