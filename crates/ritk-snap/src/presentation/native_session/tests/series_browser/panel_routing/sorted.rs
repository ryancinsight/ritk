//! A three-cycle distinguishes physical-to-browse inversion from a second lookup.
mod annotations;

use super::held_gestures::show_two_panels;
use super::*;
use crate::presentation::native_session::{
    layout::{screen_coordinate, CROSSHAIR_COLOR},
    NativeViewerSession, WindowAction,
};
use crate::tools::{interaction::ImagePoint, kind::ToolKind};
use ritk_io::format::dicom::ImageSortMode;

fn paired(perpendicular: bool) -> NativeViewerSession {
    let (mut viewer, _initial) = session();
    let root = tempfile::tempdir().expect("study root");
    let frame = Some("2.25.259");
    // The writer gives depths 0,1,2 instance numbers 3,2,1.
    fixtures::write_positioned_study(
        root.path(),
        "CT",
        fixtures::SERIES_UID,
        &fixtures::SAMPLES,
        (Some([1.5, 0.5]), true),
        [10, 12, 14],
        frame,
    )
    .expect("sagittal source");
    let target = if perpendicular {
        fixtures::PositionedSlices {
            origins: [[10, 20, 29], [10, 20, 31], [10, 20, 30]],
            orientation: "1\\0\\0\\0\\1\\0",
            frame,
        }
    } else {
        fixtures::PositionedSlices {
            origins: [[10, 20, 30], [14, 20, 30], [12, 20, 30]],
            orientation: "0\\1\\0\\0\\0\\1",
            frame,
        }
    };
    fixtures::write_oriented_study(
        root.path(),
        "CT",
        SECOND_SERIES_UID,
        &distinct_samples(SECOND_SERIES_UID),
        (Some([1.5, 2.0]), true),
        target,
    )
    .expect("cyclic target");
    show_two_panels(&mut viewer, root.path());
    viewer.active_panel = 0;
    viewer
}

fn sort(viewer: &mut NativeViewerSession) {
    viewer
        .apply_window_action(WindowAction::SetImageSort(ImageSortMode::InstanceNumber))
        .expect("sort");
    assert_eq!(viewer.app.image_order(), [2, 1, 0]);
    assert_eq!(viewer.compare_panels[0].app.image_order(), [1, 2, 0]);
}

fn select(viewer: &mut NativeViewerSession, index: usize) {
    viewer
        .apply_window_action(WindowAction::SelectSlice {
            panel_index: 0,
            axis: 0,
            index: Some(index),
        })
        .expect("browse");
}

#[test]
fn sorted_comparison_paint_and_sync_agree_in_patient_space() {
    let _trace = crate::tests::trace();
    let mut viewer = tracing::info_span!("arrange").in_scope(|| paired(false));
    let act = tracing::info_span!("act").entered();
    sort(&mut viewer);
    select(&mut viewer, 2);
    let first = viewer.compare_panels[0].app.axis_slice_info(0).0;
    select(&mut viewer, 0);
    let app = &mut viewer.app;
    app.active_tool = ToolKind::LabelPaint;
    app.label_brush_radius = crate::label::brush::BrushRadius::Voxels(0);
    app.apply_label_at_pointer(0, Some(ImagePoint::new(0.5, 0.5)));
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    let map = app
        .label_editor
        .as_ref()
        .expect("painted label")
        .current_map();
    assert_eq!(map.label_at([2, 0, 0]), 1);
    assert_eq!(map.label_at([0, 0, 0]), 0);
    // x = 10,14 occur at target browse slots 2,1.
    assert_eq!(
        [first, viewer.compare_panels[0].app.axis_slice_info(0).0],
        [2, 1]
    );
}

#[test]
fn sorted_comparison_reorders_the_current_cursor_without_scrolling() {
    let _trace = crate::tests::trace();
    let mut viewer = tracing::info_span!("arrange").in_scope(|| paired(false));
    select(&mut viewer, 0);
    let revision = viewer.app.visual_revision;
    tracing::info_span!("act").in_scope(|| sort(&mut viewer));
    let _assert = tracing::info_span!("assert").entered();
    assert_eq!(viewer.app.axis_slice_info(0).0, 0);
    assert_eq!(viewer.app.linked_cursor.expect("source").voxel()[0], 2);
    assert_eq!(
        viewer.compare_panels[0]
            .app
            .linked_cursor
            .expect("target")
            .voxel()[0],
        1
    );
    assert!(viewer.app.visual_revision > revision);
}

#[test]
fn sorted_comparison_manual_alignment_transfers_signed_travel() {
    let _trace = crate::tests::trace();
    let mut viewer = tracing::info_span!("arrange").in_scope(|| paired(false));
    sort(&mut viewer);
    viewer.compare_panels[0].app.set_slice_for_axis(0, 2);
    let act = tracing::info_span!("act").entered();
    // Anchor source x=12 to target x=10, then advance +2 mm to x=14.
    viewer.align_current_slices();
    select(&mut viewer, 0);
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    assert_eq!(viewer.compare_panels[0].app.axis_slice_info(0).0, 0);
    assert_eq!(
        viewer.compare_panels[0]
            .app
            .linked_cursor
            .expect("target")
            .voxel()[0],
        1
    );
}

#[test]
fn sorted_comparison_intersection_and_projected_cursor_follow_the_image() {
    let _trace = crate::tests::trace();
    let mut viewer = tracing::info_span!("arrange").in_scope(|| paired(true));
    sort(&mut viewer);
    select(&mut viewer, 0);
    viewer.compare_panels[0].app.set_slice_for_axis(0, 2);
    viewer.refresh_frame().expect("show intersecting planes");
    let project = |i: usize, row, col| {
        let [x, y] = viewer.viewports[i].mapping().project([row, col]);
        (
            screen_coordinate(x, "x").expect("x"),
            screen_coordinate(y, "y").expect("y"),
        )
    };
    // x=14 is column center (14-10)/2 + 0.5 on the target.
    let (cx, cy) = project(1, 0.9, 2.5);
    let line = viewer.framebuffer.get_pixel(cx, cy);
    let (x, y) = project(0, 1.15, 0.5);
    tracing::info_span!("act").in_scope(|| {
        viewer
            .handle_events(&[
                WindowEvent::KeyDown {
                    virtual_key: 0x11,
                    repeated: false,
                    modifiers: ModifierState::SHIFT,
                },
                WindowEvent::PointerDown {
                    x,
                    y,
                    button: MouseButton::Left,
                },
            ])
            .expect("held comparison cursor")
    });
    let _assert = tracing::info_span!("assert").entered();
    // z=30 + (1.15-0.5)*1.5 is nearest to 31 mm, target browse slot 1.
    assert_eq!(viewer.compare_panels[0].app.axis_slice_info(0).0, 1);
    assert_eq!(viewer.framebuffer.get_pixel(cx, cy), CROSSHAIR_COLOR);
    assert_eq!(line, metis_platform::Color::rgba(255, 255, 0, 255));
    assert!(viewer.grid_cursor.visible());
    viewer
        .apply_image_sort(ImageSortMode::Position)
        .expect("restore position order");
    assert!(!viewer.grid_cursor.visible());
}
