//! Sorting changes navigation order, never which image owns a measurement.
use super::{
    paired, screen_coordinate, select, sort, ImageSortMode, ModifierState, MouseButton,
    NativeViewerSession, ToolKind, WindowAction, WindowEvent,
};
use crate::tools::interaction::{Annotation, AnnotationLocation};
use metis_platform::{native::NativeApplication, Color};

const SOURCE: AnnotationLocation = AnnotationLocation { plane: 0, slice: 2 };
const LEFT: MouseButton = MouseButton::Left;

fn sorted(tool: ToolKind) -> NativeViewerSession {
    let mut viewer = paired(false);
    sort(&mut viewer);
    select(&mut viewer, 0);
    viewer
        .apply_window_action(WindowAction::SelectTool(tool))
        .expect("select tool");
    viewer.refresh_frame().expect("sorted image");
    viewer
}

fn restore(viewer: &mut NativeViewerSession) {
    viewer
        .apply_window_action(WindowAction::SetImageSort(ImageSortMode::Position))
        .expect("restore position order");
}

fn press(x: i32, y: i32) -> WindowEvent {
    WindowEvent::PointerDown { x, y, button: LEFT }
}

fn release(x: i32, y: i32) -> WindowEvent {
    WindowEvent::PointerUp { x, y, button: LEFT }
}

fn click(viewer: &mut NativeViewerSession, x: i32, y: i32) {
    viewer
        .handle_events(&[press(x, y), release(x, y)])
        .expect("click");
}

fn point(viewer: &mut NativeViewerSession) -> (i32, i32) {
    let [x, y] = viewer.viewports[0].mapping().project([0.5, 1.5]);
    let x = screen_coordinate(x, "column").expect("column");
    let y = screen_coordinate(y, "row").expect("row");
    click(viewer, x, y);
    (x, y)
}

#[test]
fn sorted_point_reads_the_displayed_ct_sample() {
    let _trace = crate::tests::trace();
    let mut viewer = tracing::info_span!("arrange").in_scope(|| sorted(ToolKind::PointHu));
    tracing::info_span!("act").in_scope(|| point(&mut viewer));
    let _assert = tracing::info_span!("assert").entered();
    let [Annotation::HuPoint {
        value, location, ..
    }] = viewer.app.annotations.as_slice()
    else {
        panic!("one point expected");
    };
    // [2,0,1] contains 170. The Part 10 slope and intercept give 2*170 - 20.
    assert_eq!(*value, 320.0);
    assert_eq!(*location, Some(SOURCE));
    let snapshot = crate::session::ViewerSessionSnapshot {
        annotations: viewer.app.annotations.clone(),
        ..Default::default()
    };
    let dir = tempfile::tempdir().expect("session directory");
    let path = dir.path().join("marked.json");
    crate::session::save_to_file(&snapshot, &path).expect("save measurement");
    let restored = crate::session::load_from_file(&path).expect("load measurement");
    assert_eq!(restored.annotations, viewer.app.annotations);
    assert!(viewer
        .app
        .status_message
        .starts_with("Value at [2,0,1]: 320"));
    assert_eq!(viewer.views[0].slice_index, 0);
}

#[test]
fn sorted_point_overlay_follows_the_file_after_resorting() {
    let _trace = crate::tests::trace();
    let mut viewer = tracing::info_span!("arrange").in_scope(|| sorted(ToolKind::PointHu));
    let act = tracing::info_span!("act").entered();
    let (x, y) = point(&mut viewer);
    let pixel = |viewer: &NativeViewerSession| viewer.framebuffer.get_pixel(x, y);
    let initial = pixel(&viewer);
    restore(&mut viewer);
    let different_file = pixel(&viewer);
    select(&mut viewer, 2);
    viewer.refresh_frame().expect("return to the marked file");
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    let cyan = Color::rgba(0, 255, 255, 255);
    assert_eq!(initial, cyan);
    assert_ne!(different_file, cyan);
    assert_eq!(pixel(&viewer), cyan);
    assert_eq!(viewer.views[0].slice_index, 2);
}

#[test]
fn sorted_cobb_preview_survives_a_no_op_and_ends_on_a_changed_file() {
    let _trace = crate::tests::trace();
    let mut viewer = tracing::info_span!("arrange").in_scope(|| sorted(ToolKind::MeasureCobb));
    let act = tracing::info_span!("act").entered();
    let (x, y) = viewer.viewports[0].center();
    viewer
        .handle_events(&[
            press(x - 16, y),
            WindowEvent::PointerMove { x: x + 16, y },
            release(x + 16, y),
        ])
        .expect("first Cobb segment");
    select(&mut viewer, 0);
    viewer.refresh_frame().expect("pending preview");
    let pending = viewer.app.cobb_location();
    let preview = viewer.framebuffer.get_pixel(x, y);
    restore(&mut viewer);
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    assert_eq!(preview, Color::rgba(255, 255, 0, 255));
    assert_eq!(viewer.app.cobb_location(), None);
    assert_eq!(pending, Some(SOURCE));
    assert!(viewer.app.annotations.is_empty());
}

#[test]
fn sorted_polygon_delete_is_scoped_to_its_physical_image() {
    let _trace = crate::tests::trace();
    let mut viewer = tracing::info_span!("arrange").in_scope(|| sorted(ToolKind::RoiClosedPolygon));
    let act = tracing::info_span!("act").entered();
    let (x, y) = viewer.viewports[0].center();
    click(&mut viewer, x - 16, y);
    click(&mut viewer, x + 16, y);
    click(&mut viewer, x, y + 16);
    viewer
        .handle_events(&[
            press(x, y + 16),
            WindowEvent::PointerDoubleClick {
                x,
                y: y + 16,
                button: LEFT,
            },
            release(x, y + 16),
        ])
        .expect("close polygon");
    viewer
        .apply_window_action(WindowAction::SelectTool(ToolKind::Pan))
        .expect("select Pan");
    click(&mut viewer, x, y);
    let selected = viewer.app.pointer.selected_annotation;
    let delete = WindowEvent::KeyDown {
        virtual_key: 0x2e,
        repeated: false,
        modifiers: ModifierState::NONE,
    };
    restore(&mut viewer);
    viewer
        .handle_events(std::slice::from_ref(&delete))
        .expect("delete on other file");
    let retained = viewer.app.annotations.clone();
    select(&mut viewer, 2);
    viewer.refresh_frame().expect("owning file");
    click(&mut viewer, x, y);
    viewer
        .handle_events(&[delete])
        .expect("delete on owning file");
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    assert_eq!(selected, Some(0));
    assert_eq!(retained.len(), 1);
    assert_eq!(retained[0].location(), Some(SOURCE));
    assert!(viewer.app.annotations.is_empty());
}

#[test]
fn sorted_length_anchor_expires_when_sort_changes_plane_and_calibration_follows_the_file() {
    let _trace = crate::tests::trace();
    let mut viewer = tracing::info_span!("arrange").in_scope(|| sorted(ToolKind::MeasureLength));
    let act = tracing::info_span!("act").entered();
    let (x, y) = viewer.viewports[0].center();
    click(&mut viewer, x - 16, y);
    restore(&mut viewer);
    sort(&mut viewer);
    click(&mut viewer, x, y);
    let premature = viewer.app.annotations.len();
    click(&mut viewer, x + 16, y);
    let reference = viewer.app.length_calibration_reference();
    let calibrated = viewer.app.set_length_calibration(reference, Some(1.0));
    restore(&mut viewer);
    let other = viewer.app.has_length_calibration();
    select(&mut viewer, 2);
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    assert_eq!(premature, 0);
    assert_eq!(viewer.app.annotations.len(), 1);
    assert_eq!(viewer.app.annotations[0].location(), Some(SOURCE));
    assert!(calibrated && !other && viewer.app.has_length_calibration());
}

fn advance() -> WindowEvent {
    WindowEvent::KeyDown {
        virtual_key: 0x28,
        repeated: false,
        modifiers: ModifierState::NONE,
    }
}

#[test]
fn sorted_held_click_cannot_transfer_to_a_different_file() {
    let _trace = crate::tests::trace();
    for tool in [
        ToolKind::PointHu,
        ToolKind::MeasureAngle,
        ToolKind::RoiClosedPolygon,
        ToolKind::MeasureLength,
    ] {
        let mut viewer = tracing::info_span!("arrange", ?tool).in_scope(|| sorted(tool));
        let (x, y) = viewer.viewports[0].center();
        if tool != ToolKind::PointHu {
            click(&mut viewer, x - 16, y);
            assert!(viewer.app.tool_state.is_pending_measurement());
        }
        tracing::info_span!("act").in_scope(|| {
            viewer
                .handle_events(&[press(x, y), advance(), release(x, y)])
                .expect("scroll during click")
        });
        let _assert = tracing::info_span!("assert").entered();
        assert_eq!(viewer.app.axis_slice_info(0).0, 1);
        assert!(viewer.app.annotations.is_empty(), "{tool:?}");
        assert!(viewer.app.tool_state.is_idle(), "{tool:?}");
        click(&mut viewer, x, y);
        if tool == ToolKind::PointHu {
            assert_eq!(
                viewer.app.annotations[0].location(),
                Some(AnnotationLocation { plane: 0, slice: 1 })
            );
        } else {
            assert!(viewer.app.tool_state.is_pending_measurement());
        }
    }
}

#[test]
fn sorted_navigation_preserves_display_drag_and_drops_suspended_anchor() {
    let _trace = crate::tests::trace();
    let mut viewer = tracing::info_span!("arrange").in_scope(|| sorted(ToolKind::MeasureLength));
    let (x, y) = viewer.viewports[0].center();
    click(&mut viewer, x, y);
    let before = viewer.app.zoom;
    let button = MouseButton::Right;
    tracing::info_span!("act").in_scope(|| {
        viewer
            .handle_events(&[
                WindowEvent::PointerDown { x, y, button },
                advance(),
                WindowEvent::PointerMove { x, y: y + 16 },
                WindowEvent::PointerUp {
                    x,
                    y: y + 16,
                    button,
                },
            ])
            .expect("zoom through a file change")
    });
    let _assert = tracing::info_span!("assert").entered();
    assert_eq!(viewer.app.axis_slice_info(0).0, 1);
    assert_ne!(viewer.app.zoom, before);
    assert!(viewer.app.tool_state.is_idle());
    assert!(viewer.app.annotations.is_empty());
}
