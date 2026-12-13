//! Actual workstation menu and key routing with a sparse imported map.
use super::label_planes::imported;
use super::pointer_capture::{down, up};
use super::*;
use crate::tools::kind::ToolKind;
use metis_platform::native::MouseButton;

fn history(viewer: &mut NativeViewerSession, key: u32, modifiers: ModifierState) {
    viewer
        .handle_events(&[WindowEvent::KeyDown {
            virtual_key: key,
            repeated: false,
            modifiers,
        }])
        .expect("history shortcut");
}

fn click(viewer: &mut NativeViewerSession, x: i32, y: i32) {
    let left = MouseButton::Left;
    viewer
        .handle_events(&[down(x, y, left), up(x, y, left)])
        .expect("left click");
}

#[test]
fn label_controls_restore_edited_voxels_and_pixels_using_both_redo_chords() {
    let _trace = crate::tests::trace();
    let mut viewer = tracing::info_span!("arrange").in_scope(imported);
    viewer.app.label_brush_radius = crate::label::brush::BrushRadius::Voxels(0);
    viewer
        .apply_window_action(WindowAction::SelectTool(ToolKind::LabelPaint))
        .expect("paint");
    viewer.refresh_frame().expect("before paint");
    let (x, y) = background(&viewer, 1.5);
    let snapshot = |v: &NativeViewerSession| {
        (
            v.app
                .label_editor
                .as_ref()
                .expect("editor")
                .current_map()
                .as_slice()
                .to_vec(),
            v.framebuffer.get_pixel(x, y),
        )
    };
    let original = snapshot(&viewer);
    tracing::info_span!("act").in_scope(|| click(&mut viewer, x, y));
    let painted = snapshot(&viewer);
    let mut expected = original.0.clone();
    assert_eq!(expected[81], 0);
    expected[81] = 2;
    assert_eq!(painted.0, expected);
    assert_ne!(painted.1, original.1);
    let ctrl = ModifierState::CONTROL;
    for (key, mods) in [(0x59, ctrl), (0x5a, ctrl | ModifierState::SHIFT)] {
        tracing::info_span!("act").in_scope(|| history(&mut viewer, 0x5a, ctrl));
        tracing::info_span!("assert").in_scope(|| assert_eq!(snapshot(&viewer), original));
        tracing::info_span!("act").in_scope(|| history(&mut viewer, key, mods));
        tracing::info_span!("assert").in_scope(|| assert_eq!(snapshot(&viewer), painted));
    }
    assert_eq!(viewer.app.active_tool, ToolKind::LabelPaint);
}

#[test]
fn label_controls_cycle_foreground_and_undo_visibility_in_the_display() {
    let _trace = crate::tests::trace();
    let mut viewer = tracing::info_span!("arrange").in_scope(imported);
    viewer.refresh_frame().expect("before hiding");
    let visible = viewer.views[0].frame.clone();
    let active = |v: &NativeViewerSession| {
        v.app
            .label_editor
            .as_ref()
            .expect("editor")
            .active_label_id()
    };
    tracing::info_span!("act").in_scope(|| file_command(&mut viewer, 5));
    tracing::info_span!("assert").in_scope(|| assert_eq!(active(&viewer), 7));
    file_command(&mut viewer, 6);
    let hidden = viewer.views[0].frame.clone();
    assert_ne!(visible, hidden);
    viewer
        .apply_window_action(WindowAction::SelectTool(ToolKind::LabelPaint))
        .expect("paint");
    let (x, y) = background(&viewer, 1.5);
    click(&mut viewer, x, y);
    let map = viewer
        .app
        .label_editor
        .as_ref()
        .expect("editor")
        .current_map();
    assert_eq!(map.label_at([2, 2, 1]), 0);
    assert_eq!(map.count_label(7), 1);
    history(&mut viewer, 0x5a, ModifierState::CONTROL);
    assert_eq!(visible, viewer.views[0].frame);
    history(&mut viewer, 0x59, ModifierState::CONTROL);
    assert_eq!(hidden, viewer.views[0].frame);
    file_command(&mut viewer, 5);
    assert_eq!(active(&viewer), 2);
}

fn background(viewer: &NativeViewerSession, column: f64) -> (i32, i32) {
    use super::super::layout::screen_coordinate;
    let image = viewer.viewports[0].image;
    // Acquired plane 2, row 2, columns 1 and 2 start as background.
    (
        screen_coordinate(image.x + image.width * column / 8.0, "x").expect("column"),
        screen_coordinate(image.y + image.height * 5.0 / 8.0, "y").expect("row"),
    )
}

#[test]
fn label_controls_reject_mid_stroke_undo_without_losing_pointer_capture() {
    let _trace = crate::tests::trace();
    let mut viewer = tracing::info_span!("arrange").in_scope(imported);
    viewer.app.label_brush_radius = crate::label::brush::BrushRadius::Voxels(0);
    viewer
        .apply_window_action(WindowAction::SelectTool(ToolKind::LabelPaint))
        .expect("paint");
    viewer.refresh_frame().expect("layout");
    let left = MouseButton::Left;
    let (x, y) = background(&viewer, 1.5);
    viewer.handle_events(&[down(x, y, left)]).expect("start");
    tracing::info_span!("act").in_scope(|| history(&mut viewer, 0x5a, ModifierState::CONTROL));
    let (x, y) = background(&viewer, 2.5);
    viewer
        .handle_events(&[WindowEvent::PointerMove { x, y }, up(x, y, left)])
        .expect("finish stroke");
    let pair = |v: &NativeViewerSession| {
        v.app
            .label_editor
            .as_ref()
            .expect("editor")
            .current_map()
            .as_slice()[81..83]
            .to_vec()
    };
    tracing::info_span!("assert").in_scope(|| assert_eq!(pair(&viewer), [2, 2]));
    history(&mut viewer, 0x5a, ModifierState::CONTROL);
    assert_eq!(pair(&viewer), [0, 0]);
    // A redo branch still owns edits. Reject before opening the picker.
    for row in [3, 4] {
        click(&mut viewer, 20, 15);
        click(&mut viewer, 20, 44 + row * 28);
        assert!(viewer
            .app
            .status_message
            .starts_with("Label edits retained"));
        assert_eq!(pair(&viewer), [0, 0]);
    }
    history(&mut viewer, 0x59, ModifierState::CONTROL);
    assert_eq!(pair(&viewer), [2, 2]);
}

fn file_command(viewer: &mut NativeViewerSession, row: i32) {
    click(viewer, 20, 15);
    click(viewer, 20, 44 + row * 28);
}

#[test]
fn label_controls_create_and_paint_on_a_fresh_study_as_separate_edits() {
    let _trace = crate::tests::trace();
    let (mut viewer, _root) = tracing::info_span!("arrange").in_scope(|| {
        super::support::session_with_volume(crate::app::tests::test_volume([3, 4, 8]))
    });
    viewer.app.set_slice_for_axis(0, 2);
    viewer.app.label_brush_radius = crate::label::brush::BrushRadius::Voxels(0);
    viewer.refresh_frame().expect("before creation");
    assert!(viewer.app.label_editor.is_none());
    let (x, y) = background(&viewer, 1.5);
    let before = viewer.framebuffer.get_pixel(x, y);
    tracing::info_span!("act").in_scope(|| file_command(&mut viewer, 9));
    tracing::info_span!("assert").in_scope(|| {
        let editor = viewer.app.label_editor.as_ref().expect("created editor");
        assert_eq!(editor.active_label_id(), 2);
        let entry = editor.current_map().table.get_label(2).expect("label 2");
        assert_eq!(entry.name, "Label 2");
        assert_eq!(entry.color.0, [154, 155, 150, 180]);
        assert_eq!(editor.current_map().count_label(0), 96);
        assert_eq!(viewer.framebuffer.get_pixel(x, y), before);
    });
    viewer
        .apply_window_action(WindowAction::SelectTool(ToolKind::LabelPaint))
        .expect("paint");
    click(&mut viewer, x, y);
    let painted = viewer.framebuffer.get_pixel(x, y);
    assert_ne!(painted, before);
    let state = |v: &NativeViewerSession| {
        let editor = v.app.label_editor.as_ref().expect("editor");
        let map = editor.current_map();
        (
            editor.active_label_id().0,
            map.table.len(),
            map.label_at([2, 2, 1]).0,
        )
    };
    assert_eq!(state(&viewer), (2, 2, 2));
    for (key, expected) in [
        (0x5a, (2, 2, 0)),
        (0x5a, (1, 1, 0)),
        (0x59, (2, 2, 0)),
        (0x59, (2, 2, 2)),
    ] {
        history(&mut viewer, key, ModifierState::CONTROL);
        assert_eq!(state(&viewer), expected);
    }
    assert_eq!(viewer.framebuffer.get_pixel(x, y), painted);
}

#[test]
fn label_controls_fill_sparse_gaps_and_preserve_imported_metadata() {
    let _trace = crate::tests::trace();
    let mut viewer = tracing::info_span!("arrange").in_scope(imported);
    viewer.refresh_frame().expect("layout");
    let original = viewer
        .app
        .label_editor
        .as_ref()
        .expect("editor")
        .current_map()
        .clone();
    file_command(&mut viewer, 5);
    for id in [1, 3] {
        tracing::info_span!("act").in_scope(|| file_command(&mut viewer, 9));
        let _assert = tracing::info_span!("assert").entered();
        let editor = viewer.app.label_editor.as_ref().expect("editor");
        assert_eq!(editor.active_label_id(), id);
        assert_eq!(editor.current_map().as_slice(), original.as_slice());
        for entry in original.table.entries() {
            assert_eq!(editor.current_map().table.get_label(entry.id), Some(entry));
        }
    }
    for id in [1, 7] {
        history(&mut viewer, 0x5a, ModifierState::CONTROL);
        assert_eq!(
            viewer
                .app
                .label_editor
                .as_ref()
                .expect("editor")
                .active_label_id(),
            id
        );
    }
    let restored = viewer
        .app
        .label_editor
        .as_ref()
        .expect("editor")
        .current_map();
    assert_eq!(restored.table, original.table);
    assert_eq!(restored.as_slice(), original.as_slice());
}

mod brush;
mod list;
