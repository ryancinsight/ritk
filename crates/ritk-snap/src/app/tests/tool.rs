//! Tool interaction tests: zoom, pan, label undo/redo, window/level, shortcuts.

use super::*;
use crate::tools::interaction::{ImagePoint, ToolState, ViewportOffset};
use crate::ui::tool_kind_for_key;

#[test]
fn zoom_tool_drag_updates_zoom_from_pointer_delta() {
    let mut app = SnapApp::default();
    app.active_tool = ToolKind::Zoom;
    app.zoom = 1.0;
    app.begin_display_drag(app.active_tool, [100.0, 100.0], [1.0; 2]);
    app.update_display_drag([100.0, 80.0]);
    assert!(app.zoom > 1.0, "expected drag-up zoom-in, got {}", app.zoom);
    assert!(app.status_message.starts_with("Zoom:"));
}

#[test]
fn pan_tool_drag_updates_offset_via_ssot() {
    let mut app = SnapApp::default();
    app.active_tool = ToolKind::Pan;
    app.pan_offset = ViewportOffset::new(0.0, 0.0);
    app.begin_display_drag(app.active_tool, [100.0, 100.0], [1.0; 2]);
    app.update_display_drag([130.0, 80.0]);
    // delta = (30.0, -20.0)
    // new_offset = (0, 0) + (30, -20) = (30, -20)
    assert_eq!(app.pan_offset.x(), 30.0);
    assert_eq!(app.pan_offset.y(), -20.0);
}

#[test]
fn pan_tool_drag_with_nonzero_starting_offset() {
    let mut app = SnapApp::default();
    app.active_tool = ToolKind::Pan;
    app.pan_offset = ViewportOffset::new(50.0, 75.0);
    app.begin_display_drag(app.active_tool, [200.0, 150.0], [1.0; 2]);
    app.update_display_drag([220.0, 130.0]);
    // delta = (20.0, -20.0)
    // new_offset = (50, 75) + (20, -20) = (70, 55)
    assert_eq!(app.pan_offset.x(), 70.0);
    assert_eq!(app.pan_offset.y(), 55.0);
}

#[test]
fn pan_tool_drag_zero_delta_preserves_offset() {
    let mut app = SnapApp::default();
    app.active_tool = ToolKind::Pan;
    app.pan_offset = ViewportOffset::new(100.0, 100.0);
    app.begin_display_drag(app.active_tool, [200.0, 150.0], [1.0; 2]);
    app.update_display_drag([200.0, 150.0]);
    // delta = (0.0, 0.0)
    // new_offset = (100, 100) + (0, 0) = (100, 100)
    assert_eq!(app.pan_offset.x(), 100.0);
    assert_eq!(app.pan_offset.y(), 100.0);
}

#[test]
fn pan_pointer_subtraction_overflow_allows_a_valid_update_and_release() {
    let mut app = SnapApp::default();
    app.active_tool = ToolKind::Pan;
    let original = ViewportOffset::new(12.0, -7.0);
    let start = ImagePoint::new(f32::MAX, 10.0);
    app.pan_offset = original;
    app.begin_display_drag(
        app.active_tool,
        [f64::from(start.x()), f64::from(start.y())],
        [1.0; 2],
    );

    app.update_display_drag([-f64::from(f32::MAX), 14.0]);
    assert_eq!(app.pan_offset, original);
    assert_eq!(
        app.status_message,
        "Navigation rejected: the pan displacement must be finite"
    );
    assert_eq!(
        app.tool_state,
        ToolState::Panning {
            start,
            viewport_origin: original,
        }
    );

    let recovered = ImagePoint::new(f32::MAX, 14.0);
    app.update_display_drag([f64::from(recovered.x()), f64::from(recovered.y())]);
    assert_eq!(app.pan_offset, ViewportOffset::new(12.0, -3.0));
    app.on_drag_end(Some(recovered));
    assert_eq!(app.tool_state, ToolState::Idle);
}

#[test]
fn pan_result_overflow_preserves_both_axes_through_immediate_release() {
    let mut app = SnapApp::default();
    app.active_tool = ToolKind::Pan;
    let original = ViewportOffset::new(f32::MAX, 13.0);
    let start = ImagePoint::new(0.0, 0.0);
    let rejected = ImagePoint::new(f32::MAX, 5.0);
    app.pan_offset = original;
    app.begin_display_drag(
        app.active_tool,
        [f64::from(start.x()), f64::from(start.y())],
        [1.0; 2],
    );

    app.update_display_drag([f64::from(rejected.x()), f64::from(rejected.y())]);
    assert_eq!(app.pan_offset, original);
    assert_eq!(
        app.status_message,
        "Navigation rejected: the pan result is outside the viewport range"
    );
    assert_eq!(
        app.tool_state,
        ToolState::Panning {
            start,
            viewport_origin: original,
        }
    );

    app.on_drag_end(Some(rejected));
    assert_eq!(app.pan_offset, original);
    assert_eq!(app.tool_state, ToolState::Idle);
}

#[test]
fn label_shortcut_undo_redo_updates_map_and_status() {
    let mut app = SnapApp::default();
    let mut editor = crate::label::LabelEditor::new([2, 2, 2]);
    let _ = editor.paint_voxel([0, 0, 0]).expect("paint must succeed");
    app.label_editor = Some(editor);

    app.undo_label_edit_shortcut();
    let label_after_undo = app
        .label_editor
        .as_ref()
        .expect("editor")
        .current_map()
        .label_at([0, 0, 0]);
    assert_eq!(label_after_undo, 0);
    assert_eq!(app.status_message, "Segmentation undo.");

    app.redo_label_edit_shortcut();
    let label_after_redo = app
        .label_editor
        .as_ref()
        .expect("editor")
        .current_map()
        .label_at([0, 0, 0]);
    assert_eq!(label_after_redo, 1);
    assert_eq!(app.status_message, "Segmentation redo.");
}

/// Window/Level drag updates center and width through the SSOT mapping.
///
/// Drag (dx=+10, dy=-5) with default sensitivity 4.0:
/// new_width = 400 + 10*4 = 440
/// new_center = 40 − (−5)*4 = 60
#[test]
fn window_level_drag_updates_center_and_width_via_ssot() {
    let mut app = SnapApp::default();
    app.viewer_state.window = crate::render::FileWindow::try_new(40.0, 400.0);
    let revision = app.visual_revision;
    app.begin_display_drag(ToolKind::WindowLevel, [100.0, 100.0], [1.0; 2]);
    app.update_display_drag([110.0, 95.0]);

    let window = app.viewer_state.window.expect("window set");
    let new_center = window.center;
    let new_width = window.width.get();
    // Analytical: center = 40 − (−5)*4 = 60, width = 400 + 10*4 = 440
    assert_eq!(new_center, 60.0_f32, "center mismatch");
    assert_eq!(new_width, 440.0_f32, "width mismatch");
    assert!(app.visual_revision > revision);
}

/// Tool shortcut 'L' selects MeasureLength tool.
#[test]
fn tool_shortcut_l_selects_measure_length() {
    let mut app = SnapApp::default();
    app.active_tool = ToolKind::Pan; // different tool initially
    if let Some(tool) = tool_kind_for_key(egui::Key::L) {
        app.active_tool = tool;
    }
    assert_eq!(app.active_tool, ToolKind::MeasureLength);
}

/// Tool shortcut 'A' selects MeasureAngle tool.
#[test]
fn tool_shortcut_a_selects_measure_angle() {
    let mut app = SnapApp::default();
    app.active_tool = ToolKind::Pan;
    if let Some(tool) = tool_kind_for_key(egui::Key::A) {
        app.active_tool = tool;
    }
    assert_eq!(app.active_tool, ToolKind::MeasureAngle);
}

/// Tool shortcut 'R' selects RoiRect tool.
#[test]
fn tool_shortcut_r_selects_roi_rect() {
    let mut app = SnapApp::default();
    app.active_tool = ToolKind::Zoom;
    if let Some(tool) = tool_kind_for_key(egui::Key::R) {
        app.active_tool = tool;
    }
    assert_eq!(app.active_tool, ToolKind::RoiRect);
}

/// Tool shortcut 'E' selects RoiEllipse tool.
#[test]
fn tool_shortcut_e_selects_roi_ellipse() {
    let mut app = SnapApp::default();
    app.active_tool = ToolKind::MeasureLength;
    if let Some(tool) = tool_kind_for_key(egui::Key::E) {
        app.active_tool = tool;
    }
    assert_eq!(app.active_tool, ToolKind::RoiEllipse);
}

/// Tool shortcut 'H' selects PointHu tool.
#[test]
fn tool_shortcut_h_selects_point_hu() {
    let mut app = SnapApp::default();
    app.active_tool = ToolKind::WindowLevel;
    if let Some(tool) = tool_kind_for_key(egui::Key::H) {
        app.active_tool = tool;
    }
    assert_eq!(app.active_tool, ToolKind::PointHu);
}

/// RadiAnt DICOM Viewer 2021.2 manual, p. 102, assigns P to Pencil.
#[test]
fn tool_shortcut_p_selects_pencil() {
    let mut app = SnapApp::default();
    app.active_tool = ToolKind::Zoom;
    let context = egui::Context::default();

    drop(context.run(
        egui::RawInput {
            events: vec![egui::Event::Key {
                key: egui::Key::P,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: egui::Modifiers::NONE,
            }],
            ..egui::RawInput::default()
        },
        |context| app.consume_global_shortcuts(context),
    ));

    assert_eq!(app.active_tool, ToolKind::Pencil);
}

/// Tool shortcut 'Z' selects Zoom tool.
#[test]
fn tool_shortcut_z_selects_zoom() {
    let mut app = SnapApp::default();
    app.active_tool = ToolKind::WindowLevel;
    if let Some(tool) = tool_kind_for_key(egui::Key::Z) {
        app.active_tool = tool;
    }
    assert_eq!(app.active_tool, ToolKind::Zoom);
}

/// Tool shortcut 'W' selects WindowLevel tool.
#[test]
fn tool_shortcut_w_selects_window_level() {
    let mut app = SnapApp::default();
    app.active_tool = ToolKind::Pan;
    if let Some(tool) = tool_kind_for_key(egui::Key::W) {
        app.active_tool = tool;
    }
    assert_eq!(app.active_tool, ToolKind::WindowLevel);
}

/// Tool shortcut 'B' selects LabelPaint tool.
#[test]
fn tool_shortcut_b_selects_label_paint() {
    let mut app = SnapApp::default();
    app.active_tool = ToolKind::Zoom;
    if let Some(tool) = tool_kind_for_key(egui::Key::B) {
        app.active_tool = tool;
    }
    assert_eq!(app.active_tool, ToolKind::LabelPaint);
}

#[cfg(not(feature = "eframe-shell"))]
#[test]
fn read_only_study_defers_dense_labels_until_valid_paint() {
    use ritk_annotation::LabelId;

    let mut app = SnapApp::default();
    app.load_volume(test_volume([2, 3, 5]), "first study".into());
    assert!(app.label_editor.is_none());
    app.label_brush_radius = 0;
    app.active_tool = ToolKind::LabelErase;
    app.apply_label_at_pointer(0, Some(ImagePoint::new(0.5, 0.5)));
    assert!(app.label_editor.is_none());
    app.active_tool = ToolKind::LabelPaint;
    app.apply_label_at_pointer(0, None);
    assert!(app.label_editor.is_none());
    let slice = app.axis_slice_info(0).0;
    app.apply_label_at_pointer(0, Some(ImagePoint::new(0.5, 0.5)));
    let editor = app
        .label_editor
        .as_mut()
        .expect("paint materializes labels");
    assert_eq!(editor.current_map().label_at([slice, 0, 0]), LabelId(1));
    assert!(editor.undo());
    assert_eq!(editor.current_map().label_at([slice, 0, 0]), LabelId(0));
    assert!(editor.redo());
    assert_eq!(editor.current_map().label_at([slice, 0, 0]), LabelId(1));
    app.load_volume(test_volume([2, 3, 5]), "replacement study".into());
    assert!(app.label_editor.is_none());
}
