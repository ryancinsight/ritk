//! Drive the visible menu and inspect both editor state and rendered pixels.
use super::*;
use metis_platform::Color;
use ritk_annotation::{LabelTable, RgbaBytes, Visibility};

fn open(viewer: &mut NativeViewerSession) {
    click(viewer, 460, 15);
}

fn editor(viewer: &NativeViewerSession) -> &crate::label::LabelEditor {
    viewer.app.label_editor.as_ref().expect("label editor")
}

#[test]
fn label_list_selects_sparse_paint_target_and_shows_palette() {
    let _trace = crate::tests::trace();
    let mut viewer = tracing::info_span!("arrange").in_scope(imported);
    viewer.refresh_frame().expect("frame");
    tracing::info_span!("act").in_scope(|| open(&mut viewer));
    tracing::info_span!("assert").in_scope(|| {
        assert_eq!(
            viewer.framebuffer.get_pixel(458, 72),
            Color::rgb(154, 155, 150)
        );
        assert_eq!(
            viewer.framebuffer.get_pixel(458, 100),
            Color::rgb(55, 124, 44)
        );
    });
    click(&mut viewer, 510, 100);
    assert_eq!(editor(&viewer).active_label_id(), 7);
    assert!(!editor(&viewer).can_undo());
    file_command(&mut viewer, 10);
    viewer
        .apply_window_action(WindowAction::SelectTool(ToolKind::LabelPaint))
        .expect("paint");
    let (x, y) = background(&viewer, 1.5);
    click(&mut viewer, x, y);
    assert_eq!(editor(&viewer).current_map().as_slice()[81], 7);
    history(&mut viewer, 0x5a, ModifierState::CONTROL);
    open(&mut viewer);
    click(&mut viewer, 510, 72);
    assert_eq!(editor(&viewer).active_label_id(), 2);
    assert!(editor(&viewer).can_redo());
}

#[test]
fn label_list_hides_a_different_id_without_retargeting_paint() {
    let _trace = crate::tests::trace();
    let mut viewer = tracing::info_span!("arrange").in_scope(imported);
    viewer.refresh_frame().expect("frame");
    let visible = viewer.views[0].frame.clone();
    let visibility = |v: &NativeViewerSession| {
        editor(v)
            .current_map()
            .table
            .get_label(7)
            .expect("seven")
            .visible
    };
    tracing::info_span!("act").in_scope(|| {
        open(&mut viewer);
        click(&mut viewer, 705, 100);
    });
    tracing::info_span!("assert").in_scope(|| {
        assert_eq!(visibility(&viewer), Visibility::Hidden);
        assert_eq!(editor(&viewer).active_label_id(), 2);
        assert_ne!(viewer.views[0].frame, visible);
    });
    open(&mut viewer);
    let left = MouseButton::Left;
    viewer
        .handle_events(&[
            WindowEvent::KeyDown {
                virtual_key: 0x5a,
                repeated: false,
                modifiers: ModifierState::CONTROL,
            },
            down(705, 100, left),
            up(705, 100, left),
        ])
        .expect("undo then displayed Show");
    assert!(editor(&viewer).can_redo());
    assert_eq!(viewer.views[0].frame, visible);
    history(&mut viewer, 0x59, ModifierState::CONTROL);
    assert_eq!(visibility(&viewer), Visibility::Hidden);
    open(&mut viewer);
    click(&mut viewer, 705, 100);
    assert_eq!(viewer.views[0].frame, visible);
}

#[test]
fn label_list_pages_past_control_capacity_and_excludes_background() {
    let _trace = crate::tests::trace();
    let mut viewer = tracing::info_span!("arrange").in_scope(imported);
    let mut table = LabelTable::new();
    for i in 0..=73 {
        table
            .add_label(i * 2, format!("Region {i}"), RgbaBytes([11, 75, 179, 255]))
            .expect("entry");
    }
    viewer.app.label_editor =
        Some(crate::label::LabelEditor::with_table([3, 4, 8], table, 2).expect("editor"));
    viewer.refresh_frame().expect("frame");
    tracing::info_span!("act").in_scope(|| {
        open(&mut viewer);
        for _ in 0..6 {
            click(&mut viewer, 680, 408);
        }
        click(&mut viewer, 510, 72);
    });
    tracing::info_span!("assert").in_scope(|| assert_eq!(editor(&viewer).active_label_id(), 146));
    open(&mut viewer);
    click(&mut viewer, 680, 408);
    click(&mut viewer, 510, 408);
    click(&mut viewer, 510, 100);
    assert_eq!(editor(&viewer).active_label_id(), 4);
    open(&mut viewer);
    click(&mut viewer, 510, 44);
    assert_eq!(editor(&viewer).active_label_id(), 1);
    history(&mut viewer, 0x5a, ModifierState::CONTROL);
    assert_eq!(editor(&viewer).active_label_id(), 4);
    viewer
        .handle_events(&[WindowEvent::Resized {
            width: 640,
            height: 422,
        }])
        .expect("short window");
    open(&mut viewer);
    click(&mut viewer, 500, 401); // status bar, never a page button
    assert_eq!(viewer.window_chrome.open_menu(), None);
}
