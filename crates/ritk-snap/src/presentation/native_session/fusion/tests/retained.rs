//! A derived pane has no series index. Its edits live on the retained
//! primary grid, even when another pane is visible or owns keyboard focus.
use super::*;
use metis_platform::native::MouseButton;
use std::time::{Duration, Instant};

fn edited(folder: &std::path::Path) -> Result<NativeViewerSession> {
    let mut viewer = comparison(folder, SECONDARY)?;
    viewer.fuse_selection(Order::SecondOverFirst);
    assert_eq!(viewer.active_panel, 2);
    paint(viewer.active_app_mut());
    viewer.refresh_frame()?;
    Ok(viewer)
}

fn paint(app: &mut SnapApp) {
    let editor = app.ensure_label_editor().expect("loaded primary");
    assert_eq!(editor.paint_voxel([1, 1, 0]).expect("in bounds"), 1);
}

fn retained(app: &SnapApp, frame: &PresentationFrame) {
    assert!(app.overlays.has_fusion());
    let editor = app.label_editor.as_ref().expect("label edits retained");
    assert!(editor.can_undo());
    assert_eq!(editor.current_map().label_at([1, 1, 0]), 1);
    // The painted cell covers gray 86 with 180/255 opaque red.
    let mut cells = [86, 106, 94, 100, 119, 139, 70, 76].map(|x| [x, x, x, 255]);
    cells[0] = [205, 25, 25, 255];
    assert_eq!(frame.rgba(), cells.as_flattened());
}

fn key(virtual_key: u32) -> WindowEvent {
    WindowEvent::KeyDown {
        virtual_key,
        repeated: false,
        modifiers: ModifierState::NONE,
    }
}

fn active_series(viewer: &NativeViewerSession) -> usize {
    viewer
        .series_browser
        .as_ref()
        .expect("study")
        .active_index()
}

#[test]
fn home_and_end_protect_the_actual_owner_after_maximize() -> Result<()> {
    let _trace = crate::tests::trace();
    let dir = tempfile::tempdir()?;
    tracing::info_span!("arrange").in_scope(|| write(dir.path()))?;
    for maximize in [false, true] {
        let mut viewer = edited(dir.path())?;
        if maximize {
            assert!(viewer.toggle_panel_maximize(2)?);
            viewer.refresh_frame()?;
        }
        let card = active_series(&viewer);
        for code in [0x24, 0x23] {
            viewer.active_app_mut().status_message.clear();
            tracing::info_span!("act", code, maximize)
                .in_scope(|| viewer.handle_events(&[key(code)]))?;
            let _assert = tracing::info_span!("assert").entered();
            assert_eq!(viewer.active_panel, if maximize { 0 } else { 2 });
            assert_eq!(active_series(&viewer), card);
            assert!(viewer.active_app().status_message.contains("fusion pane"));
            let view = if maximize {
                &viewer.views[0]
            } else {
                &viewer.compare_panels[1].view
            };
            retained(viewer.active_app(), view.frame());
        }
    }
    Ok(())
}

#[test]
fn f4_refuses_to_discard_hidden_and_maximized_edits_until_explicit_close() -> Result<()> {
    let _trace = crate::tests::trace();
    let dir = tempfile::tempdir()?;
    tracing::info_span!("arrange").in_scope(|| write(dir.path()))?;
    for maximize in [false, true] {
        let mut viewer = edited(dir.path())?;
        if maximize {
            viewer.toggle_panel_maximize(2)?;
        } else {
            viewer.set_workspace_layout(WorkspaceLayout::Panels(
                PanelGrid::new(2, 1).expect("two panes"),
            ))?;
        }
        viewer.refresh_frame()?;
        let state = (
            viewer.workspace_layout,
            viewer.active_panel,
            active_series(&viewer),
        );
        let pick = |viewer: &mut NativeViewerSession| -> Result<()> {
            viewer.handle_events(&[key(0x73)])?;
            assert!(viewer.window_chrome.multi_series_dialog_is_open());
            viewer.handle_events(&[key(0x20), key(0x28), key(0x20), key(0x0d)])?;
            assert!(!viewer.window_chrome.multi_series_dialog_is_open());
            Ok(())
        };
        tracing::info_span!("act", maximize).in_scope(|| pick(&mut viewer))?;
        let _assert = tracing::info_span!("assert").entered();
        assert_eq!(
            (
                viewer.workspace_layout,
                viewer.active_panel,
                active_series(&viewer)
            ),
            state
        );
        assert!(viewer.active_app().status_message.contains("fusion pane"));
        viewer.set_workspace_layout(WorkspaceLayout::Panels(
            PanelGrid::new(3, 1).expect("three panes"),
        ))?;
        viewer.refresh_frame()?;
        let pane = &viewer.compare_panels[1];
        retained(&pane.app, pane.view.frame());
        assert!(viewer.close_panel(2)?);
        pick(&mut viewer)?;
        viewer.wait_for_series_loads();
        assert_eq!(viewer.primary_series_index, Some(0));
        assert_eq!(viewer.compare_panels.len(), 1);
        assert_eq!(viewer.compare_panels[0].series_index, Some(1));
    }
    Ok(())
}

#[test]
fn dragging_checks_the_drop_target_and_allows_source_replacement() -> Result<()> {
    let _trace = crate::tests::trace();
    let dir = tempfile::tempdir()?;
    let arrange = tracing::info_span!("arrange").entered();
    write(dir.path())?;
    let mut viewer = edited(dir.path())?;
    viewer.handle_events(&[key(9)])?;
    assert_eq!(viewer.active_panel, 0);
    let card = active_series(&viewer);
    let browser = viewer.series_browser.as_ref().expect("study");
    let (x, y) = viewer
        .window_chrome
        .series_card_center(
            viewer.framebuffer.width(),
            viewer.framebuffer.height(),
            viewer.active_app(),
            viewer.workspace_layout,
            browser,
            2,
        )?
        .expect("third series card");
    drop(arrange);
    for target in [2, 1] {
        let (end_x, end_y) = viewer.viewports[target].center();
        let button = MouseButton::Left;
        tracing::info_span!("act", target).in_scope(|| {
            viewer.handle_events(&[
                WindowEvent::PointerDown { x, y, button },
                WindowEvent::PointerMove { x: end_x, y: end_y },
                WindowEvent::PointerUp {
                    x: end_x,
                    y: end_y,
                    button,
                },
            ])
        })?;
        let _assert = tracing::info_span!("assert").entered();
        let pane = &viewer.compare_panels[1];
        retained(&pane.app, pane.view.frame());
        if target == 2 {
            assert_eq!(viewer.active_panel, 0);
            assert_eq!(active_series(&viewer), card);
            assert!(viewer.active_app().status_message.contains("fusion pane"));
        } else {
            assert_eq!(viewer.active_panel, 1);
            assert_eq!(viewer.compare_panels[0].series_index, Some(2));
        }
    }
    Ok(())
}

#[test]
fn edits_during_card_decode_protect_a_promoted_fusion() -> Result<()> {
    let _trace = crate::tests::trace();
    let arrange = tracing::info_span!("arrange").entered();
    let dir = tempfile::tempdir()?;
    write(dir.path())?;
    let mut viewer = comparison(dir.path(), SECONDARY)?;
    viewer.open_fusion()?;
    for _ in 0..2 {
        assert!(viewer.close_panel(0)?);
    }
    assert!(viewer.app.overlays.has_fusion());
    viewer.set_workspace_layout(WorkspaceLayout::Orthogonal)?;
    let card = active_series(&viewer);
    assert!(viewer.select_series(2)?);
    assert!(viewer
        .series_browser
        .as_ref()
        .expect("catalog")
        .pending
        .is_some());
    drop(arrange);
    let act = tracing::info_span!("act").entered();
    // Publication only happens on the UI thread. Paint before its next poll.
    paint(&mut viewer.app);
    let deadline = Instant::now() + Duration::from_secs(3);
    while !viewer.poll_card() {
        assert!(Instant::now() < deadline, "card decode did not complete");
        std::thread::yield_now();
    }
    viewer.refresh_frame()?;
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    assert_eq!(viewer.primary_series_index, None);
    assert_eq!(active_series(&viewer), card);
    retained(&viewer.app, viewer.views[0].frame());
    assert!(viewer.app.status_message.contains("fusion pane"));
    assert!(viewer.select_series(2).is_err());
    assert!(viewer
        .series_browser
        .as_ref()
        .expect("catalog")
        .pending
        .is_none());
    Ok(())
}

#[test]
fn navigator_keeps_maximized_edits_but_can_focus_an_existing_source() -> Result<()> {
    let _trace = crate::tests::trace();
    let arrange = tracing::info_span!("arrange").entered();
    let dir = tempfile::tempdir()?;
    write(dir.path())?;
    let mut viewer = edited(dir.path())?;
    let primary = viewer.primary_series_index.expect("primary series");
    let unused = viewer
        .series_browser
        .as_ref()
        .expect("study")
        .index_for_uid("2.25.181503")
        .expect("unused series");
    assert!(viewer.toggle_panel_maximize(2)?);
    viewer.refresh_frame()?;
    drop(arrange);
    let error = tracing::info_span!("act")
        .in_scope(|| viewer.select_series(unused))
        .expect_err("reject replacing the maximized fusion");
    let _assert = tracing::info_span!("assert").entered();
    assert!(error.to_string().contains("fusion pane"));
    assert_eq!(viewer.maximized_panel.map(|m| m.panel_index), Some(2));
    retained(&viewer.app, viewer.views[0].frame());
    assert!(viewer.select_series(primary)?);
    assert_eq!(viewer.active_panel, 0);
    assert!(viewer.maximized_panel.is_none());
    viewer.refresh_frame()?;
    let pane = &viewer.compare_panels[1];
    retained(&pane.app, pane.view.frame());
    Ok(())
}

#[test]
fn rejected_browse_preserves_the_held_roi_until_pointer_release() -> Result<()> {
    use crate::presentation::{native_session::layout::screen_coordinate, PointerButton};
    use crate::tools::interaction::{Annotation, AnnotationLocation, ToolState};
    use crate::tools::kind::ToolKind;
    use metis_platform::native::NativeFlow;

    let _trace = crate::tests::trace();
    let dir = tempfile::tempdir()?;
    tracing::info_span!("arrange").in_scope(|| write(dir.path()))?;
    for (maximize, code) in [(false, Some(0x24)), (true, Some(0x23)), (false, None)] {
        let arrange = tracing::info_span!("arrange", maximize, ?code).entered();
        let mut viewer = comparison(dir.path(), SECONDARY)?;
        viewer.fuse_selection(Order::SecondOverFirst);
        if maximize {
            viewer.toggle_panel_maximize(2)?;
        }
        viewer.refresh_frame()?;
        let panel = viewer.active_panel;
        let source = Arc::clone(data(viewer.active_app()));
        let card = active_series(&viewer);
        viewer.active_app_mut().select_tool(ToolKind::RoiRect);
        let mapping = viewer.viewports[panel].mapping();
        let point = |p| -> Result<_> {
            let [x, y] = mapping.project_coordinates(p);
            Ok((
                screen_coordinate(x, "ROI x")?,
                screen_coordinate(y, "ROI y")?,
            ))
        };
        let (x, y) = point([0.15, 0.15])?;
        let (mid_x, mid_y) = point([1.85, 0.85])?;
        let (end_x, end_y) = point([3.85, 1.85])?;
        let button = MouseButton::Left;
        drop(arrange);
        let act = tracing::info_span!("act").entered();
        viewer.handle_events(&[
            WindowEvent::PointerDown { x, y, button },
            WindowEvent::PointerMove { x: mid_x, y: mid_y },
        ])?;
        assert!(matches!(
            viewer.active_app().tool_state,
            ToolState::RoiDrag { .. }
        ));
        let browse = code.map_or(
            WindowEvent::PointerWheel {
                x: mid_x,
                y: mid_y,
                delta_x: 120,
                delta_y: 0,
                modifiers: ModifierState::NONE,
            },
            key,
        );
        let flow = viewer.handle_events(&[browse])?;
        assert_eq!(flow, NativeFlow::Continue { repaint: true });
        assert!(viewer.active_app().status_message.contains("fusion pane"));
        let held = viewer.captured_buttons.contains(PointerButton::Left);
        viewer.handle_events(&[
            WindowEvent::PointerMove { x: end_x, y: end_y },
            WindowEvent::PointerUp {
                x: end_x,
                y: end_y,
                button,
            },
        ])?;
        drop(act);
        let _assert = tracing::info_span!("assert").entered();
        assert_eq!(viewer.active_panel, panel);
        assert_eq!(active_series(&viewer), card);
        assert!(Arc::ptr_eq(data(viewer.active_app()), &source));
        assert!(viewer.active_app().overlays.has_fusion());
        assert!(viewer.captured_buttons.is_empty());
        assert!(viewer.active_app().tool_state.is_idle());
        let [Annotation::RoiRect {
            location,
            mean,
            min,
            max,
            ..
        }] = viewer.active_app().annotations.as_slice()
        else {
            anyhow::bail!("expected one completed rectangle, held after rejection = {held}");
        };
        assert!(held);
        assert_eq!(*location, Some(AnnotationLocation { plane: 0, slice: 1 }));
        // The primary middle plane stores 29, 32, ..., 50. At slope 2 and
        // intercept -20 the release must include all eight values 38..=80.
        assert_eq!((*min, *mean, *max), (38.0, 59.0, 80.0));
    }
    Ok(())
}

#[test]
fn a_saved_preset_alone_protects_replacement_of_the_owning_pane() -> Result<()> {
    let _trace = crate::tests::trace();
    let dir = tempfile::tempdir()?;
    let arrange = tracing::info_span!("arrange").entered();
    write(dir.path())?;
    let mut viewer = comparison(dir.path(), SECONDARY)?;
    viewer.fuse_selection(Order::SecondOverFirst);
    let app = viewer.active_app_mut();
    let preset = app.viewer_state.file_window();
    app.save_custom_preset(Some(1))?;
    drop(arrange);
    let act = tracing::info_span!("act").entered();
    viewer.fuse_selection(Order::FirstOverSecond);
    viewer.handle_events(&[key(0x24)])?;
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    assert!(viewer.active_app().overlays.has_fusion());
    assert_eq!(viewer.active_app().custom_presets[1], Some(preset));
    assert!(Arc::ptr_eq(data(viewer.active_app()), data(&viewer.app)));
    Ok(())
}
