use super::*;

#[test]
fn queued_series_browse_uses_pointer_focused_panel_after_tab() {
    let (mut viewer, _initial_root) = session();
    let study = four_series_study();
    viewer
        .open_study_path(study.path())
        .expect("open four-series study");
    viewer
        .set_workspace_layout(WorkspaceLayout::Panels(
            PanelGrid::new(2, 1).expect("side-by-side grid is valid"),
        ))
        .expect("select side-by-side layout");
    viewer
        .assign_series_to_panel(1, 1)
        .expect("load the second series into panel two");
    viewer.refresh_frame().expect("render both series");
    viewer
        .handle_events(&[WindowEvent::KeyDown {
            virtual_key: 0x09,
            repeated: false,
            modifiers: ModifierState::NONE,
        }])
        .expect("focus the primary panel");
    assert_eq!(viewer.active_panel, 0);
    let (x, y) = viewer.viewports[1].center();

    viewer
        .handle_events(&[
            WindowEvent::PointerWheel {
                x,
                y,
                delta_x: 0,
                delta_y: -120,
                modifiers: ModifierState::NONE,
            },
            WindowEvent::KeyDown {
                virtual_key: 0x09,
                repeated: false,
                modifiers: ModifierState::NONE,
            },
            WindowEvent::KeyDown {
                virtual_key: 0x27,
                repeated: false,
                modifiers: ModifierState::NONE,
            },
            WindowEvent::KeyDown {
                virtual_key: 0x27,
                repeated: false,
                modifiers: ModifierState::NONE,
            },
        ])
        .expect("follow the pointer-focused panel through Tab and series browsing");

    assert_eq!(viewer.active_panel, 0);
    assert_eq!(viewer.primary_series_index, Some(2));
    assert_eq!(viewer.compare_panels[0].series_index, Some(1));
    assert_eq!(loaded_series_uid(&viewer.app), Some(THIRD_SERIES_UID));
    assert_eq!(
        loaded_series_uid(&viewer.compare_panels[0].app),
        Some(SECOND_SERIES_UID)
    );
}

#[test]
fn queued_image_navigation_uses_pointer_moved_panel_after_tab() {
    let (mut viewer, _initial_root) = session();
    let study = four_series_study();
    viewer
        .open_study_path(study.path())
        .expect("open four-series study");
    viewer
        .set_workspace_layout(WorkspaceLayout::Panels(
            PanelGrid::new(2, 1).expect("side-by-side grid is valid"),
        ))
        .expect("select side-by-side layout");
    viewer
        .assign_series_to_panel(1, 1)
        .expect("load the second series into panel two");
    viewer.refresh_frame().expect("render both series");
    viewer
        .handle_events(&[WindowEvent::KeyDown {
            virtual_key: 0x09,
            repeated: false,
            modifiers: ModifierState::NONE,
        }])
        .expect("focus the primary panel");
    let primary_slice = viewer.app.viewer_state.slice_index;
    let secondary_slice = viewer.compare_panels[0].app.viewer_state.slice_index;
    let (x, y) = viewer.viewports[1].center();

    viewer
        .handle_events(&[
            WindowEvent::PointerMove { x, y },
            WindowEvent::KeyDown {
                virtual_key: 0x09,
                repeated: false,
                modifiers: ModifierState::NONE,
            },
            WindowEvent::KeyDown {
                virtual_key: 0x28,
                repeated: false,
                modifiers: ModifierState::NONE,
            },
        ])
        .expect("follow the pointer-moved panel through Tab and image navigation");

    assert_eq!(viewer.active_panel, 0);
    assert_ne!(viewer.app.viewer_state.slice_index, primary_slice);
    assert_eq!(
        viewer.compare_panels[0].app.viewer_state.slice_index,
        secondary_slice
    );
}

#[test]
fn label_list_click_does_not_follow_focus_or_replace_the_closed_owner() {
    use super::held_gestures::{down, show_two_panels, up};
    use ritk_annotation::{LabelTable, Visibility};
    let _trace = crate::tests::trace();
    let left = MouseButton::Left;
    for (key, modifiers) in [(0x09, ModifierState::NONE), (0x73, ModifierState::CONTROL)] {
        let (mut viewer, _root) = tracing::info_span!("arrange").in_scope(session);
        let study = four_series_study();
        show_two_panels(&mut viewer, study.path());
        viewer.active_panel = 0;
        for (app, ids) in [
            (&mut viewer.app, [2, 7]),
            (&mut viewer.compare_panels[0].app, [7, 9]),
        ] {
            let mut table = LabelTable::new();
            table.fill_missing(ids.map(ritk_annotation::LabelId));
            let shape = app.loaded.as_ref().expect("series").shape;
            app.label_editor =
                Some(crate::label::LabelEditor::with_table(shape, table, ids[0]).expect("map"));
        }
        viewer.refresh_frame().expect("both studies");
        viewer
            .handle_events(&[down(460, 15, left), up(460, 15, left)])
            .expect("labels");
        tracing::info_span!("act", key).in_scope(|| {
            viewer
                .handle_events(&[
                    WindowEvent::KeyDown {
                        virtual_key: key,
                        modifiers,
                        repeated: false,
                    },
                    down(705, 100, left),
                    up(705, 100, left),
                ])
                .expect("panel change and stale Hide");
        });
        tracing::info_span!("assert", key).in_scope(|| {
            let editor = viewer
                .active_app()
                .label_editor
                .as_ref()
                .expect("second editor");
            assert_eq!(editor.active_label_id(), 7);
            assert_eq!(
                editor
                    .current_map()
                    .table
                    .get_label(7)
                    .expect("seven")
                    .visible,
                Visibility::Visible
            );
            assert!(!editor.can_undo());
        });
    }
}
