//! Real retained session, input routing and ownership across fusion transitions.
mod controls;
pub(in crate::presentation::native_session) mod enhanced;
mod identity;
mod modality;
mod retained;

use super::*;
use crate::{
    app::SnapApp,
    presentation::PresentationFrame,
    synthetic::fusion::{write, PRIMARY, SECONDARY},
    tools::interaction::ViewportOffset,
    NativePresentationMode,
};
use metis_platform::native::{ModifierState, NativeApplication, WindowEvent};

pub(in crate::presentation::native_session) fn write_pet_study(
    folder: &std::path::Path,
) -> Result<()> {
    write(folder)?;
    modality::pet_series(folder)
}

pub(in crate::presentation::native_session) fn pet_comparison(
    folder: &std::path::Path,
    primary: &str,
    secondary: &str,
) -> Result<NativeViewerSession> {
    let mut session = paired(folder, primary, secondary)?;
    session.open_fusion()?;
    session.refresh_frame()?;
    Ok(session)
}

fn comparison(folder: &std::path::Path, other: &str) -> Result<NativeViewerSession> {
    paired(folder, PRIMARY, other)
}

fn paired(folder: &std::path::Path, primary: &str, other: &str) -> Result<NativeViewerSession> {
    startup::create_session(
        Some(folder),
        Some(primary),
        false,
        NativePresentationSelection::Fixed(NativePresentationMode::Orthogonal),
        false,
        Some(other),
        Arc::new(NativeViewerObservation::default()),
    )
}

fn data(app: &SnapApp) -> &Arc<Vec<f32>> {
    &app.loaded.as_ref().expect("source still loaded").data
}

fn check(frame: &PresentationFrame, cells: [u8; 8]) {
    assert_eq!((frame.width(), frame.height()), (4, 2));
    assert_eq!(frame.display_spacing().values(), [1.5, 0.5]);
    assert_eq!(frame.rgba(), cells.map(|x| [x, x, x, 255]).as_flattened());
}

#[test]
fn source_identity_and_pixels_survive_fusion_navigation_maximization_and_close() -> Result<()> {
    let _trace = crate::tests::trace();
    let arrange = tracing::info_span!("arrange").entered();
    let dir = tempfile::tempdir()?;
    write(dir.path())?;
    let mut session = comparison(dir.path(), SECONDARY)?;
    session.toggle_position_sync();
    session.app.zoom = 1.25;
    session.compare_panels[0].app.pan_offset = ViewportOffset::new(2., -3.);
    let primary = Arc::clone(data(&session.app));
    let secondary = Arc::clone(data(&session.compare_panels[0].app));
    let indices = (
        session.primary_series_index,
        session.compare_panels[0].series_index,
    );
    let windows = (
        session.app.viewer_state.window,
        session.compare_panels[0].app.viewer_state.window,
    );
    drop(arrange);
    let act = tracing::info_span!("act").entered();
    session.open_fusion()?;
    session.refresh_frame()?;
    let source = session.app.loaded.as_ref().expect("original");
    let derived = session.compare_panels[1]
        .app
        .loaded
        .as_ref()
        .expect("derived");
    assert!(Arc::ptr_eq(&source.data, &derived.data));
    let original = &source.metadata.as_ref().expect("source evidence").slices;
    let display = &derived.metadata.as_ref().expect("display evidence").slices;
    assert!(!original.is_empty());
    assert_eq!(original.len(), display.len());
    for (a, b) in original.iter().zip(display) {
        assert!(a.part10_bytes.is_none() && b.part10_bytes.is_none());
        assert_eq!(a.sop_instance_uid, b.sop_instance_uid);
    }
    let middle = [86, 106, 94, 100, 119, 139, 70, 76];
    check(session.compare_panels[1].view.frame(), middle);
    let (x, y) = session.viewports[2].center();
    session.handle_events(&[WindowEvent::PointerWheel {
        x,
        y,
        delta_x: 0,
        delta_y: -120,
        modifiers: ModifierState::NONE,
    }])?;
    assert_eq!(session.active_panel, 2);
    let last = [133, 153, 142, 148, 166, 73, 118, 124];
    check(session.compare_panels[1].view.frame(), last);
    assert!(session.toggle_panel_maximize(2)?);
    session.refresh_frame()?;
    check(session.views[0].frame(), last);
    assert!(session.series_panel_label(0)?.contains("Fusion 50%"));
    assert!(session.restore_maximized_panel()?);
    session.compare_panels[1].app.set_displayed_plane(0, 0);
    session.refresh_frame()?;
    assert!(session
        .series_panel_label(2)?
        .contains("Fusion unavailable"));
    check(session.compare_panels[1].view.frame(), [0; 8]);
    session.compare_panels[1]
        .app
        .install_image_order(vec![2, 0, 1]);
    session.compare_panels[1].app.set_displayed_plane(0, 1);
    session.refresh_frame()?;
    assert_eq!(session.compare_panels[1].view.slice_index, 2);
    check(session.compare_panels[1].view.frame(), middle);
    assert!(session.close_panel(2)?);
    session.refresh_frame()?;
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    assert_eq!(session.viewports.len(), 2);
    let other = &session.compare_panels[0];
    assert_eq!(indices, (session.primary_series_index, other.series_index));
    assert_eq!(
        windows,
        (
            session.app.viewer_state.window,
            other.app.viewer_state.window
        )
    );
    assert_eq!(session.app.zoom.to_bits(), 1.25_f32.to_bits());
    assert_eq!(other.app.pan_offset, ViewportOffset::new(2., -3.));
    assert!(Arc::ptr_eq(&primary, data(&session.app)));
    assert!(Arc::ptr_eq(&secondary, data(&other.app)));
    check(session.views[0].frame(), [82, 88, 94, 100, 58, 64, 70, 76]);
    check(other.view.frame(), [68, 102, 136, 170, 158, 192, 226, 34]);
    Ok(())
}

#[test]
fn rejected_pair_keeps_both_original_panes() -> Result<()> {
    let _trace = crate::tests::trace();
    let dir = tempfile::tempdir()?;
    tracing::info_span!("arrange").in_scope(|| write(dir.path()))?;
    for (uid, reason) in [
        (
            "2.25.181503",
            "secondary slice does not coincide with the selected primary patient-space plane",
        ),
        (
            "2.25.181504",
            "study or frame of reference identifiers differ",
        ),
        (
            "2.25.181505",
            "no overlapping samples on the selected plane",
        ),
        (
            "2.25.181506",
            "Fusion requires one explicit study and frame of reference per series",
        ),
    ] {
        let mut session = comparison(dir.path(), uid)?;
        let original = Arc::clone(data(&session.app));
        let other = Arc::clone(data(&session.compare_panels[0].app));
        let opened = tracing::info_span!("act", uid).in_scope(|| session.open_fusion());
        let _assert = tracing::info_span!("assert").entered();
        let error = opened.expect_err("incompatible study pair must not open a third pane");
        assert_eq!(error.to_string(), reason, "series {uid}");
        session.refresh_frame()?;
        assert_eq!(session.viewports.len(), 2);
        assert_eq!(session.compare_panels.len(), 1);
        assert!(Arc::ptr_eq(&original, data(&session.app)));
        assert!(Arc::ptr_eq(&other, data(&session.compare_panels[0].app)));
    }
    Ok(())
}

#[test]
fn adding_an_acquisition_keeps_the_loaded_fusion_pane_and_default_navigation() -> Result<()> {
    let _trace = crate::tests::trace();
    let arrange = tracing::info_span!("arrange").entered();
    let dir = tempfile::tempdir()?;
    write(dir.path())?;
    let mut session = comparison(dir.path(), SECONDARY)?;
    session.open_fusion()?;
    session.refresh_frame()?;
    let catalog = session.series_browser.as_ref().expect("study catalog");
    let next = catalog.index_for_uid("2.25.181503").expect("third series");
    let sources = (
        session.primary_series_index,
        session.compare_panels[0].series_index,
    );
    let loaded = Arc::clone(data(&session.compare_panels[1].app));
    drop(arrange);

    let act = tracing::info_span!("act").entered();
    assert!(session.assign_series_to_next_panel(next)?);
    session.refresh_frame()?;
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    assert_eq!(session.active_panel, 3);
    assert_eq!(session.compare_panels[2].series_index, Some(next));
    assert_eq!(
        sources,
        (
            session.primary_series_index,
            session.compare_panels[0].series_index
        )
    );
    assert!(Arc::ptr_eq(&loaded, data(&session.compare_panels[1].app)));
    check(
        session.compare_panels[1].view.frame(),
        [86, 106, 94, 100, 119, 139, 70, 76],
    );
    let (x, y) = session.viewports[2].center();
    session.handle_events(&[WindowEvent::PointerWheel {
        x,
        y,
        delta_x: 0,
        delta_y: -120,
        modifiers: ModifierState::NONE,
    }])?;
    assert_eq!(session.active_panel, 2);
    check(
        session.compare_panels[1].view.frame(),
        [133, 153, 142, 148, 166, 73, 118, 124],
    );
    assert_eq!(session.app.displayed_plane(0), 2);
    Ok(())
}

#[test]
fn clearing_imports_preserves_the_derived_panel() -> Result<()> {
    let _trace = crate::tests::trace();
    let arrange = tracing::info_span!("arrange").entered();
    let dir = tempfile::tempdir()?;
    write(dir.path())?;
    let mut session = comparison(dir.path(), SECONDARY)?;
    session.open_fusion()?;
    session.refresh_frame()?;
    session.active_panel = 2;
    drop(arrange);
    let act = tracing::info_span!("act").entered();
    session.apply_window_action(super::super::WindowAction::Overlay(
        super::super::overlays::Action::Clear,
    ))?;
    session.refresh_frame()?;
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    check(
        session.compare_panels[1].view.frame(),
        [86, 106, 94, 100, 119, 139, 70, 76],
    );
    assert!(session.series_panel_label(2)?.contains("Fusion 50%"));
    Ok(())
}

#[test]
fn imported_layers_are_exclusive_to_source_panes() -> Result<()> {
    let _trace = crate::tests::trace();
    let arrange = tracing::info_span!("arrange").entered();
    let dir = tempfile::tempdir()?;
    write(dir.path())?;
    let mut session = comparison(dir.path(), SECONDARY)?;
    let pet = tempfile::tempdir()?;
    modality::pet_series(pet.path())?;
    // TCK records use RAS coordinates. Cross the middle slice at LPS (12,20,30).
    let tracks = crate::tracts::tests::tck(&[[[-10., -20., 30.], [-14., -20., 30.]]])?;
    session.open_fusion()?;
    session.refresh_frame()?;
    drop(arrange);
    let act = tracing::info_span!("act").entered();
    session.app.attach_pet(pet.path(), 0.5)?;
    session.app.attach_tracts(tracks.path())?;
    assert_eq!(session.app.overlays.label(), Some("PET + tracts"));
    session.active_panel = 0;
    session.apply_window_action(super::super::WindowAction::Overlay(
        super::super::overlays::Action::Clear,
    ))?;
    let pane = &mut session.compare_panels[1].app;
    pane.set_displayed_plane(0, 0);
    let activity = pane.attach_pet(pet.path(), 0.5);
    let paths = pane.attach_tracts(tracks.path());
    session.refresh_frame()?;
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    assert_eq!(session.app.overlays.label(), None);
    check(session.compare_panels[1].view.frame(), [0; 8]);
    assert!(session
        .series_panel_label(2)?
        .contains("Fusion unavailable"));
    for outcome in [activity, paths] {
        assert!(outcome
            .expect_err("fusion must reject imported layers")
            .to_string()
            .contains("source pane"));
    }
    Ok(())
}

#[test]
fn unmatched_fusion_hides_labels_and_restores_edits_on_return() -> Result<()> {
    let _trace = crate::tests::trace();
    let arrange = tracing::info_span!("arrange").entered();
    let dir = tempfile::tempdir()?;
    write(dir.path())?;
    let mut session = comparison(dir.path(), SECONDARY)?;
    session.open_fusion()?;
    let editor = session.compare_panels[1]
        .app
        .ensure_label_editor()
        .expect("primary grid");
    for plane in [0, 1] {
        assert_eq!(editor.paint_voxel([plane, 1, 0]).expect("in bounds"), 1);
    }
    drop(arrange);
    let act = tracing::info_span!("act").entered();
    session.compare_panels[1].app.set_displayed_plane(0, 0);
    session.refresh_frame()?;
    check(session.compare_panels[1].view.frame(), [0; 8]);
    assert!(session
        .series_panel_label(2)?
        .contains("Fusion unavailable"));
    session.compare_panels[1].app.set_displayed_plane(0, 1);
    session.refresh_frame()?;
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    let pane = &session.compare_panels[1];
    let editor = pane.app.label_editor.as_ref().expect("edits retained");
    assert!(editor.can_undo());
    for plane in [0, 1] {
        assert_eq!(editor.current_map().label_at([plane, 1, 0]), 1);
    }
    // A 180/255 opaque red foreground over gray 86 contributes 180 red.
    // Every background channel contributes round(5*86/17) = 25.
    let mut cells = [86, 106, 94, 100, 119, 139, 70, 76].map(|x| [x, x, x, 255]);
    cells[0] = [205, 25, 25, 255];
    assert_eq!(pane.view.frame().rgba(), cells.as_flattened());
    Ok(())
}
