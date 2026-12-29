//! Same-size PET reconstructions can live on different patient grids.
use super::*;
use anyhow::Context;
use ritk_dicom::dataset::{DataElement, Dataset, Sequence};

fn study(root: &Path) -> Result<NativeViewerSession> {
    let paths = ritk_io::write_dynamic_gated_pet_concatenation(root);
    let groups = DicomTag::new(0x5200, 0x9230);
    for (path, z) in paths.iter().zip([7, 4]) {
        let mut file = DicomFile::open(path)?;
        let mut frames = file
            .element(groups)?
            .items()
            .context("frame groups")?
            .to_vec();
        // Each member stores both gates at time 2 before both at time 1.
        // Translate time 2 by half a column (1 mm), preserving all other
        // geometry, the two acquired z coordinates, and the original samples.
        for frame in &mut frames[..2] {
            let mut plane = Dataset::new();
            plane.put_value(DicomTag::new(0x20, 0x32), VR::DS, format!(r"1\0\{z}"));
            frame.put(DataElement::new(
                DicomTag::new(0x20, 0x9113),
                VR::SQ,
                Sequence::from(vec![plane]),
            ));
        }
        file.put(DataElement::new(groups, VR::SQ, Sequence::from(frames)));
        file.write_to_file(path)?;
    }
    let mut app = SnapApp::default();
    prepare_initial_study(&mut app, &paths[1], None, true)?;
    let selection = app.enhanced_pet_selection().context("phase selection")?;
    let volumes = selection.volumes();
    assert_eq!(volumes[1].origin.to_array(), [0., 0., 4.]);
    assert_eq!(volumes[2].origin.to_array(), [1., 0., 4.]);
    assert_eq!(volumes[1].shape, volumes[2].shape);
    NativeViewerSession::new_with_browser(
        app,
        Arc::new(NativeViewerObservation::default()),
        false,
        NativePresentationSelection::Fixed(NativePresentationMode::Orthogonal),
        false,
        None,
        None,
    )
}

fn next(session: &mut NativeViewerSession) -> Result<()> {
    let button = MouseButton::Left;
    for (menu, action) in [
        (None, WindowAction::OpenMenu(Menu::View)),
        (Some(Menu::View), WindowAction::StepEnhancedPetVolume(1)),
    ] {
        let (x, y) = control_center(session, menu, action);
        session.handle_events(&[
            WindowEvent::PointerDown { x, y, button },
            WindowEvent::PointerUp { x, y, button },
        ])?;
    }
    Ok(())
}

fn index(session: &NativeViewerSession) -> usize {
    session
        .app
        .enhanced_pet_selection()
        .expect("active phase")
        .selected_index()
}

#[test]
fn changed_pet_grid_cannot_reinterpret_or_discard_a_drawn_roi() -> Result<()> {
    let _trace = crate::tests::trace();
    let dir = tempfile::tempdir()?;
    let mut session = tracing::info_span!("arrange").in_scope(|| study(dir.path()))?;
    let act = tracing::info_span!("act").entered();
    let original = draw(&mut session, 0, ToolKind::RoiRect, [[0.2, 0.2], [0.8, 0.8]])?;
    let measurements = session.app.annotations.clone();
    next(&mut session)?;
    let same_grid = readout(&session, 0)?;
    let pixels = Arc::clone(&session.app.loaded.as_ref().context("current PET")?.data);
    let revision = session.app.visual_revision;
    next(&mut session)?;
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    assert_eq!(original[1], "Primary SUVbw mean 1.000 g/mL");
    assert_eq!(same_grid[1], "Primary SUVbw mean 5.000 g/mL");
    assert_eq!(index(&session), 1);
    let volume = session.app.loaded.as_ref().context("retained PET")?;
    assert!(Arc::ptr_eq(&pixels, &volume.data));
    assert_eq!(volume.origin, [0., 0., 4.]);
    assert_eq!(session.app.visual_revision, revision);
    assert_eq!(session.app.annotations, measurements);
    assert_eq!(readout(&session, 0)?, same_grid);
    assert!(session.app.status_message.contains("different grid"));
    Ok(())
}

#[test]
fn changed_pet_grid_preserves_label_redo_but_accepts_an_unedited_source() -> Result<()> {
    let _trace = crate::tests::trace();
    let dir = tempfile::tempdir()?;
    let arrange = tracing::info_span!("arrange").entered();
    let mut edited = study(dir.path())?;
    let mut clean = study(dir.path())?;
    let editor = edited.app.ensure_label_editor().context("label grid")?;
    assert_eq!(editor.paint_voxel([1, 0, 0]).expect("valid PET label"), 1);
    assert!(editor.undo());
    drop(arrange);
    let act = tracing::info_span!("act").entered();
    for session in [&mut edited, &mut clean] {
        next(session)?;
        assert_eq!(index(session), 1);
        next(session)?;
    }
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    assert_eq!(index(&clean), 2);
    let target = clean.app.loaded.as_ref().context("new PET grid")?;
    assert_eq!(target.origin, [1., 0., 4.]);
    assert_eq!(target.pixel_at(1, 0, 0), 3.);
    assert_eq!(target.enhanced_pet_suv_at([1, 0, 0]), Some(3.));
    assert_eq!(index(&edited), 1);
    let editor = edited
        .app
        .label_editor
        .as_mut()
        .context("retained labels")?;
    assert!(editor.redo());
    assert_eq!(editor.current_map().label_at([1, 0, 0]), 1);
    Ok(())
}

#[test]
fn changed_pet_grid_keeps_a_saved_display_preset_in_the_same_viewer() -> Result<()> {
    let _trace = crate::tests::trace();
    let dir = tempfile::tempdir()?;
    let mut session = tracing::info_span!("arrange").in_scope(|| study(dir.path()))?;
    let act = tracing::info_span!("act").entered();
    let preset = crate::render::FileWindow::try_new(7., 24.).expect("positive width");
    session.app.assign_user_window(preset);
    assert!(session.apply_window_action(WindowAction::SaveCustomPreset { index: Some(1) })?);
    next(&mut session)?;
    next(&mut session)?;
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    assert_eq!(index(&session), 2);
    assert_eq!(
        session.app.loaded.as_ref().context("new grid")?.origin,
        [1., 0., 4.]
    );
    assert_eq!(session.app.custom_presets[1], Some(preset));
    assert!(session.apply_window_action(WindowAction::ApplyCustomPreset { index: 1 })?);
    assert_eq!(session.app.viewer_state.window, Some(preset));
    Ok(())
}
