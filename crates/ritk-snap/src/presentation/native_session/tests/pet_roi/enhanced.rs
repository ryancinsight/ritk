//! Re-evaluating a pinned ROI against the newly selected source gate
//! would show 5 instead of 1 even though its two raw samples are identical.
use super::*;
use crate::presentation::native_session::fusion::tests::enhanced::{items, study};

#[test]
fn edited_fusion_keeps_the_original_pet_calibration_when_the_source_steps() -> Result<()> {
    let _trace = crate::tests::trace();
    let root = tempfile::tempdir()?;
    let mut session = tracing::info_span!("arrange").in_scope(|| study(root.path(), |_| {}))?;
    session.refresh_frame()?;
    session.apply_window_action(WindowAction::Fuse(
        crate::presentation::native_session::fusion::Order::SecondOverFirst,
    ))?;
    session.refresh_frame()?;
    assert_eq!(
        session.viewports.len(),
        3,
        "{}",
        session.active_app().status_message
    );
    let act = tracing::info_span!("act").entered();
    let before = draw(&mut session, 2, ToolKind::RoiRect, WIDE)?;
    session.active_panel = 1;
    assert!(session.apply_window_action(WindowAction::StepEnhancedPetVolume(1))?);
    session.refresh_frame()?;
    session.active_panel = 2;
    session.apply_window_action(WindowAction::Fuse(
        crate::presentation::native_session::fusion::Order::SecondOverFirst,
    ))?;
    session.refresh_frame()?;
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    assert!(
        session
            .active_app()
            .status_message
            .contains("original grid"),
        "{}",
        session.active_app().status_message
    );
    // z=7 mm, raw 2. The first gate uses activity and the second a direct SUV table.
    assert_eq!(
        &before[1..],
        ["Fused SUVbw mean 1.000 g/mL", "Fused SUVbw max 1.000 n=1/8"]
    );
    assert_eq!(readout(&session, 2)?, before);
    assert_eq!(
        session.compare_panels[0]
            .app
            .loaded
            .as_ref()
            .expect("source")
            .enhanced_pet_suv_at([1, 0, 0]),
        Some(5.)
    );
    Ok(())
}

#[test]
fn losing_frame_evidence_on_the_same_numeric_grid_protects_edits_and_rechecks_spacing() -> Result<()>
{
    use crate::app::state::MeasurementSpacingState;
    use ritk_dicom::dataset::{DataElement, Dataset, Sequence};

    let _trace = crate::tests::trace();
    let root = tempfile::tempdir()?;
    let mut session = tracing::info_span!("arrange").in_scope(|| {
        study(root.path(), |file| {
            let tag = DicomTag::new(0x5200, 0x9230);
            let mut frames = file
                .element(tag)
                .expect("frame sequence")
                .items()
                .expect("items")
                .to_vec();
            // Duplicate the shared orientation on time 1, gate 2. Its numeric
            // affine is unchanged, but the macro now has two owners.
            let mut orientation = Dataset::new();
            orientation.put_value(DicomTag::new(0x20, 0x37), VR::DS, r"1\0\0\0\1\0");
            frames[2].put(DataElement::new(
                DicomTag::new(0x20, 0x9116),
                VR::SQ,
                Sequence::from(vec![orientation]),
            ));
            file.put(DataElement::new(tag, VR::SQ, Sequence::from(frames)));
        })
    })?;
    session.active_panel = 1;
    session.refresh_frame()?;
    let initial = session.active_app().measurement_pixel_spacing;
    assert!(matches!(initial, MeasurementSpacingState::Qualified { .. }));
    let act = tracing::info_span!("act").entered();
    assert!(session.apply_window_action(WindowAction::StepEnhancedPetVolume(1))?);
    assert_eq!(
        session.active_app().measurement_pixel_spacing,
        MeasurementSpacingState::Unavailable
    );
    assert!(session.apply_window_action(WindowAction::StepEnhancedPetVolume(-1))?);
    assert_eq!(session.active_app().measurement_pixel_spacing, initial);
    session.refresh_frame()?;
    let saved = draw(&mut session, 1, ToolKind::RoiRect, [[0.2, 0.2], [0.8, 0.8]])?;
    session.apply_window_action(WindowAction::StepEnhancedPetVolume(1))?;
    session.refresh_frame()?;
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    assert_eq!(readout(&session, 1)?, saved);
    assert_eq!(
        session
            .active_app()
            .enhanced_pet_selection()
            .expect("selection")
            .selected_index(),
        0
    );
    assert!(session
        .active_app()
        .status_message
        .contains("different grid"));
    Ok(())
}

#[test]
fn retained_edits_detect_in_plane_frame_motion_even_when_the_affines_match() -> Result<()> {
    let _trace = crate::tests::trace();
    let root = tempfile::tempdir()?;
    let mut session = tracing::info_span!("arrange").in_scope(|| {
        study(root.path(), |file| {
            let position = DicomTag::new(0x20, 0x32);
            let frame = &mut items(file, 0x5200, 0x9230)[2];
            let plane = &mut items(frame, 0x20, 0x9113)[0];
            if plane
                .element(position)
                .expect("position")
                .to_str()
                .expect("DS")
                == r"0\0\7"
            {
                plane.put_value(position, VR::DS, r"0.00005\0\7");
            }
        })
    })?;
    session.active_panel = 1;
    session.refresh_frame()?;
    let selected = session
        .active_app()
        .enhanced_pet_selection()
        .expect("phases");
    let mut next = selected.clone();
    let gate = next.select(1).expect("next");
    assert_eq!(gate.origin, selected.volumes()[0].origin);
    assert_eq!(gate.spacing, selected.volumes()[0].spacing);
    assert_eq!(gate.direction, selected.volumes()[0].direction);
    assert!(next.selected_has_patient_geometry());
    let before = draw(&mut session, 1, ToolKind::RoiRect, [[0.2, 0.2], [0.8, 0.8]])?;
    tracing::info_span!("act")
        .in_scope(|| session.apply_window_action(WindowAction::StepEnhancedPetVolume(1)))?;
    session.refresh_frame()?;
    let _assert = tracing::info_span!("assert").entered();
    assert_eq!(
        session
            .active_app()
            .enhanced_pet_selection()
            .expect("source")
            .selected_index(),
        0
    );
    assert_eq!(readout(&session, 1)?, before);
    Ok(())
}
