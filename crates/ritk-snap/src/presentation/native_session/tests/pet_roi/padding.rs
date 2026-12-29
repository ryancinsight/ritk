//! One stored padding code changes location between temporal positions.
use super::*;
use ritk_dicom::dataset::{DataElement, PrimitiveValue};

#[test]
fn enhanced_pet_padding_follows_the_phase_and_excludes_only_marked_samples() -> Result<()> {
    let _trace = crate::tests::trace();
    let dir = tempfile::tempdir()?;
    let mut session = tracing::info_span!("arrange").in_scope(|| -> Result<_> {
        let paths = ritk_io::write_dynamic_gated_pet_concatenation(dir.path());
        for path in &paths {
            let mut file = DicomFile::open(path)?;
            file.put(DataElement::new(
                DicomTag::new(0x28, 0x120),
                VR::US,
                PrimitiveValue::from(3u16),
            ));
            file.write_to_file(path)?;
        }
        let mut app = SnapApp::default();
        prepare_initial_study(&mut app, &paths[1], None, true)?;
        NativeViewerSession::new_with_browser(
            app,
            Arc::new(NativeViewerObservation::default()),
            false,
            NativePresentationSelection::Fixed(NativePresentationMode::Orthogonal),
            false,
            None,
            None,
        )
    })?;
    let act = tracing::info_span!("act").entered();
    let first = draw(&mut session, 0, ToolKind::RoiRect, [[0.2, 0.2], [0.8, 0.8]])?;
    let mut read = |delta| -> Result<_> {
        assert!(session.apply_window_action(WindowAction::StepEnhancedPetVolume(delta))?);
        session.refresh_frame()?;
        let v = session.app.loaded.as_ref().expect("selected PET phase");
        Ok((
            [v.is_padding_at([0, 0, 0]), v.is_padding_at([1, 0, 0])],
            readout(&session, 0)?,
        ))
    };
    let (mask, excluded) = read(2)?;
    let (restored_mask, restored) = read(-2)?;
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    assert_eq!(mask, [false, true]);
    assert!(excluded[0].starts_with("Mean unavailable "), "{excluded:?}");
    assert_eq!(&excluded[1..], ["Primary SUVbw unavailable"]);
    assert_eq!(restored_mask, [false, false]);
    assert!(first[0].starts_with("Mean 2.0 SD 0.0 "), "{first:?}");
    assert_eq!(restored, first);
    Ok(())
}
