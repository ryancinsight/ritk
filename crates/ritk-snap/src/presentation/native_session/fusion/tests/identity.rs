//! Shared study and frame UIDs do not override a contradictory patient key.
use super::*;
use ritk_dicom::dataset::{DicomFile, DicomTag, VR};

const PET: &str = "2.25.110021.3";

#[test]
fn native_fusion_refuses_conflicting_patient_keys_without_disturbing_sources() -> Result<()> {
    let _trace = crate::tests::trace();
    // Test both a whole-series disagreement and the last instance only.
    for (tag, first, conflicting) in [
        (0x20, 1, "SYNTHETIC"),
        (0x20, 1, ""),
        (0x21, 3, "OTHER-ISSUER"),
    ] {
        let root = tempfile::tempdir()?;
        let mut session =
            tracing::info_span!("arrange", tag, first).in_scope(|| -> Result<_> {
                write_pet_study(root.path())?;
                for i in first..=3 {
                    let path = root.path().join(format!("pet-{i}.dcm"));
                    let mut file = DicomFile::open(&path)?;
                    file.put_value(DicomTag::new(0x10, tag), VR::LO, conflicting);
                    file.write_to_file(path)?;
                }
                comparison(root.path(), PET)
            })?;
        session.refresh_frame()?;
        let ct = Arc::clone(data(&session.app));
        let pet = Arc::clone(data(&session.compare_panels[0].app));
        for order in [0, 1] {
            tracing::info_span!("act", order).in_scope(|| controls::select(&mut session, order))?;
            let _assert = tracing::info_span!("assert").entered();
            assert_eq!(
                session.viewports.len(),
                2,
                "unexpected admission at {tag} from {first}"
            );
            assert!(Arc::ptr_eq(&ct, data(&session.app)));
            assert!(Arc::ptr_eq(&pet, data(&session.compare_panels[0].app)));
            let status = &session.active_app().status_message;
            assert!(status.contains("patient identifiers"), "{status}");
            if !conflicting.is_empty() {
                assert!(!status.contains(conflicting));
            }
            assert!(!status.contains("RITK-TEST-001"));
        }
    }
    Ok(())
}

#[test]
fn mixed_patient_instances_cannot_form_one_fusion_source() -> Result<()> {
    let _trace = crate::tests::trace();
    let root = tempfile::tempdir()?;
    let paths = tracing::info_span!("arrange").in_scope(|| -> Result<_> {
        write_pet_study(root.path())?;
        let paths = [1, 2, 3].map(|i| root.path().join(format!("pet-{i}.dcm")));
        let mut file = DicomFile::open(&paths[2])?;
        file.put_value(DicomTag::new(0x10, 0x20), VR::LO, "OTHER-PATIENT");
        file.write_to_file(&paths[2])?;
        Ok(paths)
    })?;
    let results = tracing::info_span!("act").in_scope(|| {
        let mut reversed = paths.clone();
        reversed.reverse();
        [paths, reversed].map(|input| ritk_io::scan_dicom_files(&input))
    });
    let _assert = tracing::info_span!("assert").entered();
    for result in results {
        let Err(error) = result else {
            anyhow::bail!("mixed patient stack was admitted")
        };
        let message = format!("{error:#}");
        assert!(message.contains("patient identifiers"), "{message}");
        assert!(!message.contains("OTHER-PATIENT"));
        assert!(!message.contains("RITK-TEST-001"));
    }
    Ok(())
}

#[test]
fn imported_pet_and_direct_blend_refuse_conflicting_patient_identity() -> Result<()> {
    use crate::render::{overlay_pet_slice, WindowLevel};
    let _trace = crate::tests::trace();
    let root = tempfile::tempdir()?;
    let pet = tempfile::tempdir()?;
    let mut session = tracing::info_span!("arrange").in_scope(|| -> Result<_> {
        write(root.path())?;
        modality::pet_series(pet.path())?;
        for index in 1..=3 {
            let path = pet.path().join(format!("pet-{index}.dcm"));
            let mut file = DicomFile::open(&path)?;
            file.put_value(DicomTag::new(0x10, 0x20), VR::LO, "MISMATCH");
            file.write_to_file(path)?;
        }
        comparison(root.path(), SECONDARY)
    })?;
    let source = crate::dicom::loader::load_volume_from_path(pet.path())?;
    let mut pixels: [u8; 32] =
        std::array::from_fn(|i| u8::try_from(3 * i + 1).expect("small frame"));
    let original = pixels;
    let act = tracing::info_span!("act").entered();
    let overlay = session.app.attach_pet(pet.path(), 0.5);
    let render = |pixels: &mut [u8], pet: &crate::LoadedVolume| -> Result<_> {
        Ok(overlay_pet_slice(
            pixels,
            session.app.loaded.as_ref().context("CT")?,
            0,
            1,
            pet,
            WindowLevel::new(1., 3.),
            0.5,
        ))
    };
    let direct = render(&mut pixels, &source)?;
    let matching = tempfile::tempdir()?;
    modality::pet_series(matching.path())?;
    let mut matched = crate::dicom::loader::load_volume_from_path(matching.path())?;
    let mut admitted = original;
    render(&mut admitted, &matched)??;
    matched.patient_id = Some("MISMATCH".into());
    let inconsistent = render(&mut pixels, &matched)?;
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    assert_ne!(admitted, original);
    assert_eq!(pixels, original);
    for result in [direct, inconsistent] {
        assert_eq!(
            result,
            Err(crate::render::fusion::FusionError::IncompatibleFrameOfReference)
        );
    }
    assert!(overlay
        .expect_err("cross-patient import")
        .to_string()
        .contains("patient identifiers"));
    assert_eq!(session.app.overlays.label(), None);
    Ok(())
}
