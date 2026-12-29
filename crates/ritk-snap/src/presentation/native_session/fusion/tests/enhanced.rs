//! Top-level instance positions cannot qualify a multi-gate reconstruction.
mod origins;
use super::*;
use crate::dicom::loader::tests::fixtures::{write_oriented_study_with_windows, PositionedSlices};
use ritk_dicom::dataset::{DicomFile, DicomTag, VR};

use crate::presentation::native_session::window_controls::WindowAction;
use ritk_dicom::dataset::{Dataset, Value};
use std::path::Path;

pub(in crate::presentation::native_session) fn items(
    obj: &mut Dataset,
    group: u16,
    element: u16,
) -> &mut [Dataset] {
    let Value::Sequence(seq) = obj
        .get_mut(DicomTag::new(group, element))
        .expect("sequence")
        .value_mut()
    else {
        panic!("fixture sequence")
    };
    seq.items_mut()
}

pub(in crate::presentation::native_session) fn study(
    root: &Path,
    edit: impl Fn(&mut DicomFile),
) -> Result<NativeViewerSession> {
    let files = ritk_io::write_dynamic_gated_pet_concatenation(root);
    for (path, z) in files.into_iter().zip([4, 7]) {
        let mut file = DicomFile::open(&path)?;
        file.put_value(DicomTag::new(0x20, 0x0d), VR::UI, "2.25.20260905");
        file.put_value(DicomTag::new(0x20, 0x52), VR::UI, "2.25.181590");
        file.put_value(DicomTag::new(0x20, 0x32), VR::DS, format!(r"0\0\{z}"));
        file.put_value(DicomTag::new(0x10, 0x20), VR::LO, "RITK-TEST-001");
        edit(&mut file);
        file.write_to_file(path)?;
    }
    write_oriented_study_with_windows(
        &root.join(PRIMARY),
        "CT",
        PRIMARY,
        &std::array::from_fn::<_, 24, _>(|i| u8::try_from(2 * i + 1).expect("24 samples")),
        (Some([2., 2.]), true),
        PositionedSlices {
            origins: [4, 7, 10].map(|z| [0, 0, z]),
            orientation: r"1\0\0\0\1\0",
            frame: Some("2.25.181590"),
        },
        [Some((108., 256.)); 3],
    )?;
    comparison(root, "2.25.325")
}

#[test]
fn fusion_rejects_instance_geometry_for_gated_pet_in_either_role() -> Result<()> {
    let _trace = crate::tests::trace();
    let dir = tempfile::tempdir()?;
    let mut session = tracing::info_span!("arrange").in_scope(|| {
        study(dir.path(), |file| {
            items(file, 0x5200, 0x9229)[0].remove_element(DicomTag::new(0x28, 0x9110));
            file.put_value(DicomTag::new(0x28, 0x30), VR::DS, r"2\2");
        })
    })?;
    session.refresh_frame()?;
    for order in [0, 1] {
        tracing::info_span!("act").in_scope(|| controls::select(&mut session, order))?;
        let _assert = tracing::info_span!("assert").entered();
        assert_eq!(session.viewports.len(), 2, "must keep the two source panes");
        let status = &session.active_app().status_message;
        assert!(status.contains("Enhanced PET"), "{status}");
        assert_eq!(
            session.compare_panels[0]
                .app
                .enhanced_pet_selection()
                .expect("source still open")
                .selected_index(),
            0
        );
    }
    Ok(())
}

#[test]
fn aligned_gates_in_either_role_pin_their_dimensions_and_selected_grid() -> Result<()> {
    let _trace = crate::tests::trace();
    for order in [0, 1] {
        let root = tempfile::tempdir()?;
        let mut session = tracing::info_span!("arrange", order).in_scope(|| {
            study(root.path(), |file| {
                file.remove_element(DicomTag::new(0x20, 0x32));
            })
        })?;
        session.refresh_frame()?;
        for (phase, key) in ["T1 S1 C1", "T1 S1 C2", "T2 S1 C1", "T2 S1 C2"]
            .into_iter()
            .enumerate()
        {
            let act = tracing::info_span!("act", phase).entered();
            let selection = Arc::clone(data(&session.compare_panels[0].app));
            controls::select(&mut session, order)?;
            drop(act);
            let _assert = tracing::info_span!("assert").entered();
            assert_eq!(
                session.viewports.len(),
                3,
                "{}",
                session.active_app().status_message
            );
            assert!(session.series_panel_label(1)?.contains(key));
            let label = session.series_panel_label(2)?;
            assert!(
                label.contains(key) && label.contains("Fusion 50%"),
                "{label}"
            );
            if order == 1 {
                assert!(Arc::ptr_eq(data(session.active_app()), &selection));
                assert!(!session
                    .active_app_mut()
                    .select_enhanced_pet_phase((phase + 1) % 4));
            }
            if phase == 0 {
                let size = (session.framebuffer.width(), session.framebuffer.height());
                session.handle_events(&[WindowEvent::Resized {
                    width: 900,
                    height: 640,
                }])?;
                let narrow = session.series_panel_label(2)?;
                assert!(
                    narrow.contains("Fusion 50%") && narrow.contains("[V1]"),
                    "{narrow}"
                );
                let area = session.window_chrome.viewport_area(900, 640)?;
                assert!(session
                    .workspace_layout
                    .grid()
                    .context("comparison")?
                    .title_fits(area, 2, &narrow)?);
                session.handle_events(&[WindowEvent::Resized {
                    width: size.0,
                    height: size.1,
                }])?;
            }
            let frame = session.compare_panels[1].view.frame().clone();
            if phase < 3 {
                session.active_panel = 1;
                assert!(session.apply_window_action(WindowAction::StepEnhancedPetVolume(1))?);
                session.refresh_frame()?;
                assert!(!session.series_panel_label(1)?.contains(key));
                assert_eq!(session.series_panel_label(2)?, label);
                assert_eq!(session.compare_panels[1].view.frame(), &frame);
                session.active_panel = 2;
            }
        }
    }
    Ok(())
}

#[test]
fn selected_gate_can_move_outside_the_other_image_without_replacing_the_blend() -> Result<()> {
    let _trace = crate::tests::trace();
    for order in [0, 1] {
        let root = tempfile::tempdir()?;
        let mut session = tracing::info_span!("arrange").in_scope(|| {
            study(root.path(), |file| {
                // Both members retain plausible top-level positions. Shift only T1 C2.
                let frame = &mut items(file, 0x5200, 0x9230)[2];
                let plane = &mut items(frame, 0x20, 0x9113)[0];
                let tag = DicomTag::new(0x20, 0x32);
                let old = plane
                    .element(tag)
                    .expect("position")
                    .to_str()
                    .expect("DS")
                    .into_owned();
                plane.put_value(tag, VR::DS, format!("100{}", &old[1..]));
            })
        })?;
        session.refresh_frame()?;
        controls::select(&mut session, order)?;
        assert_eq!(
            session.viewports.len(),
            3,
            "{}",
            session.active_app().status_message
        );
        let before = session.compare_panels[1].view.frame().clone();
        let label = session.series_panel_label(2)?;
        let act = tracing::info_span!("act").entered();
        session.active_panel = 1;
        assert!(session.apply_window_action(WindowAction::StepEnhancedPetVolume(1))?);
        session.refresh_frame()?;
        assert_eq!(
            session.active_app().loaded.as_ref().expect("gate").origin[0],
            100.
        );
        session.active_panel = 2;
        controls::select(&mut session, order)?;
        drop(act);
        let _assert = tracing::info_span!("assert").entered();
        assert!(
            session.active_app().status_message.contains("overlap"),
            "{}",
            session.active_app().status_message
        );
        assert_eq!(session.series_panel_label(2)?, label);
        assert_eq!(session.compare_panels[1].view.frame(), &before);
    }
    Ok(())
}

#[test]
fn admission_rejects_a_detached_selection_in_either_role() -> Result<()> {
    let _trace = crate::tests::trace();
    let root = tempfile::tempdir()?;
    let mut session = tracing::info_span!("arrange").in_scope(|| study(root.path(), |_| {}))?;
    let pet = &mut session.compare_panels[0].app;
    let original = pet.loaded.as_ref().context("PET")?.clone();
    for field in [
        "samples",
        "geometry",
        "calibration",
        "identity",
        "SOP class",
        "SOP instance",
        "selection",
        "padding",
    ] {
        let mut changed = original.clone();
        let meta = changed.metadata.as_mut().context("metadata")?;
        match field {
            "samples" => changed.data = Arc::new((*changed.data).clone()),
            "geometry" => changed.origin[1] = changed.origin[1].next_up(),
            "calibration" => {
                meta.enhanced_pet_suv = meta
                    .enhanced_pet_selection
                    .as_ref()
                    .context("volumes")?
                    .volumes()[1]
                    .suv_bw
                    .clone()
            }
            "identity" => meta.series_instance_uid = None,
            "SOP class" => meta.slices[0].sop_class_uid = None,
            "SOP instance" => meta.slices[0].sop_instance_uid = meta.slices[1].sop_instance_uid,
            "selection" => meta.enhanced_pet_selection = None,
            "padding" => changed.padding.try_mark(0).expect("valid sample"),
            _ => unreachable!(),
        }
        pet.loaded = Some(changed);
        for (primary, secondary) in [(&session.app, &*pet), (&*pet, &session.app)] {
            let mut candidate = SnapApp::default();
            let result = tracing::info_span!("act", field)
                .in_scope(|| candidate.prepare_comparison(primary, secondary, [0, 1]));
            let _assert = tracing::info_span!("assert", field).entered();
            let reason = result.expect_err(field);
            assert!(
                reason.to_string().contains("Enhanced PET"),
                "{field}: {reason}"
            );
            assert!(!candidate.overlays.has_fusion());
        }
    }
    Ok(())
}

#[test]
fn imported_heatmap_requires_the_same_selected_frame_evidence() -> Result<()> {
    use crate::render::{overlay_pet_slice, FusionError, WindowLevel};
    let _trace = crate::tests::trace();
    let root = tempfile::tempdir()?;
    let session = tracing::info_span!("arrange").in_scope(|| {
        study(root.path(), |file| {
            let position = DicomTag::new(0x20, 0x32);
            file.remove_element(position);
            // Keep the original CT centre z=7 mm. Double the PET pitch so
            // it lies halfway between SUVbw 0.5 at z=4 and 1.0 at z=10.
            for frame in items(file, 0x5200, 0x9230) {
                let plane = &mut items(frame, 0x20, 0x9113)[0];
                if plane
                    .element(position)
                    .expect("position")
                    .to_str()
                    .expect("DS")
                    == r"0\0\7"
                {
                    plane.put_value(position, VR::DS, r"0\0\10");
                }
            }
        })
    })?;
    use iris::color::{ColorMap, Normalized};
    let primary = session.app.loaded.as_ref().context("CT")?;
    let mut pet = session.compare_panels[0]
        .app
        .loaded
        .as_ref()
        .context("PET")?
        .clone();
    let base = [0, 0, 0, 255].repeat(8);
    let mut pixels = base.clone();
    let paint = |image: &mut [u8], source: &crate::LoadedVolume| {
        overlay_pet_slice(
            image,
            primary,
            0,
            1,
            source,
            WindowLevel {
                center: 1.,
                width: 2.,
            },
            1.,
        )
    };
    let act = tracing::info_span!("act").entered();
    paint(&mut pixels, &pet)?;
    let mut rejected = base.clone();
    pet.origin[0] = pet.origin[0].next_up();
    let refusal = paint(&mut rejected, &pet);
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    // LINEAR centre 1, width 2 maps 0.75 to round(255 × 0.75) = 191.
    // The singleton PET plane covers only the first CT voxel.
    let expected = crate::render::NamedColorMap::Hot
        .sample(Normalized::from_u8(191))
        .to_rgba8();
    assert_eq!(&pixels[..4], &expected);
    assert_eq!(&pixels[4..], &base[4..]);
    assert!(matches!(refusal, Err(FusionError::MissingPatientGeometry)));
    assert_eq!(rejected, base);
    Ok(())
}

#[test]
fn compare_measured_centres_even_when_median_pitch_suggests_the_opposite() -> Result<()> {
    let _trace = crate::tests::trace();
    // Three planes give two gaps. Their median is half the endpoint
    // separation, independent of the middle position. At index one and
    // 3 mm pitch the existing coincidence bound is 2 * 3 * 2^-20 mm.
    // Place the centre just inside and outside that bound in both orders.
    for order in [0, 1] {
        for (end, middle, expected) in [("10", "7.000006", false), ("10.00004", "7.000005", true)] {
            let root = tempfile::tempdir()?;
            let mut session = tracing::info_span!("arrange", order, middle).in_scope(|| {
                study(root.path(), |_| {})?;
                for (name, z) in [("a.dcm", end), ("b.dcm", middle)] {
                    let path = root.path().join(PRIMARY).join(format!("{PRIMARY}_{name}"));
                    let mut file = DicomFile::open(&path)?;
                    file.put_value(DicomTag::new(0x20, 0x32), VR::DS, format!(r"0\0\{z}"));
                    file.write_to_file(path)?;
                }
                comparison(root.path(), "2.25.325")
            })?;
            session.refresh_frame()?;
            tracing::info_span!("act").in_scope(|| controls::select(&mut session, order))?;
            let _assert = tracing::info_span!("assert").entered();
            let status = &session.active_app().status_message;
            assert_eq!(
                session.viewports.len(),
                if expected { 3 } else { 2 },
                "{order} {middle} {status}"
            );
            if !expected {
                assert!(status.contains("does not coincide"), "{status}");
            }
        }
    }
    Ok(())
}

#[test]
fn acquired_partner_cannot_substitute_object_geometry_for_frame_positions() -> Result<()> {
    let _trace = crate::tests::trace();
    let root = tempfile::tempdir()?;
    let mut session = tracing::info_span!("arrange").in_scope(|| study(root.path(), |_| {}))?;
    // Change only the association. All numeric grids and UIDs still match.
    session.app.loaded.as_mut().context("CT")?.acquired_planes =
        crate::AcquiredPlanes::ObjectFrames;
    let pet = &session.compare_panels[0].app;
    for (source, other) in [(&session.app, pet), (pet, &session.app)] {
        let mut candidate = SnapApp::default();
        let refusal = tracing::info_span!("act")
            .in_scope(|| candidate.prepare_comparison(source, other, [0, 1]))
            .expect_err("missing partner frame positions");
        let _assert = tracing::info_span!("assert").entered();
        assert!(
            matches!(
                refusal.downcast_ref::<crate::render::FusionError>(),
                Some(crate::render::FusionError::MissingPatientGeometry)
            ),
            "{refusal}"
        );
        assert!(!candidate.overlays.has_fusion());
    }
    Ok(())
}
