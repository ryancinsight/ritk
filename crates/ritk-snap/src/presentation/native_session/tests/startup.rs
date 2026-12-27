//! Empty desktop startup and subsequent opening of a study in the same session.

use super::super::startup::create_session;
use super::support::control_center;
use super::*;

#[test]
fn source_free_open_reports_invalid_diffusion_on_startup_and_study_open() -> Result<()> {
    use ritk_dicom::dataset::{DataElement, DicomFile, PrimitiveValue, VR};
    use ritk_dicom::{DicomTag, ParseBudget, TransferSyntaxKind};

    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let arrange = tracing::info_span!("arrange").entered();
    let root = tempfile::tempdir()?;
    let folder = root.path().join("synthetic-patient-folder");
    std::fs::create_dir(&folder)?;
    let entries =
        fixtures::write_study(root.path(), "MR", fixtures::SERIES_UID, &fixtures::SAMPLES)?;
    let mut file = DicomFile::parse(entries[0].1.clone().into(), &ParseBudget::DEFAULT)?;
    // Diffusion Gradient Orientation has VM 3. One finite FD is malformed.
    file.put(DataElement::new(
        DicomTag::new(0x0018, 0x9089),
        VR::FD,
        PrimitiveValue::from(0.5_f64),
    ));
    let path = folder.join("synthetic-exam-name.dcm");
    file.write_dataset(
        std::fs::File::create(&path)?,
        &TransferSyntaxKind::ExplicitVrLittleEndian,
    )?;
    let mode = NativePresentationSelection::Responsive;
    let mut viewer = create_session(None, None, false, mode, false, None, Arc::default())?;
    drop(arrange);
    let act = tracing::info_span!("act").entered();
    viewer.begin_study_open_path(folder)?;
    viewer.wait_for_study_open();
    let startup = prepare_initial_study(&mut viewer.app, &path, None, false);
    let selected = crate::dicom::loader::load_volume_from_series_uid(&path, fixtures::SERIES_UID);
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    let Err(error) = startup else {
        panic!("invalid orientation must prevent startup");
    };
    let reason = "DICOM Diffusion Gradient Orientation must contain three numbers";
    assert_eq!(
        viewer.app.status_message,
        format!("Could not open study: {reason}")
    );
    for diagnostic in [error, selected.expect_err("invalid diffusion stack")] {
        assert!(diagnostic.chain().any(|cause| cause.to_string() == reason));
        assert!(!format!("{diagnostic:#}").contains("synthetic-"));
    }
    assert!(!viewer.app.presentation_snapshot().loaded());
    Ok(())
}

#[test]
fn pathless_launch_stays_open_until_the_user_adds_a_study() {
    let root = tempfile::tempdir().expect("study folder");
    fixtures::write_study(root.path(), "CT", fixtures::SERIES_UID, &fixtures::SAMPLES)
        .expect("write a DICOM series");

    for mode in [
        NativePresentationSelection::Fixed(NativePresentationMode::Orthogonal),
        NativePresentationSelection::Responsive,
    ] {
        let mut viewer = create_session(None, None, false, mode, false, None, Arc::default())
            .expect("start without an image set");
        assert!(!viewer.app.presentation_snapshot().loaded());
        assert!(viewer.study_root.is_none());
        assert!(viewer.series_browser.is_none());
        assert!(matches!(
            viewer.handle_events(&[]).expect("idle empty window"),
            NativeFlow::Continue { .. }
        ));
        control_center(&viewer, None, WindowAction::OpenStudy);
        let pane = &viewer.viewports[0];
        assert!(pane.scrollbar.is_none());
        let x = i32::try_from(pane.panel_x + pane.panel_width / 2).expect("pane center");
        let y = i32::try_from(pane.panel_y + pane.panel_height - 2).expect("pane footer");
        assert_eq!(
            viewer.framebuffer.get_pixel(x, y),
            metis_platform::Color::BLACK
        );

        viewer
            .open_study_path(root.path())
            .expect("open first study");
        viewer.refresh_frame().expect("render the first study");
        assert!(viewer.app.presentation_snapshot().loaded());
        assert_eq!(viewer.study_root.as_deref(), Some(root.path()));
        assert_eq!(viewer.primary_series_index, Some(0));
        assert_eq!(viewer.views[0].frame().width(), 4);
    }
}

#[cfg(not(windows))]
#[test]
fn headless_capture_uses_one_retained_frame_and_idle_batch() {
    let root = tempfile::tempdir().expect("synthetic CT study");
    fixtures::write_study(root.path(), "CT", fixtures::SERIES_UID, &fixtures::SAMPLES)
        .expect("write CT study");
    let output = root.path().join("offscreen.png");
    let outcome = run_native_viewer(
        root.path(),
        None,
        Some(&output),
        NativePresentationMode::Orthogonal,
        true,
    )
    .expect("run the Métis offscreen session");
    assert!(outcome.snapshot().loaded());
    assert_eq!(outcome.presented_frames(), 1);
    assert_eq!(outcome.event_batches(), 1);
    assert_eq!(outcome.translated_events(), 0);
    assert!(!outcome.destroyed());
    assert_eq!(
        (outcome.surface_width(), outcome.surface_height()),
        (INITIAL_WIDTH, INITIAL_HEIGHT)
    );
    let frame = image::open(&output)
        .expect("decode captured PNG")
        .to_rgba8();
    assert_eq!(frame.dimensions(), (INITIAL_WIDTH, INITIAL_HEIGHT));
    assert!(frame.pixels().any(|pixel| pixel.0[..3] != [0, 0, 0]));
}

#[cfg(not(windows))]
#[test]
#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn headless_host_rejects_interactive_launch_without_capture_destination() {
    let root = tempfile::tempdir().expect("empty study root");
    let result = run_native_viewer(
        root.path(),
        None,
        None,
        NativePresentationMode::Orthogonal,
        false,
    );
    let error = result.expect_err("no interactive native surface on this host");
    assert!(error.to_string().contains("supply a capture destination"));
}

#[test]
#[ignore = "requires GDCM_DATA pointing to GDCMData 9b38ac7"]
fn gdcm_standalone_ct_startup_and_thumbnail() -> anyhow::Result<()> {
    let source = std::path::PathBuf::from(std::env::var("GDCM_DATA")?);
    let folder = tempfile::tempdir()?;
    let names = ["CT-MONO2-8-abdo.dcm", "CT-MONO2-12-lomb-an2.acr"];
    for name in names {
        std::fs::copy(source.join(name), folder.path().join(name))?;
    }
    let mut indices = Vec::new();
    for name in names {
        let path = folder.path().join(name);
        let mut viewer = create_session(
            Some(&path),
            None,
            false,
            NativePresentationSelection::Responsive,
            false,
            None,
            Arc::default(),
        )?;
        viewer.refresh_frame()?;
        assert!(viewer.app.presentation_snapshot().loaded());
        let browser = viewer.series_browser.as_mut().expect("standalone catalog");
        let index = browser.active_index();
        assert!(browser.thumbnail(index).is_some());
        assert!(browser.index_for_uid("").is_none());
        indices.push(index);
    }
    assert_ne!(indices[0], indices[1]);
    Ok(())
}

#[test]
fn workflow_nifti_superior_at_top_preserves_storage() -> anyhow::Result<()> {
    let _trace = crate::tests::trace();
    let _arrange = tracing::info_span!("arrange").entered();
    let root = tempfile::tempdir()?;
    let path = root.path().join("ramp.nii.gz");
    let image = ritk_image::Image::<f32, coeus_core::SequentialBackend, 3>::from_flat(
        (0..60).map(|i| if i >= 40 { 255. } else { 0. }).collect(),
        [3, 4, 5],
        ritk_spatial::Point::new([0.; 3]),
        ritk_spatial::Spacing::new([2., 1., 1.]),
        ritk_spatial::Direction::from_row_major([0., 0., 1., 0., 1., 0., 1., 0., 0.]),
    )?;
    ritk_nifti::write_nifti(&path, &image, &coeus_core::SequentialBackend)?;
    drop(_arrange);
    let _act = tracing::info_span!("act").entered();
    let volume = load_volume_from_path(&path)?;
    let (mut session, _dir) = super::support::session_with_volume(volume);
    session
        .app
        .assign_user_window(crate::render::FileWindow::try_new(128., 256.).expect("window"));
    session.refresh_frame()?;
    drop(_act);
    let _assert = tracing::info_span!("assert").entered();
    let data = session.app.loaded.as_ref().expect("loaded");
    assert_eq!(data.data.as_slice(), image.data_slice()?);
    assert_eq!(data.spacing, [2., 1., 1.]);
    assert_eq!(data.direction[6], 1.);
    for axis in [1, 2] {
        let frame = session.views[axis].frame();
        assert_eq!(frame.rgba()[0], 255, "superior edge on axis {axis}");
        assert_eq!(frame.rgba()[frame.rgba().len() - 4], 0);
    }
    Ok(())
}
