//! Reader journey on the downloaded TCIA MRI-DIR porcine phantom.
use super::*;
use crate::presentation::native_session::tests::support::control_center;
use crate::presentation::native_session::window_controls::Menu;
use metis_platform::native::MouseButton;

fn menu_click(viewer: &mut NativeViewerSession, menu: Option<Menu>, action: WindowAction) {
    let (x, y) = control_center(viewer, menu, action);
    viewer
        .handle_events(&[
            WindowEvent::PointerDown {
                x,
                y,
                button: MouseButton::Left,
            },
            WindowEvent::PointerUp {
                x,
                y,
                button: MouseButton::Left,
            },
        ])
        .expect("use the visible menu row");
}

/// Capture the presented region of each image. Fractional fit scales assign a
/// screen pixel to the half-open image rectangle by its center (x + ½, y + ½).
fn displayed_images(viewer: &NativeViewerSession) -> Vec<Vec<u32>> {
    let stride = usize::try_from(viewer.framebuffer.width()).expect("framebuffer width");
    let rows = viewer.framebuffer.pixels().chunks_exact(stride);
    assert_eq!(viewer.viewports.len(), 3);
    viewer
        .viewports
        .iter()
        .map(|pane| {
            let mut image = Vec::new();
            for (y, row) in rows.clone().enumerate() {
                let cy = f64::from(u32::try_from(y).expect("surface row")) + 0.5;
                for (x, &pixel) in row.iter().enumerate() {
                    let cx = f64::from(u32::try_from(x).expect("surface column")) + 0.5;
                    if pane.contains(cx, cy) && pane.image.contains(cx, cy) {
                        image.push(pixel);
                    }
                }
            }
            assert!(
                image.windows(2).any(|pair| pair[0] != pair[1]),
                "expected visible MRI detail"
            );
            image
        })
        .collect()
}

#[test]
fn native_anonymize_reopens_real_mri_with_identical_voxels_and_three_rendered_planes() {
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .with_test_writer()
            .finish(),
    );
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../test_data/2_head_mri_t2/DICOM");
    let (mut viewer, _initial) = tracing::info_span!("arrange").in_scope(session);
    viewer
        .open_study_path(&source)
        .expect("open the downloaded 94-instance phantom");
    viewer
        .apply_window_action(WindowAction::ToggleOverlay)
        .expect("hide labels for the image comparison");
    assert!(!viewer.app.show_overlay);
    viewer.refresh_frame().expect("display source planes");
    let displayed = displayed_images(&viewer);
    let volume = viewer.app.loaded.as_ref().expect("read source");
    let values = std::sync::Arc::clone(&volume.data);
    assert_eq!(volume.shape, [94, 512, 512]);
    assert_ne!(volume.patient_id.as_deref(), Some("ANON001"));
    let planes = viewer.views.each_ref().map(|v| v.frame.rgba().to_vec());
    let parent = tempfile::tempdir().expect("local destination");
    let output = parent.path().join("strict");
    tracing::info_span!("act").in_scope(|| {
        viewer
            .anonymize_to(
                &output,
                AnonymizationScope::Series,
                Deidentification::Strict,
            )
            .expect("write verified copy");
        menu_click(&mut viewer, None, WindowAction::OpenMenu(Menu::Anonymize));
        menu_click(
            &mut viewer,
            Some(Menu::Anonymize),
            WindowAction::OpenExportedCopy,
        );
    });
    let _check = tracing::info_span!("assert").entered();
    assert_eq!(viewer.study_root.as_deref(), Some(output.as_path()));
    let reopened = viewer.app.loaded.as_ref().expect("decoded copy");
    assert_eq!(reopened.patient_name.as_deref(), Some("ANONYMOUS"));
    assert_eq!(reopened.patient_id.as_deref(), Some("ANON001"));
    assert_eq!(reopened.shape, [94, 512, 512]);
    assert!(values
        .iter()
        .zip(reopened.data.iter())
        .all(|(a, b)| a.to_bits() == b.to_bits()));
    assert_eq!(values.len(), reopened.data.len());
    assert!(
        displayed_images(&viewer) == displayed,
        "reopened MRI changed the presented image pixels"
    );
    for (view, expected) in viewer.views.iter().zip(planes) {
        assert!(
            view.frame.rgba() == expected,
            "export changed pixels on axis {}",
            view.axis
        );
    }
}

#[test]
fn native_anonymize_failed_export_or_new_study_clears_reopen_target() {
    let (mut viewer, root) = session_on_study();
    let parent = tempfile::tempdir().expect("output parent");
    let output = parent.path().join("first");
    viewer
        .anonymize_to(
            &output,
            AnonymizationScope::Series,
            Deidentification::Strict,
        )
        .expect("first export");
    assert!(viewer
        .anonymize_to(
            &output,
            AnonymizationScope::Series,
            Deidentification::Strict
        )
        .is_err());
    viewer
        .apply_window_action(WindowAction::OpenExportedCopy)
        .expect("no completed export");
    assert_eq!(viewer.study_root.as_deref(), Some(root.path()));
    assert!(viewer.app.status_message.contains("Export a DICOM copy"));
    let second = parent.path().join("second");
    viewer
        .anonymize_to(&second, AnonymizationScope::Study, Deidentification::Basic)
        .expect("second export");
    viewer
        .open_study_path(&output)
        .expect("explicitly open another folder");
    viewer
        .apply_window_action(WindowAction::OpenExportedCopy)
        .expect("new study has no export");
    assert_eq!(viewer.study_root.as_deref(), Some(output.as_path()));
}

fn check_study_copy_selection(
    viewer: &mut NativeViewerSession,
    source: &Path,
    count: usize,
    shape: [usize; 3],
) {
    let destinations = tempfile::tempdir().expect("private export destinations");
    for profile in [Deidentification::Basic, Deidentification::Strict] {
        viewer.open_study_path(source).expect("open source folder");
        let catalog = viewer.series_browser.as_ref().expect("source catalog");
        assert_eq!(catalog.len(), count);
        let index = catalog.active_index();
        let original = viewer.app.loaded.as_ref().expect("source volume");
        assert_eq!(original.shape, shape);
        let pixels = std::sync::Arc::clone(&original.data);
        let output = destinations.path().join(format!("{profile:?}"));
        viewer
            .anonymize_to(&output, AnonymizationScope::Study, profile)
            .expect("export whole study");
        menu_click(viewer, None, WindowAction::OpenMenu(Menu::Anonymize));
        menu_click(
            viewer,
            Some(Menu::Anonymize),
            WindowAction::OpenExportedCopy,
        );
        assert_eq!(viewer.study_root.as_deref(), Some(output.as_path()));
        let catalog = viewer.series_browser.as_ref().expect("reopened catalog");
        assert_eq!(catalog.len(), count);
        assert_eq!(catalog.active_index(), index);
        let reopened = viewer.app.loaded.as_ref().expect("reopened volume");
        assert_eq!(reopened.patient_id.as_deref(), Some("ANON001"));
        assert_eq!(reopened.shape, shape);
        assert!(
            pixels.as_slice() == reopened.data.as_slice(),
            "export opened different image data"
        );
    }
}

#[test]
fn native_anonymize_opens_same_acquisition_for_both_profiles_with_missing_series_numbers() {
    let (mut viewer, _) = session();
    let source = tempfile::tempdir().expect("study directory");
    let other = fixtures::SAMPLES.map(|v| v.wrapping_add(1));
    fixtures::write_study(source.path(), "CT", "2.25.891", &fixtures::SAMPLES)
        .expect("first series");
    fixtures::write_study(source.path(), "CT", "2.25.892", &other).expect("second series");
    check_study_copy_selection(&mut viewer, source.path(), 2, fixtures::SHAPE);
}

#[test]
#[ignore = "requires the locally retained five-series CT on Windows"]
fn retained_ct_windows_reopens_both_profiles_from_anonymize_menu() {
    let source = PathBuf::from(std::env::var_os("RITK_RETAINED_CT").expect("RITK_RETAINED_CT"));
    let (mut viewer, _prior) = session();
    check_study_copy_selection(&mut viewer, &source, 5, [34, 512, 512]);
}

#[test]
fn native_strict_export_removes_previous_records_and_direct_identifiers() {
    use ritk_dicom::dataset::{
        DataElement, Dataset, DicomFile, DicomTag, PrimitiveValue, Sequence, Value, VR,
    };

    let (mut viewer, root) = session();
    let source = instances(root.path()).swap_remove(0);
    let original = DicomTag::new(0x0400, 0x0561);
    let encrypted = DicomTag::new(0x0400, 0x0500);
    let alternate_ids = DicomTag::new(0x0010, 0x1002);
    let source_marker = "FICTIONAL-AUDIT-SOURCE";
    let audit = Dataset::from_elements([DataElement::new(
        DicomTag::new(0x0400, 0x0564),
        VR::LO,
        PrimitiveValue::from(source_marker),
    )]);
    let encrypted_item = Dataset::from_elements([DataElement::new(
        DicomTag::new(0x0400, 0x0520),
        VR::OB,
        PrimitiveValue::from(vec![0xAA_u8, 0x55]),
    )]);
    let alternate_id = Dataset::from_elements([
        DataElement::new(
            DicomTag::new(0x0010, 0x0020),
            VR::LO,
            PrimitiveValue::from("FICTIONAL-ALTERNATE-ID"),
        ),
        DataElement::new(
            DicomTag::new(0x0010, 0x0024),
            VR::SQ,
            Value::Sequence(Sequence::from(vec![Dataset::from_elements([
                DataElement::new(
                    DicomTag::new(0x0040, 0x0032),
                    VR::UT,
                    PrimitiveValue::from("FICTIONAL-ISSUING-AUTHORITY"),
                ),
            ])])),
        ),
    ]);
    let mut object = DicomFile::open(&source).expect("parse the source fixture");
    for (tag, item) in [
        (original, audit),
        (encrypted, encrypted_item),
        (alternate_ids, alternate_id),
    ] {
        object.put(DataElement::new(
            tag,
            VR::SQ,
            Value::Sequence(Sequence::from(vec![item])),
        ));
    }
    let direct_identifiers = [
        (DicomTag::new(0x0010, 0x1005), VR::PN, "FICTIONAL^BIRTHNAME"),
        (DicomTag::new(0x0010, 0x1090), VR::LO, "FICTIONAL-LOCATOR"),
        (DicomTag::new(0x0010, 0x2155), VR::LT, "FICTIONAL-TELECOM"),
        (DicomTag::new(0x0010, 0x1060), VR::PN, "FICTIONAL^MOTHER"),
        (DicomTag::new(0x0010, 0x21B0), VR::LT, "FICTIONAL-HISTORY"),
        (DicomTag::new(0x0010, 0x4000), VR::LT, "FICTIONAL-COMMENT"),
        (DicomTag::new(0x0040, 0x0011), VR::SH, "FICTIONAL-WARD"),
        (DicomTag::new(0x0040, 0x0250), VR::DA, "20170419"),
        (DicomTag::new(0x0040, 0x0251), VR::TM, "173256"),
        (DicomTag::new(0x0040, 0x0253), VR::SH, "FICTIONAL-ID"),
        (
            DicomTag::new(0x0040, 0x0254),
            VR::LO,
            "FICTIONAL-DESCRIPTION",
        ),
    ];
    for (tag, vr, value) in direct_identifiers {
        object.put(DataElement::new(tag, vr, PrimitiveValue::from(value)));
    }
    object
        .write_to_file(&source)
        .expect("write the fictional audit fixture");
    assert_eq!(
        leaks(std::slice::from_ref(&source), &[source_marker]),
        ["0400,0564"]
    );
    let reread = DicomFile::open(&source).expect("reparse source fixture");
    let forbidden = direct_identifiers
        .map(|(tag, _, _)| tag)
        .into_iter()
        .chain([alternate_ids, original, encrypted])
        .collect::<Vec<_>>();
    for tag in &forbidden {
        reread
            .element(*tag)
            .unwrap_or_else(|error| panic!("fixture must include {tag:?}: {error}"));
    }
    let source_bytes = std::fs::read(&source).expect("read source bytes");
    viewer
        .open_study_path(root.path())
        .expect("open source study");
    let before = viewer.app.loaded.as_ref().expect("source image");
    let shape = before.shape;
    let pixels = std::sync::Arc::clone(&before.data);
    let parent = tempfile::tempdir().expect("export parent");
    let output = parent.path().join("strict");
    viewer
        .anonymize_to(
            &output,
            AnonymizationScope::Series,
            Deidentification::Strict,
        )
        .expect("write the Strict export");
    for path in exported(&output) {
        let output_object = DicomFile::open(&path).expect("parse written Part 10 file");
        let retained = forbidden
            .iter()
            .copied()
            .filter(|tag| output_object.element(*tag).is_ok())
            .collect::<Vec<_>>();
        assert!(retained.is_empty(), "Strict retained {retained:?}");
    }
    assert_eq!(
        std::fs::read(source).expect("read original DICOM after export"),
        source_bytes
    );
    viewer
        .open_study_path(&output)
        .expect("reopen exported series");
    let after = viewer.app.loaded.as_ref().expect("exported image");
    assert_eq!(after.shape, shape);
    assert_eq!(after.data.as_slice(), pixels.as_slice());
}

#[test]
fn native_coded_study_reopens_every_ct_and_mri_voxel() -> anyhow::Result<()> {
    for (study, slices) in [("3_head_ct_mridir", 409), ("2_head_mri_t2", 94)] {
        verify_coded_copy(study, slices, false)?;
    }
    Ok(())
}

#[test]
fn burned_in_study_dialog_reopens_all_unmarked_ct_voxels() -> anyhow::Result<()> {
    verify_coded_copy("3_head_ct_mridir", 409, true)
}

fn verify_coded_copy(study: &str, slices: usize, masking: bool) -> anyhow::Result<()> {
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .with_test_writer()
            .finish(),
    );
    let arrange = tracing::info_span!("arrange").entered();
    let (mut viewer, _initial) = session();
    let source =
        Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("../../test_data/{study}/DICOM"));
    viewer.open_study_path(&source)?;
    let parent = tempfile::tempdir()?;
    let output = parent.path().join("study-copy");
    let values = std::sync::Arc::clone(&viewer.app.loaded.as_ref().expect("original volume").data);
    let code = ritk_io::format::dicom::anonymize::CodedStudyProfile::new("S2-99-017")?;
    drop(arrange);
    let act = tracing::info_span!("act").entered();
    if masking {
        menu_click(&mut viewer, None, WindowAction::OpenMenu(Menu::Anonymize));
        menu_click(
            &mut viewer,
            Some(Menu::Anonymize),
            WindowAction::ReviewStudy,
        );
        let x = i32::try_from(viewer.surface_width / 2)?;
        let y = i32::try_from(viewer.surface_height / 2)? + 56;
        let button = MouseButton::Left;
        viewer.handle_events(&[
            WindowEvent::PointerDown { x, y, button },
            WindowEvent::PointerUp { x, y, button },
        ])?;
        assert!(viewer.window_chrome.mask_burned_text);
        viewer.handle_events(&[WindowEvent::KeyDown {
            virtual_key: 0x1b,
            repeated: false,
            modifiers: Default::default(),
        }])?;
    }
    viewer.anonymize_to(
        &output,
        AnonymizationScope::Study,
        Deidentification::Coded(code),
    )?;
    if masking {
        assert_eq!(
            viewer.app.status_message,
            "Scanning for burned-in text... Esc cancels."
        );
        super::burned::wait_for_export(&mut viewer)?;
        assert_eq!(viewer.exported_copy.as_deref(), Some(output.as_path()));
    }
    viewer.handle_events(&[WindowEvent::KeyDown {
        virtual_key: 0x1b,
        repeated: false,
        modifiers: Default::default(),
    }])?;
    menu_click(&mut viewer, None, WindowAction::OpenMenu(Menu::Anonymize));
    menu_click(
        &mut viewer,
        Some(Menu::Anonymize),
        WindowAction::OpenExportedCopy,
    );
    drop(act);
    let _check = tracing::info_span!("assert").entered();
    assert_eq!(std::fs::read_dir(&output)?.count(), slices);
    assert_eq!(viewer.study_root.as_deref(), Some(output.as_path()));
    let volume = viewer.app.loaded.as_ref().expect("reopened study");
    assert_eq!(volume.shape, [slices, 512, 512]);
    assert_eq!(volume.patient_id.as_deref(), Some("S2-99-017"));
    assert_eq!(volume.patient_name.as_deref(), Some("S2-99-017"));
    assert_eq!(values.len(), slices * 512 * 512);
    assert_eq!(volume.data.len(), values.len());
    assert!(values
        .iter()
        .zip(volume.data.iter())
        .all(|(a, b)| a.to_bits() == b.to_bits()));
    Ok(())
}
