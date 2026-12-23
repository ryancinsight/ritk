//! Exercise a real menu click, pending work, stored pixels, and source immutability.
use super::*;
use crate::presentation::native_session::{tests::support::control_center, window_controls::Menu};
use metis_platform::native::MouseButton;
use ritk_dicom::dataset::{DicomFile, DicomTag, VR};

const DATA: DicomTag = DicomTag::new(0x7fe0, 0x10);

fn toggle(viewer: &mut NativeViewerSession) -> anyhow::Result<()> {
    let menu = Menu::AdvancedAnonymize;
    let tab = control_center(viewer, None, WindowAction::OpenMenu(Menu::Anonymize));
    let more = control_center(viewer, Some(Menu::Anonymize), WindowAction::OpenMenu(menu));
    // Sixth menu row below Back to Anonymize. Hit test through the real chrome.
    let (x, y) = control_center(viewer, Some(menu), WindowAction::OpenMenu(Menu::Anonymize));
    for (x, y) in [tab, more, (x, y + 28)] {
        let button = MouseButton::Left;
        viewer.handle_events(&[
            WindowEvent::PointerDown { x, y, button },
            WindowEvent::PointerUp { x, y, button },
        ])?;
    }
    Ok(())
}

// A 5 by 7 "PAT" label inside the image, with a disjoint anatomical ramp.
fn fixture() -> Vec<u8> {
    let mut pixels = vec![32; 64 * 32];
    for (y, row) in [
        "####...###..#####",
        "#...#.#...#...#..",
        "#...#.#...#...#..",
        "####..#####...#..",
        "#.....#...#...#..",
        "#.....#...#...#..",
        "#.....#...#...#..",
    ]
    .iter()
    .enumerate()
    {
        for (x, _) in row.bytes().enumerate().filter(|(_, b)| *b == b'#') {
            pixels[(11 + y) * 64 + 23 + x] = 241;
        }
    }
    for (i, p) in pixels[24 * 64..].iter_mut().enumerate() {
        *p = 48 + u8::try_from(i % 64).expect("one row");
    }
    pixels
}

#[test]
fn burned_in_menu_changes_only_exported_label_pixels() -> anyhow::Result<()> {
    let _trace = crate::tests::trace();
    let arrange = tracing::info_span!("arrange").entered();
    let (mut viewer, root) = session();
    let before = fixture();
    for path in instances(root.path()) {
        let mut obj = DicomFile::open(&path)?;
        obj.put_value(DicomTag::new(0x28, 0x10), VR::US, 32_u16);
        obj.put_value(DicomTag::new(0x28, 0x11), VR::US, 64_u16);
        obj.put_value(DicomTag::new(0x28, 0x301), VR::CS, "NO");
        obj.put_value(DATA, VR::OB, before.clone());
        obj.write_to_file(path)?;
    }
    let source = instances(root.path())
        .into_iter()
        .map(std::fs::read)
        .collect::<std::io::Result<Vec<_>>>()?;
    viewer.open_study_path(root.path())?;
    let base = tempfile::tempdir()?;
    drop(arrange);
    for (index, enabled) in [false, true, false].into_iter().enumerate() {
        let act = tracing::info_span!("act", enabled).entered();
        if index > 0 {
            toggle(&mut viewer)?;
        }
        let output = base.path().join(index.to_string());
        viewer.anonymize_to(
            &output,
            AnonymizationScope::Series,
            Deidentification::Strict,
        )?;
        // A cold OCR worker can outlive several UI polls. Wait on the job
        // itself so a terminal error is reported immediately, even with no copy.
        wait_for_export(&mut viewer)?;
        drop(act);
        let _assert = tracing::info_span!("assert").entered();
        assert_eq!(
            viewer.exported_copy.as_ref(),
            Some(&output),
            "{}",
            viewer.app.status_message
        );
        for path in exported(&output) {
            let file = DicomFile::open(path)?;
            let after = file.element(DATA)?.to_bytes()?;
            assert_eq!(after.len(), before.len());
            for (i, &value) in before.iter().enumerate() {
                if enabled && value == 241 {
                    assert_eq!(after[i], 0, "burned-in ink survived at {i}");
                } else if !enabled || !(8..21).contains(&(i / 64)) || !(20..43).contains(&(i % 64))
                {
                    assert_eq!(after[i], value, "unrelated pixel changed at {i}");
                }
            }
        }
        if enabled {
            assert!(viewer.app.status_message.contains("3 regions"));
        }
        assert!(!viewer.anonymize_overlay);
        for (path, bytes) in instances(root.path()).iter().zip(&source) {
            assert_eq!(&std::fs::read(path)?, bytes);
        }
    }
    Ok(())
}

pub(super) fn wait_for_export(viewer: &mut NativeViewerSession) -> anyhow::Result<()> {
    let deadline = Instant::now() + Duration::from_secs(60);
    while viewer.mask_job.is_some() {
        anyhow::ensure!(Instant::now() < deadline, "masking never completed");
        viewer.handle_events(&[])?;
        if viewer.mask_job.is_some() {
            // Leave the CPU available for inference on low-core Windows hosts.
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    Ok(())
}

#[test]
fn burned_in_study_progress_cancellation_and_unmarked_mri() -> anyhow::Result<()> {
    let _trace = crate::tests::trace();
    let arrange = tracing::info_span!("arrange").entered();
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../test_data/2_head_mri_t2/DICOM");
    let (mut viewer, _old) = session();
    viewer.open_study_path(&source)?;
    toggle(&mut viewer)?;
    let output = tempfile::tempdir()?;
    drop(arrange);
    let act = tracing::info_span!("act").entered();
    viewer.anonymize_to(
        output.path(),
        AnonymizationScope::Study,
        Deidentification::Basic,
    )?;
    let deadline = Instant::now() + Duration::from_secs(30);
    let mut intermediate = false;
    while viewer.mask_job.is_some() && Instant::now() < deadline {
        let flow = viewer.handle_events(&[])?;
        if viewer.app.status_message.starts_with("Scanning text |")
            && matches!(flow, NativeFlow::Continue { repaint: true })
        {
            intermediate = true;
            break;
        }
        std::thread::yield_now();
    }
    viewer.apply_window_action(WindowAction::CancelInteraction)?;
    wait_for_export(&mut viewer)?;
    drop(act);
    tracing::info_span!("assert").in_scope(|| {
        assert!(intermediate, "no progress on idle ticks");
        assert!(viewer.exported_copy.is_none());
        assert!(
            viewer.app.status_message.contains("cancelled"),
            "{}",
            viewer.app.status_message
        );
        assert_eq!(
            std::fs::read_dir(output.path())
                .expect("destination")
                .count(),
            0
        );
    });
    let act = tracing::info_span!("act", retry = true).entered();
    viewer.anonymize_to(
        output.path(),
        AnonymizationScope::Study,
        Deidentification::Basic,
    )?;
    wait_for_export(&mut viewer)?;
    drop(act);
    let _check = tracing::info_span!("assert").entered();
    assert_eq!(
        viewer.exported_copy.as_deref(),
        Some(output.path()),
        "{}",
        viewer.app.status_message
    );
    assert!(
        viewer
            .app
            .status_message
            .contains("0 regions masked in 94 frames"),
        "{}",
        viewer.app.status_message
    );
    for i in 1..=94 {
        let input = DicomFile::open(source.join(format!("{i:08}.dcm")))?;
        let copy = DicomFile::open(output.path().join(format!("{i:06}.dcm")))?;
        assert!(
            input.element(DATA)?.to_bytes()? == copy.element(DATA)?.to_bytes()?,
            "unmarked MRI frame {i} changed"
        );
    }
    Ok(())
}

#[test]
fn manual_mask_review_waits_for_edits_and_rolls_back_on_escape() -> anyhow::Result<()> {
    use metis_platform::native::ModifierState;
    let _trace = crate::tests::trace();
    let arrange = tracing::info_span!("arrange").entered();
    let (mut viewer, root) = session();
    let before = fixture();
    for path in instances(root.path()) {
        let mut obj = DicomFile::open(&path)?;
        obj.put_value(DicomTag::new(0x28, 0x10), VR::US, 32_u16);
        obj.put_value(DicomTag::new(0x28, 0x11), VR::US, 64_u16);
        obj.put_value(DATA, VR::OB, before.clone());
        obj.write_to_file(path)?;
    }
    viewer.open_study_path(root.path())?;
    toggle(&mut viewer)?;
    let menu = Menu::AdvancedAnonymize;
    let tab = control_center(&viewer, None, WindowAction::OpenMenu(Menu::Anonymize));
    let more = control_center(&viewer, Some(Menu::Anonymize), WindowAction::OpenMenu(menu));
    let (x, y) = control_center(&viewer, Some(menu), WindowAction::OpenMenu(Menu::Anonymize));
    let button = MouseButton::Left;
    let key = |virtual_key| WindowEvent::KeyDown {
        virtual_key,
        repeated: false,
        modifiers: ModifierState::NONE,
    };
    for (x, y) in [tab, more, (x, y + 56)] {
        viewer.handle_events(&[
            WindowEvent::PointerDown { x, y, button },
            WindowEvent::PointerUp { x, y, button },
        ])?;
    }
    drop(arrange);
    for cancel in [true, false] {
        let act = tracing::info_span!("act", cancel).entered();
        let out = tempfile::tempdir()?;
        viewer.anonymize_to(
            out.path(),
            AnonymizationScope::Study,
            Deidentification::Basic,
        )?;
        for n in 1..=3 {
            let until = Instant::now() + Duration::from_secs(10);
            while viewer.mask_job.is_some()
                && Instant::now() < until
                && !viewer
                    .app
                    .status_message
                    .starts_with(&format!("Review frame {n} "))
            {
                viewer.handle_events(&[])?;
                std::thread::yield_now();
            }
            assert!(
                viewer.exported_copy.is_none()
                    && viewer.app.status_message.starts_with("Review frame "),
                "no review before export: {}",
                viewer.app.status_message
            );
            if cancel && n == 2 {
                viewer.handle_events(&[key(0x1b)])?;
                break;
            }
            if n == 1 {
                let x = i32::try_from(viewer.framebuffer.width() / 2)?;
                let y = i32::try_from(viewer.framebuffer.height() / 2)?;
                // Remove the proposed stamp on this frame, add one lower down.
                viewer.handle_events(&[
                    WindowEvent::PointerDown { x, y, button },
                    WindowEvent::PointerUp { x, y, button },
                    WindowEvent::PointerDown {
                        x: x - 15,
                        y: y + 5 + (x - 10).min(2 * y - 116) / 4,
                        button,
                    },
                    WindowEvent::PointerMove {
                        x: x + 15,
                        y: y + 5 + (x - 10).min(2 * y - 116) / 3,
                    },
                    WindowEvent::PointerUp {
                        x: x + 15,
                        y: y + 5 + (x - 10).min(2 * y - 116) / 3,
                        button,
                    },
                ])?;
            }
            viewer.handle_events(&[key(0x0d)])?;
        }
        wait_for_export(&mut viewer)?;
        drop(act);
        let _check = tracing::info_span!("assert").entered();
        if cancel {
            assert!(viewer.exported_copy.is_none());
            assert!(std::fs::read_dir(out.path())?.next().is_none());
        } else {
            for (n, path) in exported(out.path()).into_iter().enumerate() {
                let file = DicomFile::open(path)?;
                let pixels = file.element(DATA)?.to_bytes()?;
                assert_eq!(pixels[11 * 64 + 23], if n == 0 { 241 } else { 0 });
                assert_eq!(
                    pixels[25 * 64 + 32],
                    if n == 0 { 0 } else { before[25 * 64 + 32] }
                );
            }
        }
    }
    Ok(())
}

#[test]
fn local_ocr_keeps_measurement_and_masks_adjacent_name_and_birth_date() -> anyhow::Result<()> {
    use crate::dicom::identifiers::IdentifierMasks;
    use crate::presentation::native_session::layout::{draw_text, text_style};
    use metis_platform::{Color, Framebuffer};
    use ritk_io::format::dicom::anonymize::{
        anonymize_dicom_buffers_with_editor, AnonymizationProfile, AnonymizeOptions,
    };
    let _trace = crate::tests::trace();
    let arrange = tracing::info_span!("arrange").entered();
    let (_viewer, root) = session();
    let path = instances(root.path()).remove(0);
    let mut obj = DicomFile::open(&path)?;
    let mut image = Framebuffer::new(768, 384)?;
    image.clear(Color::rgb(24, 24, 24));
    for (y, line) in [
        (32, "EXAMPLE TEST"),
        (72, "DOB 01.12.1980"),
        (267, "LT RENAL  11.75 cm"),
    ] {
        draw_text(&mut image, 90, y, line, text_style(Color::WHITE, 32)?);
    }
    let source = image
        .pixels()
        .iter()
        .map(|p| p.to_le_bytes()[0])
        .collect::<Vec<_>>();
    obj.put_value(DicomTag::new(0x28, 0x10), VR::US, 384_u16);
    obj.put_value(DicomTag::new(0x28, 0x11), VR::US, 768_u16);
    obj.put_value(DicomTag::new(0x28, 0x301), VR::CS, "NO");
    obj.put_value(DATA, VR::OB, source.clone());
    obj.write_to_file(&path)?;
    let original = std::fs::read(&path)?;
    let options = AnonymizeOptions::with_fresh_salt(AnonymizationProfile::BasicReplaceUids)?;
    drop(arrange);
    let act = tracing::info_span!("act").entered();
    let (out, report) = anonymize_dicom_buffers_with_editor(
        vec![(&path, &original)],
        &options,
        &mut IdentifierMasks,
    )?;
    let output = root.path().join("copy.dcm");
    std::fs::write(&output, &out[0].1)?;
    let copy = DicomFile::open(output)?;
    let pixels = copy.element(DATA)?.to_bytes()?;
    drop(act);
    let _check = tracing::info_span!("assert").entered();
    assert_eq!(report.frames, 1);
    assert_eq!(pixels.len(), source.len());
    for band in [32..72, 72..112, 267..307] {
        assert!(source[band.start * 768..band.end * 768].contains(&255));
    }
    for (i, &value) in source.iter().enumerate() {
        if i / 768 >= 192 {
            assert_eq!(pixels[i], value, "measurement or background lost at {i}");
        } else if value != 24 {
            assert_eq!(pixels[i], 0, "identifier ink survived at {i}");
        }
    }
    assert_eq!(std::fs::read(path)?, original);
    Ok(())
}

#[test]
fn local_ocr_radiograph_preserves_ink_coverage_with_less_padding() -> anyhow::Result<()> {
    use crate::dicom::identifiers::IdentifierMasks;
    use crate::presentation::native_session::layout::{draw_text, text_style};
    use metis_platform::{Color, Framebuffer};
    use ritk_io::format::dicom::anonymize::{
        anonymize_dicom_buffers_with_editor, AnonymizationProfile, AnonymizeOptions,
    };
    let _trace = crate::tests::trace();
    let arrange = tracing::info_span!("arrange").entered();
    let (_viewer, root) = session();
    let path = instances(root.path()).remove(0);
    let mut file = DicomFile::open(&path)?;
    let mut image = Framebuffer::new(768, 384)?;
    image.clear(Color::BLACK);
    draw_text(
        &mut image,
        80,
        120,
        "DOB 01.12.1980",
        text_style(Color::WHITE, 48)?,
    );
    // Uniform opaque overprint on a nonconstant background. The ink map
    // comes from the renderer independently of either export.
    let ink = image
        .pixels()
        .iter()
        .map(|v| v.to_le_bytes()[0] >= 128)
        .collect::<Vec<_>>();
    let source = ink
        .iter()
        .enumerate()
        .map(|(i, &printed)| {
            if printed {
                255
            } else {
                32 + u8::try_from((i % 768) / 8).expect("ramp")
            }
        })
        .collect::<Vec<u8>>();
    file.put_value(DicomTag::new(0x28, 0x10), VR::US, 384_u16);
    file.put_value(DicomTag::new(0x28, 0x11), VR::US, 768_u16);
    file.put_value(DATA, VR::OB, source.clone());
    let options = AnonymizeOptions::with_fresh_salt(AnonymizationProfile::BasicReplaceUids)?;
    drop(arrange);
    let act = tracing::info_span!("act").entered();
    // MG follows the same OCR path with the original conservative padding.
    let mut export = |modality: &str, annotation: &str| -> anyhow::Result<Vec<u8>> {
        file.put_value(DicomTag::new(0x28, 0x301), VR::CS, annotation.to_owned());
        file.put_value(DicomTag::new(8, 0x60), VR::CS, modality.to_owned());
        file.write_to_file(&path)?;
        let bytes = std::fs::read(&path)?;
        let (out, report) = anonymize_dicom_buffers_with_editor(
            vec![(&path, &bytes)],
            &options,
            &mut IdentifierMasks,
        )?;
        assert_eq!(report.regions, 1);
        let output = root.path().join("masked.dcm");
        std::fs::write(&output, &out[0].1)?;
        let saved = DicomFile::open(output)?;
        Ok(saved.element(DATA)?.to_bytes()?.to_vec())
    };
    let padded = export("MG", "NO")?;
    let cr = export("CR", "NO")?;
    let dx = export("DX", "NO")?;
    let flagged = export("DX", "YES")?;
    drop(act);
    let _check = tracing::info_span!("assert").entered();
    assert_eq!(
        flagged, padded,
        "positive annotation must keep full margins"
    );
    assert_eq!(cr, dx);
    assert_eq!(dx.len(), source.len());
    assert_eq!(padded.len(), source.len());
    assert!(ink.iter().any(|&v| v));
    for (i, &marked) in ink.iter().enumerate() {
        if marked {
            assert_eq!(dx[i], 0, "identifier ink at {i}");
        }
        if dx[i] == 0 {
            assert_eq!(padded[i], 0, "mask expanded at {i}");
        } else {
            assert_eq!(dx[i], source[i]);
        }
    }
    assert!(
        dx.iter().zip(&padded).any(|(&d, &m)| d > 0 && m == 0),
        "no original background recovered"
    );
    Ok(())
}
