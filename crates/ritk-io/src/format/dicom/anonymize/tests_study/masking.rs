use super::super::{
    anonymize_dicom_buffers_with_text_masking, anonymize_dicom_selection_with_text_masking,
};
use super::workflow::workflow_trace;
use super::*;
use std::ops::ControlFlow;
const PIXELS: DicomTag = DicomTag::new(0x7fe0, 0x10);
const FLAG: DicomTag = DicomTag::new(0x28, 0x301);
const WIDTH: usize = 47;
const HEIGHT: usize = 23;
const AREA: usize = WIDTH * HEIGHT;

// A 3x5 raster "102" ends at the right edge on the final frame.
fn ink(i: usize) -> bool {
    let (x, y) = (i % WIDTH, i / WIDTH);
    x >= WIDTH - 11
        && y < 5
        && [
            ".#..###.###",
            "##..#.#...#",
            ".#..#.#.###",
            ".#..#.#.#..",
            "###.###.###",
        ][y]
            .as_bytes()[x - (WIDTH - 11)]
            == b'#'
}

fn image(id: &str, signed: bool, mono_one: bool) -> anyhow::Result<DicomFile> {
    let mut file =
        instance("1.2.3.10", id, CT_IMAGE_STORAGE).map_err(|e| anyhow::anyhow!(e.to_string()))?;
    for (element, value) in [
        (0x10, HEIGHT as u16),
        (0x11, WIDTH as u16),
        (0x100, 16),
        (0x101, 12),
        (0x102, 11),
        (0x103, u16::from(signed)),
    ] {
        file.put_value(DicomTag::new(0x28, element), VR::US, value);
    }
    file.put_value(
        DicomTag::new(0x28, 4),
        VR::CS,
        if mono_one {
            "MONOCHROME1"
        } else {
            "MONOCHROME2"
        },
    );
    file.put_value(DicomTag::new(0x28, 8), VR::IS, "2");
    let data: Vec<_> = (0..2 * AREA)
        .flat_map(|i| {
            let sample: i16 = if i >= AREA && ink(i - AREA) {
                if mono_one {
                    if signed {
                        -1800
                    } else {
                        0
                    }
                } else {
                    2000
                }
            } else {
                517
            };
            sample.to_le_bytes()
        })
        .collect();
    file.put_value(PIXELS, VR::OW, data);
    Ok(file)
}

fn bytes(file: &DicomFile) -> anyhow::Result<Vec<u8>> {
    let mut data = Vec::new();
    file.write_all(&mut data)?;
    Ok(data)
}

#[test]
fn masking_respects_endpoints_frames_and_delivery_paths() -> TestResult {
    let _trace = workflow_trace();
    for (signed, mono_one, black) in [
        (true, false, -2048_i16),
        (true, true, 2047),
        (false, false, 0),
        (false, true, 4095),
    ] {
        let arrange = tracing::info_span!("arrange").entered();
        let root = tempfile::tempdir()?;
        let out = tempfile::tempdir()?;
        let path = root.path().join("one");
        let file = image("1.2.3.10.1", signed, mono_one)?;
        let input = bytes(&file)?;
        std::fs::write(&path, &input)?;
        drop(arrange);
        let act = tracing::info_span!("act").entered();
        let mut progress = Vec::new();
        let (written, disk) = anonymize_dicom_selection_with_text_masking(
            root.path(),
            &[&path],
            out.path(),
            &options(),
            |s| {
                progress.push(s);
                ControlFlow::Continue(())
            },
        )?;
        let (copies, web) =
            anonymize_dicom_buffers_with_text_masking(vec![(&path, &input)], &options())?;
        drop(act);
        let _check = tracing::info_span!("assert").entered();
        assert_eq!(written.instances_written, 1);
        assert_eq!(disk, web);
        assert_eq!((web.frames, web.regions), (2, 1));
        assert_eq!(progress.last(), Some(&disk));
        assert_eq!(std::fs::read(&path)?, input);
        let target = out.path().join("000001.dcm");
        assert_eq!(std::fs::read(&target)?, copies[0].1);
        let exported = DicomFile::open(target)?;
        assert!(exported.get(FLAG).is_none());
        let data = exported.element(PIXELS)?.to_bytes()?;
        assert_eq!(data.len(), 4 * AREA);
        for (i, p) in data.chunks_exact(2).enumerate() {
            let value = i16::from_le_bytes([p[0], p[1]]);
            if i >= AREA && ink(i - AREA) {
                assert_eq!(value, black);
            } else if i < AREA || i % WIDTH < WIDTH - 13 || (i % AREA) / WIDTH >= 7 {
                assert_eq!(value, 517);
            }
        }
    }
    Ok(())
}

#[test]
fn masking_aborts_both_paths_and_rolls_back_earlier_files() -> TestResult {
    let _trace = workflow_trace();
    let arrange = tracing::info_span!("arrange").entered();
    let root = tempfile::tempdir()?;
    let out = tempfile::tempdir()?;
    let a = root.path().join("a");
    let b = root.path().join("b");
    let first = bytes(&image("1.2.3.10.1", false, false)?)?;
    std::fs::write(&a, &first)?;
    let mut last = image("1.2.3.10.2", false, false)?;
    last.put_value(DicomTag::new(0x28, 8), VR::IS, "3");
    let second = bytes(&last)?;
    std::fs::write(&b, &second)?;
    drop(arrange);
    let act = tracing::info_span!("act").entered();
    let mut scanned = 0;
    let file = anonymize_dicom_selection_with_text_masking(
        root.path(),
        &[&a, &b],
        out.path(),
        &options(),
        |s| {
            scanned = s.frames;
            ControlFlow::Continue(())
        },
    );
    let memory =
        anonymize_dicom_buffers_with_text_masking(vec![(&a, &first), (&b, &second)], &options());
    let cancel = anonymize_dicom_selection_with_text_masking(
        root.path(),
        &[&a],
        out.path(),
        &options(),
        |_| ControlFlow::Break(()),
    );
    drop(act);
    let _check = tracing::info_span!("assert").entered();
    assert_eq!(scanned, 2);
    assert!(file.is_err() && memory.is_err() && cancel.is_err());
    assert!(listing(out.path())?.is_empty());
    Ok(())
}

#[test]
fn masking_rgb_keeps_channel_layout_and_one_final_pad() -> TestResult {
    let _trace = workflow_trace();
    for planar in [0_u16, 1] {
        let arrange = tracing::info_span!("arrange").entered();
        let mut obj = image("1.2.3.10.4", false, false)?;
        for (element, value) in [(2, 3_u16), (6, planar), (0x100, 8), (0x101, 8), (0x102, 7)] {
            obj.put_value(DicomTag::new(0x28, element), VR::US, value);
        }
        obj.put_value(DicomTag::new(0x28, 4), VR::CS, "RGB");
        obj.put_value(DicomTag::new(0x28, 8), VR::IS, "3");
        // Identical channel sums. A grayscale sum would lose the lettering.
        let mut original = Vec::new();
        let mut expected = Vec::new();
        for frame in 0..3 {
            for n in 0..3 * AREA {
                let (i, c) = if planar == 0 {
                    (n / 3, n % 3)
                } else {
                    (n % AREA, n / AREA)
                };
                let label = frame == 1 && ink(i);
                let inside = frame == 1 && i / WIDTH < 7 && i % WIDTH >= WIDTH - 13;
                let value = if label {
                    [218, 12, 24][c]
                } else {
                    [12, 24, 218][c]
                };
                original.push(value);
                expected.push(if inside { 0 } else { value });
            }
        }
        original.push(0);
        expected.push(0);
        obj.put_value(PIXELS, VR::OB, original);
        let input = bytes(&obj)?;
        drop(arrange);
        let act = tracing::info_span!("act").entered();
        let (mut copies, report) = anonymize_dicom_buffers_with_text_masking(
            vec![(Path::new("rgb"), &input)],
            &options(),
        )?;
        let file = DicomFile::parse(copies.remove(0).1.into(), &ritk_dicom::ParseBudget::DEFAULT)?;
        drop(act);
        let _check = tracing::info_span!("assert").entered();
        assert_eq!((report.frames, report.regions), (3, 1));
        assert_eq!(file.element(PIXELS)?.to_bytes()?.as_ref(), expected);
    }
    Ok(())
}

#[test]
fn masking_respects_burned_annotation_and_clearing_policies() -> TestResult {
    let _trace = workflow_trace();
    let arrange = tracing::info_span!("arrange").entered();
    let mut obj = image("1.2.3.10.8", false, false)?;
    let basic = options();
    let strict = AnonymizeOptions {
        profile: AnonymizationProfile::Enhanced,
        ..options()
    };
    let clear = AnonymizeOptions {
        clean_pixel_data: super::super::CleaningPolicy::Clean,
        ..options()
    };
    let export = |data: &[u8], config: &AnonymizeOptions| {
        anonymize_dicom_buffers_with_text_masking(vec![(Path::new("one"), data)], config)
    };
    obj.put_value(FLAG, VR::CS, "YES");
    let flagged = bytes(&obj)?;
    obj.put_value(PIXELS, VR::OW, vec![23_u8; 4 * AREA]);
    let missed = bytes(&obj)?;
    obj.put_value(FLAG, VR::CS, "UNKNOWN");
    let ambiguous = bytes(&obj)?;
    obj.remove_element(FLAG);
    let clean = bytes(&obj)?;
    drop(arrange);
    let act = tracing::info_span!("act").entered();
    let (mut copies, report) = export(&flagged, &basic)?;
    let copy = DicomFile::parse(copies.remove(0).1.into(), &ritk_dicom::ParseBudget::DEFAULT)?;
    let results = [
        export(&flagged, &strict),
        export(&missed, &basic),
        export(&ambiguous, &basic),
        export(&clean, &clear),
    ];
    let (_, negative) = export(&clean, &strict)?;
    drop(act);
    let _check = tracing::info_span!("assert").entered();
    assert_eq!(report.regions, 1);
    assert_eq!(copy.element(FLAG)?.to_str()?.trim(), "YES");
    assert!(results.iter().all(Result::is_err));
    assert_eq!((negative.frames, negative.regions), (2, 0));
    Ok(())
}

#[test]
fn masking_rejects_unscannable_sources_instead_of_copying_pixels() -> TestResult {
    use ritk_dicom::dataset::PixelFragments;
    let _trace = workflow_trace();
    let arrange = tracing::info_span!("arrange").entered();
    let mut compressed = image("1.2.3.10.9", false, false)?;
    compressed.update_meta(|meta| meta.transfer_syntax = "1.2.840.10008.1.2.5".into());
    compressed.put(DataElement::new(
        PIXELS,
        VR::OB,
        PixelFragments::from_fragments([vec![1, 2]]),
    ));
    let mut unsupported = image("1.2.3.10.10", false, false)?;
    unsupported.put_value(DicomTag::new(0x28, 4), VR::CS, "PALETTE COLOR");
    let mut floats = image("1.2.3.10.11", false, false)?;
    floats.remove_element(PIXELS);
    floats.put_value(DicomTag::new(0x7fe0, 8), VR::OF, vec![1_u8; 8 * AREA]);
    floats.put_value(DicomTag::new(0x28, 0x100), VR::US, 32_u16);
    for tag in [0x101, 0x102, 0x103] {
        floats.remove_element(DicomTag::new(0x28, tag));
    }
    let cases = [bytes(&compressed)?, bytes(&unsupported)?, bytes(&floats)?];
    drop(arrange);
    let results = tracing::info_span!("act").in_scope(|| {
        cases.each_ref().map(|data| {
            anonymize_dicom_buffers_with_text_masking(vec![(Path::new("study"), data)], &options())
        })
    });
    let _check = tracing::info_span!("assert").entered();
    for result in results {
        let error = result.expect_err("unsupported image must abort the selection");
        assert!(
            matches!(
                error.downcast_ref::<StudyAnonymizeError>(),
                Some(StudyAnonymizeError::TextMasking)
            ),
            "{error:#}"
        );
    }
    Ok(())
}

#[test]
fn masking_all_translations_and_polarities_match_the_clipped_rectangle() -> TestResult {
    let _trace = workflow_trace();
    let arrange = tracing::info_span!("arrange").entered();
    let mut obj = image("1.2.3.10.12", false, false)?;
    let origins: Vec<_> = (0..=HEIGHT - 5)
        .flat_map(|y| (0..=WIDTH - 11).map(move |x| (x, y)))
        .collect();
    let mut pixels = Vec::new();
    let mut expected = Vec::new();
    // Pack every translation into a real multi-frame object. An independent
    // rectangle oracle checks all four clips, both polarities and every cell.
    for (ink_value, bg) in [(4095_u16, 512_u16), (0, 3583)] {
        for &(x, y) in &origins {
            for i in 0..AREA {
                let (u, v) = (i % WIDTH, i / WIDTH);
                let foreground = (x..x + 11).contains(&u)
                    && (y..y + 5).contains(&v)
                    && ink((v - y) * WIDTH + WIDTH - 11 + u - x);
                let inside = u + 2 >= x && u < x + 13 && v + 2 >= y && v < y + 7;
                pixels.extend_from_slice(&if foreground { ink_value } else { bg }.to_le_bytes());
                expected.extend_from_slice(&if inside { 0 } else { bg }.to_le_bytes());
            }
        }
    }
    let frames = origins.len() * 2;
    obj.put_value(DicomTag::new(0x28, 8), VR::IS, frames.to_string());
    obj.put_value(PIXELS, VR::OW, pixels);
    let data = bytes(&obj)?;
    drop(arrange);
    let act = tracing::info_span!("act").entered();
    let (mut copies, report) = anonymize_dicom_buffers_with_text_masking(
        vec![(Path::new("translations"), &data)],
        &options(),
    )?;
    let file = DicomFile::parse(copies.remove(0).1.into(), &ritk_dicom::ParseBudget::DEFAULT)?;
    drop(act);
    let _check = tracing::info_span!("assert").entered();
    assert_eq!((report.frames, report.regions), (frames, frames));
    let actual = file.element(PIXELS)?.to_bytes()?;
    assert_eq!(actual.len(), expected.len());
    assert_eq!(actual.iter().zip(&expected).position(|(a, b)| a != b), None);
    Ok(())
}

#[test]
fn masking_rejects_invalid_approved_bounds_before_delivery() -> TestResult {
    use super::super::{
        anonymize_dicom_buffers_with_editor, anonymize_dicom_selection_with_editor, MaskFrame,
        MaskRect, TextMaskEditor,
    };
    struct Approval(MaskRect);
    impl TextMaskEditor for Approval {
        fn select(
            &mut self,
            frame: MaskFrame<'_>,
            mut proposals: Vec<MaskRect>,
        ) -> anyhow::Result<ControlFlow<(), Vec<MaskRect>>> {
            if frame.index == 3 {
                proposals.push(self.0);
            }
            Ok(ControlFlow::Continue(proposals))
        }
    }
    let _trace = workflow_trace();
    let arrange = tracing::info_span!("arrange").entered();
    let root = tempfile::tempdir()?;
    let out = tempfile::tempdir()?;
    let (a, b) = (root.path().join("a"), root.path().join("b"));
    let first = bytes(&image("1.2.3.10.1", false, false)?)?;
    let last = bytes(&image("1.2.3.10.2", true, true)?)?;
    std::fs::write(&a, &first)?;
    std::fs::write(&b, &last)?;
    let edge = MaskRect {
        left: WIDTH - 1,
        right: WIDTH,
        top: HEIGHT - 1,
        bottom: HEIGHT,
    };
    drop(arrange);
    for invalid in [
        MaskRect {
            left: WIDTH,
            ..edge
        },
        MaskRect { bottom: 0, ..edge },
        MaskRect {
            right: WIDTH + 1,
            ..edge
        },
        MaskRect {
            bottom: usize::MAX,
            ..edge
        },
    ] {
        let act = tracing::info_span!("act", ?invalid).entered();
        let disk = anonymize_dicom_selection_with_editor(
            root.path(),
            &[&a, &b],
            out.path(),
            &options(),
            |_| ControlFlow::Continue(()),
            &mut Approval(invalid),
        );
        let buffer = anonymize_dicom_buffers_with_editor(
            vec![(&a, &first), (&b, &last)],
            &options(),
            &mut Approval(invalid),
        );
        drop(act);
        let _check = tracing::info_span!("assert").entered();
        assert!(matches!(disk, Err(StudyAnonymizeError::TextMasking)));
        assert!(matches!(
            buffer
                .expect_err("invalid reviewed bounds must reject the entire selection")
                .downcast_ref::<StudyAnonymizeError>(),
            Some(StudyAnonymizeError::TextMasking)
        ));
        assert!(listing(out.path())?.is_empty());
    }
    Ok(())
}
