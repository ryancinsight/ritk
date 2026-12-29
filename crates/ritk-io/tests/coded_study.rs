//! Public export contract using the redistributable MRI-DIR CT phantom.
use anyhow::Result;
use ritk_dicom::dataset::{DicomFile, DicomTag as Tag, VR};
use ritk_io::format::dicom::anonymize::{CodedExportError, CodedStudyProfile};
use std::path::Path;

fn trace() -> tracing::subscriber::DefaultGuard {
    tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .with_test_writer()
            .finish(),
    )
}

fn phantom(index: usize) -> Result<DicomFile> {
    DicomFile::open(Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(
        "../../test_data/3_head_ct_mridir/DICOM/{index:08}.dcm"
    )))
}

fn encode(file: &DicomFile) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    file.write_all(&mut bytes)?;
    Ok(bytes)
}

#[test]
fn code_requires_exact_ascii_format() {
    let _trace = trace();
    let cases = tracing::info_span!("arrange").in_scope(|| {
        [
            "",
            "S2-00-00",
            "S2-99-9990",
            "S2-12-123 ",
            "S2-９9-017",
            "s2-99-017",
            "S2-1X-007",
            "S2-11/008",
            "S2-99-017\\A",
            "LOCAL-MRN",
        ]
    });
    for code in cases {
        let result = tracing::info_span!("act").in_scope(|| CodedStudyProfile::new(code));
        tracing::info_span!("assert").in_scope(|| assert_eq!(result, Err(CodedExportError::Code)));
    }
}

#[test]
fn missing_identity_and_type_two_fields_are_populated_for_each_series() -> Result<()> {
    let _trace = trace();
    let arrange = tracing::info_span!("arrange").entered();
    let profile = CodedStudyProfile::new("S2-99-017")?;
    let mut a = phantom(1)?;
    let mut b = phantom(2)?;
    let series = Tag::new(0x0020, 0x000e);
    b.put_value(series, VR::UI, "2.25.719");
    for object in [&mut a, &mut b] {
        for tag in [
            Tag::new(0x0010, 0x0010),
            Tag::new(0x0010, 0x0020),
            Tag::new(0x0010, 0x0030),
            Tag::new(0x0010, 0x0040),
            Tag::new(0x0008, 0x0090),
            Tag::new(0x0008, 0x0050),
            Tag::new(0x0020, 0x0010),
        ] {
            object.remove_element(tag);
        }
        object.put_value(Tag::new(0x0010, 0x0021), VR::LO, "Test Site");
        object.put_value(Tag::new(0x0008, 0x1048), VR::PN, "Synthetic^Person");
    }
    let source = tempfile::tempdir()?;
    let output = tempfile::tempdir()?;
    let paths = [source.path().join("a"), source.path().join("b")];
    a.write_to_file(&paths[0])?;
    b.write_to_file(&paths[1])?;
    drop(arrange);
    let act = tracing::info_span!("act").entered();
    let report = profile
        .export_selection(source.path(), &[&paths[1], &paths[0]], output.path())?
        .output;
    let first = DicomFile::open(output.path().join("000001.dcm"))?;
    let second = DicomFile::open(output.path().join("000002.dcm"))?;
    drop(act);
    let _check = tracing::info_span!("assert").entered();
    assert_eq!(report.instances_written, 2);
    assert_eq!(
        first.get(Tag::new(0x0020, 0x000d)),
        second.get(Tag::new(0x0020, 0x000d))
    );
    assert_ne!(first.get(series), second.get(series));
    for (before, after) in [(&a, &first), (&b, &second)] {
        for tag in [Tag::new(0x0010, 0x0010), Tag::new(0x0010, 0x0020)] {
            assert_eq!(after.element(tag)?.to_str()?, "S2-99-017");
        }
        for tag in [
            Tag::new(0x0010, 0x0030),
            Tag::new(0x0010, 0x0040),
            Tag::new(0x0008, 0x0090),
            Tag::new(0x0008, 0x0050),
            Tag::new(0x0020, 0x0010),
        ] {
            assert!(after.element(tag)?.to_bytes()?.is_empty());
        }
        for tag in [Tag::new(0x0010, 0x0021), Tag::new(0x0008, 0x1048)] {
            assert!(after.get(tag).is_none());
        }
        for tag in [
            Tag::new(0x0008, 0x0020),
            Tag::new(0x0008, 0x0030),
            Tag::new(0x7fe0, 0x0010),
        ] {
            assert_eq!(before.element(tag)?.value(), after.element(tag)?.value());
        }
    }
    Ok(())
}

#[test]
fn invalid_second_image_cannot_deliver_a_partial_study_or_source_diagnostics() -> Result<()> {
    let _trace = trace();
    let arrange = tracing::info_span!("arrange").entered();
    let profile = CodedStudyProfile::new("S2-99-017")?;
    let original = encode(&phantom(1)?)?;
    let source = tempfile::tempdir()?;
    let output = tempfile::tempdir()?;
    let a = source.path().join("a-LOCAL-ONLY");
    let b = source.path().join("b-LOCAL-ONLY");
    std::fs::write(&a, &original)?;
    drop(arrange);
    for (tag, vr, value) in [
        (Tag::new(0x0008, 0x0020), VR::DA, "20230229"),
        (Tag::new(0x0008, 0x0030), VR::TM, "250000"),
        (Tag::new(0x0008, 0x0030), VR::TM, ""),
        (Tag::new(0x0008, 0x0005), VR::CS, ""),
        (Tag::new(0x0028, 0x0301), VR::CS, "YES"),
        (Tag::new(0x0028, 0x2110), VR::CS, "01"),
        (Tag::new(0x0010, 0x0020), VR::LO, "LOCAL-ONLY"),
        (Tag::new(0x0020, 0x000d), VR::UI, "2.25.45"),
        (Tag::new(0x0028, 0x0030), VR::DS, ""),
        (Tag::new(0x0028, 0x1053), VR::DS, "0"),
        (Tag::new(0x0008, 0x0018), VR::UI, "2.25.92"),
    ] {
        let mut bad = phantom(2)?;
        bad.put_value(tag, vr, value);
        let payload = encode(&bad)?;
        std::fs::write(&b, &payload)?;
        let act = tracing::info_span!("act", ?tag).entered();
        let error = profile
            .export_selection(source.path(), &[&a, &b], output.path())
            .expect_err("invalid instance must stop export");
        let web = profile.export_buffers(vec![(&a, &original), (&b, &payload)]);
        drop(act);
        let _check = tracing::info_span!("assert").entered();
        assert!(!format!("{error:?} {error}").contains("LOCAL-ONLY"));
        assert_eq!(
            web.expect_err("the buffer path must also reject the instance"),
            error
        );
        assert!(std::fs::read_dir(output.path())?.next().is_none());
        assert_eq!(std::fs::read(&a)?, original);
    }
    Ok(())
}

#[test]
fn five_receiver_syntaxes_keep_payload_and_reject_mislabeled_or_lossy_frames() -> Result<()> {
    use ritk_codecs::{
        encode_grayscale_jpeg_ls, encode_rle_lossless_frame,
        jpeg::{encode_grayscale_jpeg_lossless, JpegLosslessPrediction},
    };
    use ritk_dicom::dataset::{DataElement, PixelFragments, PrimitiveValue};
    let _trace = trace();
    let arrange = tracing::info_span!("arrange").entered();
    let profile = CodedStudyProfile::new("S2-99-021")?;
    let mut file = phantom(1)?;
    let samples = [
        0u16, 1, 1023, 4095, 4095, 151, 44, 81, 13, 511, 512, 1024, 2048, 2047, 255, 256,
    ];
    let raw = samples
        .iter()
        .flat_map(|s| s.to_le_bytes())
        .collect::<Vec<_>>();
    for (element, n) in [
        (0x10, 4u16),
        (0x11, 4),
        (0x101, 12),
        (0x102, 11),
        (0x103, 0),
    ] {
        file.put_value(Tag::new(0x28, element), VR::US, PrimitiveValue::from(n));
    }
    let pixels = Tag::new(0x7fe0, 0x0010);
    file.put_value(pixels, VR::OW, raw.clone());
    let modes = [
        ("1.2.840.10008.1.2", None),
        ("1.2.840.10008.1.2.1", None),
        (
            "1.2.840.10008.1.2.5",
            Some(encode_rle_lossless_frame(&raw, 2, 4)?),
        ),
        (
            "1.2.840.10008.1.2.4.70",
            Some(encode_grayscale_jpeg_lossless(
                &samples,
                4,
                4,
                12,
                JpegLosslessPrediction::Left,
            )?),
        ),
        (
            "1.2.840.10008.1.2.4.80",
            Some(encode_grayscale_jpeg_ls(&samples, 4, 4, 12, 0)?),
        ),
    ];
    drop(arrange);
    for (syntax, encoded) in modes {
        let act = tracing::info_span!("act", syntax).entered();
        file.update_meta(|meta| meta.transfer_syntax = syntax.into());
        if let Some(bytes) = encoded {
            file.put(DataElement::new(
                pixels,
                VR::OB,
                PixelFragments::from_fragments([bytes]),
            ));
        }
        let data = encode(&file)?;
        let result = profile.export_buffers_report(vec![(Path::new("frame"), &data)])?;
        assert_eq!(result.converted, 0);
        let output = result.export.output;
        drop(act);
        let _check = tracing::info_span!("assert").entered();
        let parse =
            |bytes: Vec<u8>| DicomFile::parse(bytes.into(), &ritk_dicom::ParseBudget::DEFAULT);
        let copy = parse(output[0].1.clone())?;
        assert_eq!(copy.meta().transfer_syntax(), syntax);
        assert_eq!(copy.element(pixels)?, parse(data)?.element(pixels)?);
    }
    for suffix in [50, 51, 57, 81, 90, 91, 92, 93] {
        let act = tracing::info_span!("act", suffix).entered();
        // Edit only the equal-length transfer syntax field. The writer
        // itself rejects unknown JPEG 2000 variants before we can test import.
        let mut data = encode(&file)?;
        let original = b"1.2.840.10008.1.2.4.80";
        let offset = data
            .windows(original.len())
            .position(|v| v == original)
            .expect("encoded UID");
        data[offset..offset + original.len()]
            .copy_from_slice(format!("1.2.840.10008.1.2.4.{suffix}").as_bytes());
        let result = profile.export_buffers(vec![(Path::new("frame"), &data)]);
        drop(act);
        let _check = tracing::info_span!("assert").entered();
        use ritk_io::format::dicom::anonymize::CodedExportError;
        let expected = if matches!(suffix, 92 | 93) {
            CodedExportError::Verification
        } else {
            CodedExportError::Syntax
        };
        assert_eq!(result.err(), Some(expected));
    }
    Ok(())
}

#[path = "coded_study/age.rs"]
mod age;

#[path = "coded_study/modality.rs"]
mod modality;

#[path = "coded_study/workspace.rs"]
mod workspace;

#[path = "coded_study/clock.rs"]
mod clock;

#[test]
fn masking_coded_ct_checks_original_study_and_reads_back_modified_pixels() -> Result<()> {
    use ritk_io::format::dicom::anonymize::CodedExportError;
    use std::ops::ControlFlow;
    let _trace = trace();
    let arrange = tracing::info_span!("arrange").entered();
    let profile = CodedStudyProfile::new("S2-99-017")?;
    let mut source = phantom(1)?;
    let pixels = Tag::new(0x7fe0, 0x10);
    let flag = Tag::new(0x28, 0x301);
    source.put_value(flag, VR::CS, "NO");
    let mut data = source.element(pixels)?.to_bytes()?.into_owned();
    // Signed CT. Write one "PAT" into the air margin. The detector pads by
    // ceil(height / 4) on each side, so the independent oracle spans 21 x 11.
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
        for (x, _) in row.bytes().enumerate().filter(|(_, v)| *v == b'#') {
            let i = 2 * ((y + 6) * 512 + x + 8);
            data[i..i + 2].copy_from_slice(&2500_i16.to_le_bytes());
        }
    }
    source.put_value(pixels, VR::OW, data.clone());
    let input = tempfile::tempdir()?;
    let output = tempfile::tempdir()?;
    let path = input.path().join("ct.dcm");
    let original = encode(&source)?;
    std::fs::write(&path, &original)?;
    let mut expected = data.clone();
    for y in 4..15 {
        for x in 6..27 {
            let i = 2 * (y * 512 + x);
            expected[i..i + 2].copy_from_slice(&i16::MIN.to_le_bytes());
        }
    }
    drop(arrange);
    let act = tracing::info_span!("act").entered();
    let plain = profile.export_buffers(vec![(&path, &original)])?;
    let (disk, counts) = profile.export_selection_with_text_masking(
        input.path(),
        &[&path],
        output.path(),
        |_| ControlFlow::Continue(()),
    )?;
    let (memory, other) = profile.export_buffers_with_text_masking(vec![(&path, &original)])?;
    let copy = DicomFile::open(output.path().join("000001.dcm"))?;
    let parse = |b: &[u8]| DicomFile::parse(b.to_vec().into(), &ritk_dicom::ParseBudget::DEFAULT);
    let buffer = parse(&memory.output[0].1)?;
    source.put_value(flag, VR::CS, "YES");
    let blocked = profile.export_buffers_with_text_masking(vec![(&path, &encode(&source)?)]);
    let retry = tempfile::tempdir()?;
    let cancelled =
        profile.export_selection_with_text_masking(input.path(), &[&path], retry.path(), |_| {
            ControlFlow::Break(())
        });
    drop(act);
    let _check = tracing::info_span!("assert").entered();
    assert_eq!((counts.frames, counts.regions), (1, 1));
    assert_eq!(counts, other);
    assert_eq!(disk.clock, plain.clock);
    assert_eq!(disk.clock, memory.clock);
    assert_eq!(disk.output.instances_written, 1);
    assert!(parse(&plain.output[0].1)?.element(pixels)?.to_bytes()? == data);
    for file in [copy, buffer] {
        assert_eq!(file.element(Tag::new(0x10, 0x20))?.to_str()?, "S2-99-017");
        assert!(file.element(pixels)?.to_bytes()? == expected);
    }
    assert!(matches!(blocked, Err(CodedExportError::Annotation)));
    assert!(matches!(cancelled, Err(CodedExportError::Cancelled)));
    assert_eq!(std::fs::read_dir(retry.path())?.count(), 0);
    assert!(std::fs::read(&path)? == original);
    Ok(())
}

#[path = "coded_study/transcode.rs"]
mod transcode;
