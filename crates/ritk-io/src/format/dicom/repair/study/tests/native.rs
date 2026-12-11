//! Repaired copies containing both Part 10 and headerless native instances.

use super::*;
use crate::format::dicom::repair::{
    repair_dicom_study_with_input, NativeRecoveryError, StudyRepairInput,
};
use ritk_dicom::{tags, TransferSyntaxKind};

const PIXELS: DicomTag = DicomTag::new(0x7fe0, 0x0010);
const POSITION: DicomTag = DicomTag::new(0x0020, 0x0032);

fn bare_file(path: &Path, syntax: &TransferSyntaxKind, sop: Option<&str>) -> TestResult {
    let mut dataset = Dataset::new();
    dataset.put_value(SOP_CLASS_UID, VR::UI, CT_IMAGE_STORAGE);
    if let Some(sop) = sop {
        dataset.put_value(SOP_INSTANCE_UID, VR::UI, sop);
    }
    dataset.put_value(STUDY_UID, VR::UI, "2.25.100");
    dataset.put_value(SERIES_UID, VR::UI, "2.25.200");
    dataset.put_value(STUDY_TIME, VR::TM, "1:2:3.5");
    dataset.put_value(POSITION, VR::DS, "1\\2\\3.5");
    dataset.put_value(DicomTag::new(0x0028, 0x0030), VR::DS, "0.5\\0.75");
    for (tag, value) in [
        (tags::ROWS, 1_u16),
        (tags::COLUMNS, 2),
        (tags::SAMPLES_PER_PIXEL, 1),
        (tags::BITS_ALLOCATED, 16),
        (tags::BITS_STORED, 16),
        (DicomTag::new(0x0028, 0x0102), 15),
        (tags::PIXEL_REPRESENTATION, 1),
    ] {
        dataset.put_value(tag, VR::US, value);
    }
    dataset.put(DataElement::new(
        PIXELS,
        VR::OW,
        PrimitiveValue::U16(vec![u16::from_ne_bytes((-5_i16).to_ne_bytes()), 257].into()),
    ));
    let file = dataset.with_meta(
        FileMetaBuilder::new()
            .media_storage_sop_class_uid(CT_IMAGE_STORAGE)
            .media_storage_sop_instance_uid("2.25.999")
            .transfer_syntax(syntax.uid()),
    )?;
    let mut wire = Vec::new();
    file.write_dataset(&mut wire, syntax)?;
    std::fs::write(path, wire)?;
    Ok(())
}

#[test]
fn study_recovery_preserves_mixed_sources_and_wraps_all_native_encodings() -> TestResult {
    let root = tempfile::tempdir()?;
    let input = root.path().join("study");
    let output = root.path().join("copy");
    std::fs::create_dir(&input)?;
    let framed = input.join("framed.dcm");
    write(
        &framed,
        (CT_IMAGE_STORAGE, "2.25.1"),
        &[
            (SOP_CLASS_UID, VR::UI, CT_IMAGE_STORAGE),
            (SOP_INSTANCE_UID, VR::UI, "2.25.1"),
            (STUDY_TIME, VR::TM, "102030"),
        ],
    )?;
    std::fs::write(input.join("empty.txt"), b"")?;
    std::fs::write(input.join("notes.txt"), b"not DICOM")?;

    let cases = [
        (
            "native-implicit",
            TransferSyntaxKind::ImplicitVrLittleEndian,
            "2.25.2",
        ),
        (
            "native-explicit.dcm",
            TransferSyntaxKind::ExplicitVrLittleEndian,
            "2.25.3",
        ),
        (
            "native-big.DICOM",
            TransferSyntaxKind::ExplicitVrBigEndian,
            "2.25.04",
        ),
    ];
    let mut originals = vec![(framed.clone(), std::fs::read(&framed)?)];
    for (name, syntax, uid) in &cases {
        let path = input.join(name);
        bare_file(&path, syntax, Some(uid))?;
        originals.push((path.clone(), std::fs::read(path)?));
    }

    // The legacy default stays strict.
    let strict = repair_dicom_study(&input, root.path().join("strict"))?;
    assert_eq!(strict.instances_written, 1);
    assert_eq!(strict.native_headers_recovered, 0);
    assert_eq!(strict.non_dicom_skipped, 5);

    let report =
        repair_dicom_study_with_input(&input, &output, StudyRepairInput::RecoverNative, |_, _| {})?;
    assert_eq!(report.instances_written, 4);
    assert_eq!(report.instances_repaired, 3);
    assert_eq!(report.native_headers_recovered, 3);
    assert_eq!(report.values.times, 3);
    assert_eq!(report.values.uids, 1);
    assert_eq!(report.file_meta_uids_aligned, 0);
    assert_eq!(report.non_dicom_skipped, 2);
    assert!(!report.unresolved.has_unresolved());

    for (path, bytes) in originals {
        assert_eq!(std::fs::read(path)?, bytes);
    }
    for (name, syntax, uid) in cases {
        let target = output.join(name);
        assert_eq!(&std::fs::read(&target)?[128..132], b"DICM");
        let file = ritk_dicom::dataset::DicomFile::open(target)?;
        let expected_uid = if uid == "2.25.04" { "2.25.4" } else { uid };
        assert_eq!(file.meta().transfer_syntax(), syntax.uid());
        assert_eq!(file.meta().media_storage_sop_instance_uid(), expected_uid);
        assert_eq!(file.element(STUDY_TIME)?.to_str()?, "010203.5");
        assert_eq!(
            file.element(POSITION)?.to_numbers::<f64>()?,
            [1.0, 2.0, 3.5]
        );
        assert_eq!(
            file.element(PIXELS)?.to_bytes()?.as_ref(),
            &[0xfb, 0xff, 1, 1]
        );
    }
    Ok(())
}

#[test]
fn unrecoverable_native_instances_roll_back_and_name_the_relative_source() -> TestResult {
    let root = tempfile::tempdir()?;
    let input = root.path().join("study");
    let output = root.path().join("copy");
    std::fs::create_dir(&input)?;
    let syntax = TransferSyntaxKind::ExplicitVrLittleEndian;
    bare_file(&input.join("a.dcm"), &syntax, Some("2.25.1"))?;
    // Recognizable study/series identity with a missing SOP instance UID.
    let bad = input.join("z.raw");
    bare_file(&bad, &syntax, None)?;
    let original = std::fs::read(&bad)?;

    let error =
        repair_dicom_study_with_input(&input, &output, StudyRepairInput::RecoverNative, |_, _| {})
            .expect_err("do not publish an incomplete repaired study");
    assert!(matches!(
        error,
        StudyRepairError::NativeRecovery {
            relative_path,
            source: NativeRecoveryError::MissingIdentity(tag),
        } if relative_path == Path::new("z.raw") && tag == SOP_INSTANCE_UID
    ));
    assert_eq!(std::fs::read(&bad)?, original);
    assert_eq!(std::fs::read_dir(&output)?.count(), 0);

    // Explicitly selected input is not silently dismissed as a sidecar.
    let unknown = root.path().join("unknown");
    std::fs::write(&unknown, b"not DICOM")?;
    let error = repair_dicom_study_with_input(
        &unknown,
        root.path().join("other"),
        StudyRepairInput::RecoverNative,
        |_, _| {},
    )
    .expect_err("selected file must be diagnosed");
    assert!(matches!(error, StudyRepairError::NativeRecovery { .. }));
    Ok(())
}

#[test]
fn framed_corruption_never_falls_back_to_headerless_detection() -> TestResult {
    let root = tempfile::tempdir()?;
    let source = root.path().join("broken");
    let mut bytes = vec![0_u8; 128];
    bytes.extend_from_slice(b"DICM");
    std::fs::write(&source, bytes)?;
    let output = root.path().join("copy");
    let error =
        repair_dicom_study_with_input(&source, &output, StudyRepairInput::RecoverNative, |_, _| {})
            .expect_err("framed corruption must remain a Part 10 failure");
    assert!(matches!(error, StudyRepairError::Unreadable { .. }));
    assert!(!output.exists());
    Ok(())
}
