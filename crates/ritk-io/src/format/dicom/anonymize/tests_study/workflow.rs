use super::*;
pub(super) fn workflow_trace() -> tracing::subscriber::DefaultGuard {
    tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .with_test_writer()
            .finish(),
    )
}

#[test]
fn workflow_step_identifiers_removed_even_when_unrelated() -> TestResult {
    let _trace = workflow_trace();
    let arrange = tracing::info_span!("arrange").entered();
    let input = tempfile::tempdir()?;
    let output = tempfile::tempdir()?;
    let step = DicomTag::new(0x0040, 0x0009);
    for (idx, id) in ["TESTACCN", "TESTSTEP"].iter().enumerate() {
        let mut file = instance("1.2.3.10", &format!("1.2.3.10.{idx}"), CT_IMAGE_STORAGE)?;
        file.put(text(DicomTag::new(8, 0x50), VR::SH, "TESTACCN"));
        file.put(text(step, VR::SH, id));
        write(&file, &input.path().join(format!("{idx}.dcm")))?;
    }
    drop(arrange);
    let act = tracing::info_span!("act").entered();
    let report = anonymize_dicom_study(
        input.path(),
        output.path(),
        &AnonymizeOptions {
            profile: AnonymizationProfile::Enhanced,
            ..options()
        },
    )?;
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    assert_eq!(report.instances_written, 2);
    for name in listing(output.path())? {
        assert!(DicomFile::open(output.path().join(name))?
            .element(step)
            .is_err());
    }
    Ok(())
}

#[test]
fn workflow_excludes_protocol_and_blocks_burned_in_pixels() -> TestResult {
    let _trace = workflow_trace();
    let arrange = tracing::info_span!("arrange").entered();
    let input = tempfile::tempdir()?;
    let output = tempfile::tempdir()?;
    let mut ct = instance("1.2.3.10", "1.2.3.10.1", CT_IMAGE_STORAGE)?;
    ct.put(text(DicomTag::new(8, 0x60), VR::CS, "CT"));
    write(&ct, &input.path().join("primary"))?;
    let mut protocol = instance("1.2.3.11", "1.2.3.11.1", CT_IMAGE_STORAGE)?;
    protocol.put(text(DicomTag::new(8, 0x60), VR::CS, "CT"));
    protocol.put(text(
        DicomTag::new(8, 8),
        VR::CS,
        r"DERIVED\SECONDARY\OTHER\CT_SOM5 PROT",
    ));
    let flag = DicomTag::new(0x0028, 0x0301);
    protocol.put(text(flag, VR::CS, "YES"));
    write(&protocol, &input.path().join("dose"))?;
    let strict = AnonymizeOptions {
        profile: AnonymizationProfile::Enhanced,
        ..options()
    };
    drop(arrange);
    let act = tracing::info_span!("act").entered();
    let report = anonymize_dicom_study(input.path(), output.path(), &strict)?;
    ct.put(text(flag, VR::CS, "YES"));
    write(&ct, &input.path().join("primary"))?;
    let blocked = tempfile::tempdir()?;
    let result = anonymize_dicom_study(input.path(), blocked.path(), &strict);
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    assert_eq!(report.instances_written, 1);
    assert_eq!(report.presentations_omitted, 1);
    assert!(result.is_err());
    assert!(listing(blocked.path())?.is_empty());
    Ok(())
}

#[test]
fn workflow_step_repeated_in_another_object_blocks_both_outputs() -> TestResult {
    let _trace = workflow_trace();
    let arrange = tracing::info_span!("arrange").entered();
    let input = tempfile::tempdir()?;
    let output = tempfile::tempdir()?;
    let mut first = instance("1.2.3.10", "1.2.3.10.1", CT_IMAGE_STORAGE)?;
    first.put(text(DicomTag::new(0x0040, 9), VR::SH, "STEPONLY"));
    let mut second = instance("1.2.3.10", "1.2.3.10.2", CT_IMAGE_STORAGE)?;
    second.put(text(
        DicomTag::new(0x0008, 0x1090),
        VR::LO,
        "given to STEPONLY",
    ));
    let a = input.path().join("a");
    let b = input.path().join("b");
    write(&first, &a)?;
    write(&second, &b)?;
    let bytes = [std::fs::read(&a)?, std::fs::read(&b)?];
    drop(arrange);
    let act = tracing::info_span!("act").entered();
    let disk = anonymize_dicom_study(input.path(), output.path(), &options());
    let memory =
        super::super::anonymize_dicom_buffers(vec![(&a, &bytes[0]), (&b, &bytes[1])], &options());
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    assert!(matches!(disk, Err(StudyAnonymizeError::Verification(_))));
    assert!(memory.is_err());
    assert!(listing(output.path())?.is_empty());
    Ok(())
}

#[test]
fn workflow_capture_class_in_file_meta_is_excluded() -> TestResult {
    let _trace = workflow_trace();
    let arrange = tracing::info_span!("arrange").entered();
    let mut file = instance("1.2.3.10", "1.2.3.10.1", "1.2.840.10008.5.1.4.1.1.7")?;
    file.remove_element(DicomTag::new(8, 0x16));
    let strict = AnonymizeOptions {
        profile: AnonymizationProfile::Enhanced,
        ..options()
    };
    drop(arrange);
    let act = tracing::info_span!("act").entered();
    let allowed = super::super::study::exportable(&file, &strict)?;
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    assert!(!allowed);
    Ok(())
}
