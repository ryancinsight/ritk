//! Distinguish counted input positions from numbered output claims.
use super::super::{
    anonymize_dicom_directory, anonymize_dicom_directory_verified,
    anonymize_dicom_directory_with_source_paths, verify::VerifyOptions,
};
use super::{
    instance, listing, options, text, truncated_instance, write, TestResult, CT_IMAGE_STORAGE,
    UNLISTED_TEXT, VR,
};

#[test]
fn flat_export_reports_an_ordinal_and_safe_reason_in_stats_and_warn_events() -> TestResult {
    let source = tempfile::tempdir()?;
    let output = tempfile::tempdir()?;
    let captured = tempfile::NamedTempFile::new()?;
    let subscriber = tracing_subscriber::fmt()
        .without_time()
        .with_ansi(false)
        .with_writer(std::sync::Mutex::new(captured.reopen()?))
        .finish();
    let good = source.path().join("01-valid.dcm");
    write(
        &instance("1.2.3.10", "1.2.3.10.1", CT_IMAGE_STORAGE)?,
        &good,
    )?;
    let truncated = source.path().join("Smith_John_MRN12345.dcm");
    truncated_instance(&truncated, 0)?;
    std::fs::write(source.path().join("00-skipped.txt"), "not DICOM")?;

    let stats = tracing::subscriber::with_default(subscriber, || {
        anonymize_dicom_directory(source.path(), output.path(), &options())
    })?;
    assert_eq!(
        (stats.file_count, stats.success_count, stats.error_count),
        (2, 1, 1)
    );
    assert_eq!(
        stats.errors,
        [(2, "DICOM file could not be read".to_owned())]
    );
    let events = std::fs::read_to_string(captured.path())?;
    assert!(
        events.contains("WARN") && events.contains("input_ordinal=2"),
        "{events}"
    );
    assert!(events.contains("DICOM file could not be read"));
    for diagnostic in [&events, &format!("{stats:?}")] {
        for identifying in [
            "Smith",
            "John",
            "MRN12345",
            source.path().to_str().expect("temp path"),
        ] {
            assert!(!diagnostic.contains(identifying), "{diagnostic}");
        }
    }
    assert_eq!(listing(output.path())?, ["000001.dcm"]);

    let mut paths = Vec::new();
    let mapped = anonymize_dicom_directory_with_source_paths(
        source.path(),
        output.path(),
        &options(),
        |ordinal, path| paths.push((ordinal, path.to_owned())),
    )?;
    assert_eq!(paths, [(2, truncated)]);
    assert_eq!(stats.errors, mapped.errors);
    Ok(())
}

#[test]
fn verified_directory_reports_output_ordinal_and_leaking_tag() -> TestResult {
    let source = tempfile::tempdir()?;
    let destination = tempfile::tempdir()?;
    let output = destination.path().join("Smith_John_MRN12345");
    write(
        &instance("1.2.3.10", "1.2.3.10.1", CT_IMAGE_STORAGE)?,
        &source.path().join("a.dcm"),
    )?;
    let mut leaking = instance("1.2.3.10", "1.2.3.10.2", CT_IMAGE_STORAGE)?;
    leaking.put(text(UNLISTED_TEXT, VR::LO, "given to MRN12345"));
    write(&leaking, &source.path().join("z_Smith_John_MRN12345.dcm"))?;
    let verify = VerifyOptions {
        prohibited_values: vec!["MRN12345".to_owned()],
        ..VerifyOptions::default()
    };
    let error = anonymize_dicom_directory_verified(source.path(), &output, &options(), &verify)
        .expect_err("a prohibited value survived in Manufacturer's Model Name");
    assert_eq!(
        format!("{error:#}"),
        "directory export verification failed for output file 2: PatientLeak at (0008,1090)"
    );
    assert!(listing(&output)?.is_empty());
    Ok(())
}

#[test]
fn study_description_leak_identifies_only_the_affected_tag() -> TestResult {
    use super::super::verify::ensure_dicom_file_clean;
    use super::DicomTag;
    let _subscriber = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let _test = tracing::info_span!("study_description_leak").entered();
    let arrange = tracing::info_span!("arrange").entered();
    let folder = tempfile::tempdir()?;
    let path = folder.path().join("IM1");
    let mut object = instance("1.2.3.10", "1.2.3.10.1", CT_IMAGE_STORAGE)?;
    object.put(text(
        DicomTag::new(0x0008, 0x1030),
        VR::LO,
        "study MRN12345",
    ));
    write(&object, &path)?;
    let options = VerifyOptions {
        prohibited_values: vec!["MRN12345".to_owned()],
        ..VerifyOptions::default()
    };
    drop(arrange);
    let act = tracing::info_span!("act").entered();
    let error = ensure_dicom_file_clean(&path, &options).expect_err("Study Description leaked");
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    for message in [format!("{error:#}"), format!("{error:?}")] {
        assert!(!message.contains("MRN12345"));
        assert!(message.contains("PatientLeak at (0008,1030)"));
    }
    Ok(())
}
