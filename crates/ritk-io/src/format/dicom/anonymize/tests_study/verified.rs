//! Verification must succeed before an existing destination changes.
use super::super::{
    anonymize_dicom_directory_verified, anonymize_dicom_file, anonymize_dicom_file_verified,
    verify::VerifyOptions,
};
use super::{
    instance, listing, options, text, value, write, TestResult, CT_IMAGE_STORAGE, PATIENT_ID,
    PATIENT_NAME,
};
use ritk_dicom::dataset::{DicomFile, DicomTag, VR};
use std::fs;

fn ct(sop: &str) -> Result<DicomFile, Box<dyn std::error::Error>> {
    instance("1.2.3.10", sop, CT_IMAGE_STORAGE)
}

fn trace() -> tracing::subscriber::DefaultGuard {
    tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .with_test_writer()
            .finish(),
    )
}

#[test]
fn numbered_directory_output_passes_the_export_gate() -> TestResult {
    let _trace = trace();
    let arrange = tracing::info_span!("arrange").entered();
    let source = tempfile::tempdir()?;
    let destination = tempfile::tempdir()?;
    let original_path = source.path().join("Doe-John_PAT001_1.2.3.10.1.dcm");
    write(&ct("1.2.3.10.1")?, &original_path)?;
    let original_bytes = fs::read(&original_path)?;
    drop(arrange);
    let report = tracing::info_span!("act").in_scope(|| {
        anonymize_dicom_directory_verified(
            source.path(),
            destination.path(),
            &options(),
            &VerifyOptions {
                prohibited_values: vec!["Doe^John".into(), "PAT001".into()],
                ..VerifyOptions::default()
            },
        )
    })?;

    tracing::info_span!("assert").in_scope(|| -> TestResult {
        assert_eq!(
            (report.file_count, report.success_count, report.error_count),
            (1, 1, 0)
        );
        assert!(report.errors.is_empty());
        assert_eq!(listing(destination.path())?, ["000001.dcm"]);
        let exported = destination.path().join("000001.dcm");
        assert_eq!(value(&exported, PATIENT_NAME)?, "ANONYMOUS");
        assert_eq!(value(&exported, PATIENT_ID)?, "ANON001");
        assert_eq!(std::fs::read(original_path)?, original_bytes);
        Ok(())
    })
}

#[test]
fn source_aliases_survive_both_file_entry_points() -> TestResult {
    let _trace = trace();
    let arrange = tracing::info_span!("arrange").entered();
    let root = tempfile::tempdir()?;
    let source = root.path().join("source.dcm");
    write(&ct("1.2.3.10.1")?, &source)?;
    let original = fs::read(&source)?;
    let hard = root.path().join("hard.dcm");
    fs::hard_link(&source, &hard)?;
    #[cfg(unix)]
    let link = root.path().join("link.dcm");
    #[cfg(unix)]
    std::os::unix::fs::symlink(&source, &link)?;
    drop(arrange);
    let gate = VerifyOptions::default();
    let targets = [
        &source,
        &hard,
        #[cfg(unix)]
        &link,
    ];
    for target in targets {
        for verified in [false, true] {
            let act = tracing::info_span!("act", verified).entered();
            let result = if verified {
                anonymize_dicom_file_verified(&source, target, &options(), &gate)
            } else {
                anonymize_dicom_file(&source, target, &options())
            };
            drop(act);
            let error = result.expect_err("the destination aliases the original");
            let _assert = tracing::info_span!("assert").entered();
            assert!(error.to_string().contains("same file"), "{error:#}");
            assert_eq!(fs::read(&source)?, original);
            assert!(same_file::is_same_file(&source, target)?);
        }
    }
    Ok(())
}

#[test]
fn rejection_leaves_no_new_file() -> TestResult {
    verify_publication(false)
}

#[test]
fn rejection_preserves_prior_bytes() -> TestResult {
    verify_publication(true)
}

fn verify_publication(occupied: bool) -> TestResult {
    let _trace = trace();
    let arrange = tracing::info_span!("arrange").entered();
    let source = tempfile::tempdir()?;
    let input = source.path().join("source.dcm");
    let mut object = ct("1.2.3.10.1")?;
    object.put(text(
        DicomTag::new(0x0008, 0x1030),
        VR::LO,
        "retained study",
    ));
    write(&object, &input)?;
    let root = tempfile::tempdir()?;
    let output = root.path().join("export.dcm");
    let reject = VerifyOptions {
        prohibited_values: vec!["retained study".into()],
        ..VerifyOptions::default()
    };
    drop(arrange);
    {
        if occupied {
            fs::write(&output, b"prior export")?;
        }
        let before = listing(root.path())?;
        let error = tracing::info_span!("act", occupied)
            .in_scope(|| anonymize_dicom_file_verified(&input, &output, &options(), &reject))
            .expect_err("retained prohibited value");
        let _assert = tracing::info_span!("assert").entered();
        assert!(
            error.to_string().contains("verification failed"),
            "{error:#}"
        );
        assert_eq!(listing(root.path())?, before);
        if occupied {
            assert_eq!(fs::read(&output)?, b"prior export");
        }
    }
    tracing::info_span!("act").in_scope(|| {
        anonymize_dicom_file_verified(&input, &output, &options(), &VerifyOptions::default())
    })?;
    let _assert = tracing::info_span!("assert").entered();
    assert_eq!(value(&output, PATIENT_ID)?, "ANON001");
    assert_eq!(value(&input, PATIENT_ID)?, "PAT001");
    Ok(())
}

#[test]
fn cross_study_failure_preserves_only_the_prior_export() -> TestResult {
    let _trace = trace();
    let arrange = tracing::info_span!("arrange").entered();
    let input = tempfile::tempdir()?;
    let output = tempfile::tempdir()?;
    let first = input.path().join("a.dcm");
    write(&ct("1.2.3.10.1")?, &first)?;
    let prior = output.path().join("000001.dcm");
    anonymize_dicom_file(&first, &prior, &options())?;
    let before = fs::read(&prior)?;
    write(&ct("1.2.3.10.2")?, &first)?;
    let mut other = ct("1.2.3.10.3")?;
    other.put(text(DicomTag::new(0x0020, 0x000D), VR::UI, "1.2.3.99"));
    write(&other, &input.path().join("b.dcm"))?;
    drop(arrange);
    let error = tracing::info_span!("act")
        .in_scope(|| {
            anonymize_dicom_directory_verified(
                input.path(),
                output.path(),
                &options(),
                &VerifyOptions::default(),
            )
        })
        .expect_err("conflicting studies");
    let _assert = tracing::info_span!("assert").entered();
    assert!(error.to_string().contains("StudyInstanceUID"), "{error:#}");
    assert_eq!(listing(output.path())?, ["000001.dcm"]);
    assert_eq!(fs::read(prior)?, before);
    Ok(())
}

#[cfg(unix)]
#[test]
fn rejected_file_reports_failed_removal() -> TestResult {
    let _trace = trace();
    let arrange = tracing::info_span!("arrange").entered();
    let root = tempfile::tempdir()?;
    let temporary = tempfile::NamedTempFile::new_in(root.path())?;
    let gate =
        super::super::verify::ensure_dicom_file_clean(temporary.path(), &VerifyOptions::default())
            .expect_err("empty Part 10 file");
    let reason = gate.to_string();
    // An open file can be unlinked on Unix. Replace its name with a directory,
    // which a file removal must refuse even for a privileged test process.
    fs::remove_file(temporary.path())?;
    fs::create_dir(temporary.path())?;
    drop(arrange);
    let error = tracing::info_span!("act").in_scope(|| super::super::reject_file(temporary, gate));
    let _assert = tracing::info_span!("assert").entered();
    assert!(error
        .to_string()
        .contains("Could not remove rejected output 1:"));
    assert_eq!(error.root_cause().to_string(), reason);
    Ok(())
}
