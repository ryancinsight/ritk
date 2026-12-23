//! De-identified export of the open study from the native shell.

use super::*;
use crate::presentation::native_session::deidentify::failure_status;
use crate::presentation::native_session::export_profile::{AnonymizationScope, Deidentification};
use ritk_io::format::dicom::anonymize::verify::{
    verify_dicom_instances, VerifyIssue, VerifyOptions,
};
use ritk_io::format::dicom::anonymize::StudyAnonymizeError;
use ritk_io::format::dicom::ExportTreeError;
use std::path::{Path, PathBuf};

const STUDY_DATE: &str = "20260905";
/// The fixture study's three instances, as `fixtures::write_study` names them.
fn instances(root: &Path) -> Vec<PathBuf> {
    ["a.dcm", "b.dcm", "c.dcm"]
        .iter()
        .map(|name| root.join(format!("{}_{name}", fixtures::SERIES_UID)))
        .collect()
}

/// The three instances of an export of the fixture study.
fn exported(root: &Path) -> Vec<PathBuf> {
    ["000001.dcm", "000002.dcm", "000003.dcm"]
        .iter()
        .map(|name| root.join(name))
        .collect()
}

/// The tags the export gate finds in `files`, one per leaking
/// element; any other issue appears as its message.
fn leaks(files: &[PathBuf], values: &[&str]) -> Vec<String> {
    let options = VerifyOptions {
        prohibited_values: values.iter().map(|value| (*value).to_owned()).collect(),
        ..VerifyOptions::default()
    };
    verify_dicom_instances(files, &options)
        .into_iter()
        .map(|(_, issue)| match issue {
            VerifyIssue::PatientLeak { tag } => tag.canonical(),
            other => other.to_string(),
        })
        .collect()
}

/// A session showing the fixture study, opened from its folder.
fn session_on_study() -> (NativeViewerSession, tempfile::TempDir) {
    let (mut session, root) = session();
    session
        .open_study_path(root.path())
        .expect("open the fixture study from its folder");
    (session, root)
}

#[test]
fn native_anonymize_basic_replaces_identifiers_and_instance_uids() {
    let (mut session, root) = session_on_study();
    let parent = tempfile::tempdir().expect("export parent");
    let output = parent.path().join("export");
    let source = instances(root.path()).swap_remove(0);
    let source_bytes = std::fs::read(&source).expect("read source instance");
    let identifiers = ["FIXTURE^PATIENT", "RITK-TEST-001", fixtures::SERIES_UID];
    assert_eq!(
        leaks(&instances(root.path()), &identifiers),
        ["0010,0010", "0010,0020", "0020,000E"].repeat(3),
        "the gate must see the source identifiers"
    );

    session
        .anonymize_to(&output, AnonymizationScope::Study, Deidentification::Basic)
        .expect("export a de-identified copy");

    assert_eq!(leaks(&exported(&output), &identifiers), [""; 0]);
    assert_eq!(leaks(&exported(&output), &[STUDY_DATE]), ["0008,0020"; 3]);
    assert_eq!(
        session.app.status_message,
        format!(
            "Active study (Basic): 3 DICOM instance(s) exported. 0 presentations omitted. Review pixels for embedded text. Destination {}",
            output.display()
        )
    );
    assert_eq!(
        std::fs::read(&source).expect("re-read source instance"),
        source_bytes
    );
}

#[test]
fn native_anonymize_strict_also_empties_the_study_date() {
    let (mut session, _root) = session_on_study();
    let parent = tempfile::tempdir().expect("export parent");
    let output = parent.path().join("export");

    session
        .anonymize_to(&output, AnonymizationScope::Study, Deidentification::Strict)
        .expect("export a strictly de-identified copy");

    assert_eq!(
        leaks(
            &exported(&output),
            &["FIXTURE^PATIENT", "RITK-TEST-001", STUDY_DATE]
        ),
        [""; 0]
    );
    assert_eq!(
        session.app.status_message,
        format!(
            "Active study (Strict): 3 DICOM instance(s) exported. 0 presentations omitted. Review pixels for embedded text. Destination {}",
            output.display()
        )
    );
}

#[test]
fn native_anonymize_uses_active_pane_series_and_its_study() {
    let (mut session, root) = session();
    let mr_uid = "2.25.20260905002";
    let mr_files = fixtures::write_study(root.path(), "MR", mr_uid, &fixtures::SAMPLES)
        .expect("write a second series in the same study");
    for path in instances(root.path())
        .into_iter()
        .chain(mr_files.iter().map(|(name, _)| root.path().join(name)))
    {
        let mut bytes = std::fs::read(&path).expect("read synthetic series instance");
        let id = b"RITK-TEST-001";
        let start = bytes
            .windows(id.len())
            .position(|value| value == id)
            .expect("synthetic PatientID is present");
        bytes[start..start + id.len()].fill(b' ');
        std::fs::write(path, bytes).expect("write a DICOM instance with a blank PatientID");
    }
    let unrelated = root.path().join("another-study");
    fixtures::grayscale::write_grayscale_presentation(&unrelated, "MONOCHROME2", None)
        .expect("write an instance in a different study");
    session
        .open_study_path(root.path())
        .expect("open both studies");
    let browser = session.series_browser.as_ref().expect("DICOM browser");
    let ct = browser
        .index_for_uid(fixtures::SERIES_UID)
        .expect("CT series");
    let mr = browser.index_for_uid(mr_uid).expect("MR series");
    assert_eq!(
        [ct, mr].map(|index| browser
            .choice(index)
            .and_then(|choice| choice.study_uid.as_deref())),
        [Some("2.25.20260905"); 2]
    );
    session
        .open_selected_series(&[ct, mr])
        .expect("load both panes");
    session.wait_for_series_loads();
    assert!(session.activate_next_panel().expect("activate MR pane"));

    let parent = tempfile::tempdir().expect("export parent");
    let composition = |output: &Path| {
        let catalog = ritk_io::DicomStudyCatalog::scan(output).expect("scan exported images");
        let mut series: Vec<_> = catalog
            .series()
            .iter()
            .map(|series| (series.modality().to_owned(), series.instance_count()))
            .collect();
        series.sort_unstable();
        series
    };

    let series_output = parent.path().join("series");
    session
        .anonymize_to(
            &series_output,
            AnonymizationScope::Series,
            Deidentification::Basic,
        )
        .expect("export the active comparison series");
    assert_eq!(composition(&series_output), [("MR".to_owned(), 3)]);

    let study_output = parent.path().join("study");
    session
        .anonymize_to(
            &study_output,
            AnonymizationScope::Study,
            Deidentification::Strict,
        )
        .expect("export all cataloged series of the active study");
    assert_eq!(
        composition(&study_output),
        [("CT".to_owned(), 3), ("MR".to_owned(), 3)]
    );
}

#[test]
fn native_anonymize_recovers_the_series_when_started_from_an_instance() {
    let (mut session, root) = session();
    let mr_uid = "2.25.20260905002";
    let files = fixtures::write_study(root.path(), "MR", mr_uid, &fixtures::SAMPLES)
        .expect("write a second series");
    let input = root.path().join(&files[0].0);
    let browser =
        super::super::startup::prepare_initial_study(&mut session.app, &input, None, false)
            .expect("open the selected MR instance as a series")
            .expect("DICOM catalog");
    let active = browser
        .choice(browser.active_index())
        .expect("active series");
    assert_eq!(active.acquisition.series_instance_uid(), mr_uid);
    assert_eq!(active.image_count, files.len());
}

#[test]
fn native_anonymize_refuses_an_output_folder_inside_the_study() {
    let (mut session, root) = session_on_study();
    let shape = session.app.loaded.as_ref().expect("open study").shape;

    let error = session
        .anonymize_to(
            &root.path().join("export"),
            AnonymizationScope::Study,
            Deidentification::Basic,
        )
        .expect_err("an output inside the source overlaps it");

    assert!(matches!(
        error.downcast_ref::<StudyAnonymizeError>(),
        Some(StudyAnonymizeError::Tree(
            ExportTreeError::OutputOverlapsInput { .. }
        ))
    ));
    assert!(!root.path().join("export").exists());
    assert_eq!(
        session.app.loaded.as_ref().expect("open study").shape,
        shape
    );
}

#[test]
fn native_anonymize_without_a_study_folder_says_so_and_opens_no_dialog() {
    let (mut session, _root) = session();
    assert_eq!(session.study_root, None);

    let changed = session
        .anonymize_from_dialog(AnonymizationScope::Study, Deidentification::Basic)
        .expect("report the missing study folder");

    assert!(changed);
    assert_eq!(
        session.app.status_message,
        "Open a DICOM study from disk and select a series or a populated pane."
    );
}

#[test]
fn native_anonymize_source_follows_the_study_that_is_displayed() {
    let (mut session, root) = session_on_study();
    let empty = tempfile::tempdir().expect("empty folder");

    session
        .open_study_path(empty.path())
        .expect_err("an empty folder holds no study");

    assert_eq!(session.study_root.as_deref(), Some(root.path()));
}

#[test]
fn native_anonymize_failure_names_the_first_issue_and_its_file() {
    let missing = |tag: &str| VerifyIssue::MissingUid {
        tag: tag.to_owned(),
    };
    let gate = anyhow::Error::from(StudyAnonymizeError::Verification(vec![
        (PathBuf::from("a.dcm"), missing("SOPInstanceUID")),
        (PathBuf::from("b.dcm"), missing("StudyInstanceUID")),
    ]));
    let tree = anyhow::Error::from(StudyAnonymizeError::NoInstances(PathBuf::from("study")));
    let retained = anyhow::Error::from(StudyAnonymizeError::Retained {
        cause: Box::new(StudyAnonymizeError::Verification(vec![(
            PathBuf::from("c.dcm"),
            missing("SeriesInstanceUID"),
        )])),
        paths: vec![PathBuf::from("c.dcm")],
    });

    assert_eq!(
        failure_status(&gate),
        "De-identified export failed: 2 verification issue(s) in the export; \
         first: missing required UID tag SOPInstanceUID in a.dcm"
    );
    assert_eq!(
        failure_status(&retained),
        "De-identified export failed: 1 verification issue(s) in the export; \
         1 written file(s) could not be removed; \
         first: missing required UID tag SeriesInstanceUID in c.dcm"
    );
    assert_eq!(
        failure_status(&tree),
        "De-identified export failed: no DICOM instance found under \"study\""
    );
}

#[test]
fn native_anonymize_status_omits_the_identifying_value_and_its_source_filename() {
    for issue in [
        VerifyIssue::PatientLeak {
            tag: ritk_dicom::dataset::DicomTag::new(0x0010, 0x0020),
        },
        VerifyIssue::ResidualIdentifier {
            tag: "PatientID".into(),
            value: "fixture-identity".into(),
        },
    ] {
        let error = anyhow::Error::from(StudyAnonymizeError::Verification(vec![(
            PathBuf::from("fixture-identity.dcm"),
            issue,
        )]));
        assert_eq!(failure_status(&error), "De-identified export failed: 1 verification issue(s) in the export; identifying metadata remains in the copy.");
    }
}

#[test]
fn native_anonymize_hides_identity_when_an_earlier_issue_is_structural() {
    let path = PathBuf::from("fixture-identity.dcm");
    let issues = vec![
        (
            path.clone(),
            VerifyIssue::MissingUid {
                tag: "SeriesInstanceUID".into(),
            },
        ),
        (
            path.clone(),
            VerifyIssue::PatientLeak {
                tag: ritk_dicom::dataset::DicomTag::new(0x0010, 0x0020),
            },
        ),
    ];
    let error = anyhow::Error::from(StudyAnonymizeError::Retained {
        cause: Box::new(StudyAnonymizeError::Verification(issues)),
        paths: vec![path],
    });
    assert_eq!(failure_status(&error),
        "De-identified export failed: 2 verification issue(s) in the export; 1 written file(s) could not be removed; identifying metadata remains in the copy.");
}

mod burned;
mod exported_copy;

mod transcode;
