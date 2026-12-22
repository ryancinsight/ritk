//! Repaired copy of the open study from the native shell.

use super::*;
use crate::presentation::native_session::repair::{repair_failure, repair_status};
use ritk_io::format::dicom::repair::{StudyRepairError, StudyRepairReport};
use ritk_io::format::dicom::ExportTreeError;
use std::path::{Path, PathBuf};

fn first_instance(root: &Path) -> PathBuf {
    root.join(format!("{}_a.dcm", fixtures::SERIES_UID))
}

/// StudyDate (0008,0020) as the fixture's explicit VR little endian writer
/// stores it: tag, `DA`, a two-byte length, then the even-length text.
fn study_date_element(text: &str) -> Vec<u8> {
    let length = u16::try_from(text.len()).expect("a date fits a short length");
    let mut bytes = vec![0x08, 0x00, 0x20, 0x00, b'D', b'A'];
    bytes.extend(length.to_le_bytes());
    bytes.extend(text.bytes());
    bytes
}

fn occurrences(bytes: &[u8], element: &[u8]) -> usize {
    bytes
        .windows(element.len())
        .filter(|window| *window == element)
        .count()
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
fn native_repair_writes_a_corrected_copy_and_leaves_the_source() {
    let (mut session, root) = session_on_study();
    let source = session.app.loaded.as_ref().expect("decoded source");
    let (shape, values) = (source.shape, std::sync::Arc::clone(&source.data));
    let defective = first_instance(root.path());
    let (conformant, acr_nema) = (
        study_date_element("20260905"),
        study_date_element("2026.09.05"),
    );
    let stored = std::fs::read(&defective).expect("read the first instance");
    assert_eq!(occurrences(&stored, &conformant), 1);
    let at = stored
        .windows(conformant.len())
        .position(|window| window == conformant)
        .expect("the fixture stores StudyDate");
    let mut source_bytes = stored[..at].to_vec();
    source_bytes.extend(&acr_nema);
    source_bytes.extend(&stored[at + conformant.len()..]);
    std::fs::write(&defective, &source_bytes).expect("store the ACR-NEMA date");
    let parent = tempfile::tempdir().expect("copy parent");
    let output = parent.path().join("copy");

    session
        .repair_study_to(&output)
        .expect("write a repaired copy");

    let copy = std::fs::read(first_instance(&output)).expect("read the repaired copy");
    assert_eq!(occurrences(&copy, &conformant), 1);
    assert_eq!(occurrences(&copy, &acr_nema), 0);
    assert_eq!(
        std::fs::read(&defective).expect("re-read the defective instance"),
        source_bytes
    );
    assert_eq!(
        session.app.status_message,
        "Wrote 3 instance(s). 1 changed: 1 date(s), 0 time(s) and 0 UID(s) rewritten, \
         file meta UIDs aligned in 0 instance(s)."
    );

    // The repaired copy reopens as the same image.
    session
        .open_study_path(&output)
        .expect("reopen the repaired copy");
    assert_eq!(session.study_root.as_deref(), Some(output.as_path()));
    let reopened = session.app.loaded.as_ref().expect("decoded copy");
    assert_eq!(reopened.shape, shape);
    assert_eq!(values.len(), reopened.data.len());
    assert!(values
        .iter()
        .zip(reopened.data.iter())
        .all(|(a, b)| a.to_bits() == b.to_bits()));
}

#[test]
fn native_repair_status_reports_each_count_under_its_own_name() {
    let mut report = StudyRepairReport::default();
    report.instances_written = 9;
    report.instances_repaired = 8;
    report.values.dates = 7;
    report.values.times = 6;
    report.values.uids = 5;
    report.file_meta_uids_aligned = 4;
    report.non_dicom_skipped = 2;
    report.indexes_omitted = 1;

    assert_eq!(
        repair_status(report),
        "Wrote 9 instance(s). 8 changed: 7 date(s), 6 time(s) and 5 UID(s) rewritten, \
         file meta UIDs aligned in 4 instance(s). 3 file(s) left out (not DICOM, or a DICOMDIR)."
    );
}

#[test]
fn native_repair_refuses_an_output_folder_inside_the_study() {
    let (mut session, root) = session_on_study();

    let error = session
        .repair_study_to(&root.path().join("copy"))
        .expect_err("an output inside the source overlaps it");

    assert!(matches!(
        error.downcast_ref::<StudyRepairError>(),
        Some(StudyRepairError::Tree(
            ExportTreeError::OutputOverlapsInput { .. }
        ))
    ));
    assert_eq!(
        repair_failure(&error),
        "DICOM repair output overlaps the source"
    );
    assert!(!root.path().join("copy").exists());
}

#[test]
fn native_repair_without_open_study_asks_for_source_and_respects_cancellation() {
    let (mut session, root) = session();
    let status = session.app.status_message.clone();
    let mut calls = 0;
    let changed = session
        .repair_study_with_picker(|description| {
            calls += 1;
            assert_eq!(description, "select source study to repair");
            Ok(None)
        })
        .expect("source cancellation");
    assert!(!changed);
    assert_eq!(calls, 1);
    assert_eq!(session.app.status_message, status);

    let mut calls = 0;
    let changed = session
        .repair_study_with_picker(|_| {
            calls += 1;
            Ok((calls == 1).then(|| root.path().to_path_buf()))
        })
        .expect("output cancellation");
    assert!(!changed);
    assert_eq!(calls, 2);
    assert_eq!(session.app.status_message, status);
}

#[test]
fn native_repair_status_identifies_unresolved_values_without_exposing_text() {
    let mut report = StudyRepairReport::default();
    report.instances_written = 3;
    report.instances_with_unresolved_values = 2;
    report.unresolved.dates = 1;
    report.unresolved.times = 4;
    report.unresolved.uids = 2;
    report.unresolved.nontext_elements = 1;

    assert!(repair_status(report).ends_with(
        "Review 2 instance(s): 1 date(s), 4 time(s), 2 UID(s), and 1 nontext element(s) retained without repair."
    ));
}

#[test]
fn native_repair_can_recover_a_bare_study_before_opening_it() {
    let (mut session, _root) = session();
    let parent = tempfile::tempdir().expect("repair root");
    let source = parent.path().join("source");
    let output = parent.path().join("copy");
    std::fs::create_dir(&source).expect("source directory");

    // Independent minimal Explicit VR LE dataset, without a Part 10 header.
    let mut wire = Vec::new();
    for (element, uid) in [
        (0x0016_u16, "1.2.840.10008.5.1.4.1.1.2"),
        (0x0018_u16, "2.25.1234600"),
    ] {
        let mut bytes = uid.as_bytes().to_vec();
        if !bytes.len().is_multiple_of(2) {
            bytes.push(0);
        }
        wire.extend(8_u16.to_le_bytes());
        wire.extend(element.to_le_bytes());
        wire.extend(b"UI");
        wire.extend(u16::try_from(bytes.len()).expect("short UID").to_le_bytes());
        wire.extend(bytes);
    }
    let original = source.join("bare");
    std::fs::write(&original, &wire).expect("bare source");
    let mut choices = [source, output.clone()].into_iter();
    let changed = session
        .repair_study_with_picker(|_| Ok(choices.next()))
        .expect("standalone repair");
    assert!(changed);
    assert_eq!(std::fs::read(original).expect("source"), wire);
    let repaired = std::fs::read(output.join("bare")).expect("Part 10 copy");
    assert_eq!(&repaired[128..132], b"DICM");
    assert!(session
        .app
        .status_message
        .contains("Reconstructed Part 10 metadata for 1 native instance(s)."));
}

#[test]
fn file_menu_exposes_corrected_series_and_pet_as_separate_actions() {
    use super::support::control_center;
    use crate::presentation::native_session::overlays::Action;
    use crate::presentation::native_session::window_controls::Menu;
    let (viewer, _root) = session();
    let series = control_center(&viewer, Some(Menu::File), WindowAction::ExportCorrected);
    let pet = control_center(
        &viewer,
        Some(Menu::File),
        WindowAction::Overlay(Action::ExportPet),
    );
    assert_ne!(series, pet);
}
