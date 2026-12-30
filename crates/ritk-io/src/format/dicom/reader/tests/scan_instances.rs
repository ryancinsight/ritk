//! Tests for `scan_dicom_instances` and `scan_dicom_part10_bytes` — in-memory
//! SCP-received instance scanning and Part 10 byte payload scanning.
#![expect(clippy::unwrap_used, reason = "ratchet RITK-UNWRAP-1")]

use arrayvec::ArrayString;
use ritk_core::rejection::assert_rejects;

use super::super::scan::{
    scan_dicom_import_bytes_with_budget, scan_dicom_instances, scan_dicom_part10_bytes,
    scan_dicom_part10_bytes_with_budget,
};
use crate::format::dicom::networking::scp::StoredInstance;
use crate::format::dicom::reader::DicomReadBudget;
use ritk_dicom::ParseBudget;

/// `scan_dicom_instances` must reject an empty slice with a descriptive error.
///
/// Analytical basis: an empty input cannot form a valid DICOM series;
/// the function must fail fast rather than producing a zero-slice series
/// that would later cause undefined behavior in pixel decode.
#[test]
fn test_scan_dicom_instances_empty_input_errors() {
    let result = scan_dicom_instances(&[]);
    let err = result.expect_err("scan_dicom_instances must fail on empty input");
    let msg = err.to_string();
    assert!(
        msg.contains("empty") || msg.contains("no") || msg.contains("zero"),
        "error message must describe the empty-input condition: {msg}"
    );
}

/// `scan_dicom_instances` must reject garbage bytes that do not form valid
/// DICOM Part 10 data after `make_part10_bytes` wrapping.
///
/// Analytical basis: the Part 10 header is constructed correctly by
/// `make_part10_bytes`, but the dataset bytes are raw garbage that cannot
/// be parsed as valid DICOM data elements. The scanner must propagate the
/// parse error rather than silently producing a corrupt series.
#[test]
fn test_scan_dicom_instances_garbage_dataset_errors() {
    let inst = StoredInstance {
        sop_class_uid: ArrayString::from("1.2.840.10008.5.1.4.1.1.2").unwrap(),
        sop_instance_uid: ArrayString::from("1.2.3.4.5.6.7.999").unwrap(),
        dataset_bytes: vec![0xDE, 0xAD, 0xBE, 0xEF],
        transfer_syntax_uid: ArrayString::from("1.2.840.10008.1.2.1").unwrap(),
    };

    // `scan_dicom_instances` will call `make_part10_bytes` then try to parse.
    // The garbage dataset should cause a parse failure.
    let result = scan_dicom_instances(&[inst]);
    assert!(
        result.is_err(),
        "scan_dicom_instances must fail when dataset bytes are garbage, got: {:?}",
        result.unwrap().metadata.slices.len()
    );
}

/// `scan_dicom_part10_bytes` must reject an empty input with a descriptive error.
///
/// Analytical basis: an empty input cannot form a valid DICOM series;
/// the function must fail fast rather than producing a zero-slice series.
#[test]
fn test_scan_dicom_part10_bytes_empty_input_errors() {
    let result = scan_dicom_part10_bytes(&[]);
    let err = result.expect_err("scan_dicom_part10_bytes must fail on empty input");
    let msg = err.to_string();
    assert!(
        msg.contains("empty") || msg.contains("no") || msg.contains("zero"),
        "error message must describe the empty-input condition: {msg}"
    );
}

/// `scan_dicom_part10_bytes` must reject garbage bytes that do not form
/// valid DICOM Part 10 data.
///
/// Analytical basis: the garbage bytes lack the DICM preamble and cannot
/// be parsed as DICOM data. The scanner must propagate the parse error.
#[test]
fn test_scan_dicom_part10_bytes_garbage_input_errors() {
    let garbage: &[u8] = &[0xDE, 0xAD, 0xBE, 0xEF];
    let files: Vec<(&str, &[u8])> = vec![("test.dcm", garbage)];
    let result = scan_dicom_part10_bytes(&files);
    assert!(
        result.is_err(),
        "scan_dicom_part10_bytes must fail when bytes are garbage, got: {:?}",
        result.unwrap().metadata.slices.len()
    );
}

/// `scan_dicom_part10_bytes` must reject all inputs when none of the
/// provided byte payloads are parseable DICOM data.
///
/// Analytical basis: if all inputs fail to parse, the resulting slice
/// vector is empty and the function must return an error.
#[test]
fn test_scan_dicom_part10_bytes_all_unparseable_errors() {
    let garbage1: &[u8] = &[0x00; 4];
    let garbage2: &[u8] = &[0xFF; 8];
    let files: Vec<(&str, &[u8])> = vec![("bad1.dcm", garbage1), ("bad2.dcm", garbage2)];
    let result = scan_dicom_part10_bytes(&files);
    assert_rejects(result, "Part 10 preamble and DICM marker are missing");
}

/// The public byte-batch entry point applies the same byte ceiling as the
/// backend before it builds a series descriptor.
#[test]
fn test_scan_dicom_part10_bytes_budget_rejects_oversized_input() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("slice.dcm");
    super::support::write_stub_dicom(&path, "1.2.840.10008.5.1.4.1.1.2", "2.25.72001.1");
    let bytes = std::fs::read(path).unwrap();
    let budget = DicomReadBudget::try_new(
        ParseBudget::new(bytes.len() - 1, 100, 8),
        bytes.len(),
        bytes.len(),
    )
    .expect("workflow ceilings must be nonzero");

    let error = scan_dicom_part10_bytes_with_budget(&[("slice.dcm", &bytes)], &budget)
        .expect_err("the explicit byte budget must reject the input");

    let message = format!("{error:#}");
    assert!(
        message.contains("input exceeds parse budget"),
        "unexpected budget error: {message}"
    );
}

#[test]
fn test_scan_dicom_part10_bytes_budget_rejects_retained_study_overflow() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("slice.dcm");
    super::support::write_stub_dicom(&path, "1.2.840.10008.5.1.4.1.1.2", "2.25.72001.1");
    let bytes = std::fs::read(path).unwrap();
    let budget = DicomReadBudget::try_new(
        ParseBudget::new(bytes.len() + 1, 100, 8),
        bytes.len() - 1,
        bytes.len(),
    )
    .expect("workflow ceilings must be nonzero");

    let error = scan_dicom_part10_bytes_with_budget(&[("slice.dcm", &bytes)], &budget)
        .expect_err("the retained-study ceiling must reject the input");

    let message = format!("{error:#}");
    assert!(
        message.contains("retained study bytes"),
        "unexpected retained-byte error: {message}"
    );
}

#[test]
fn test_dicom_read_budget_rejects_zero_workflow_ceiling() {
    let retained_error = DicomReadBudget::try_new(ParseBudget::DEFAULT, 0, 1)
        .expect_err("zero retained bytes must be rejected");
    assert!(
        retained_error.to_string().contains("retained-byte"),
        "unexpected retained ceiling error: {retained_error}"
    );

    let decoded_error = DicomReadBudget::try_new(ParseBudget::DEFAULT, 1, 0)
        .expect_err("zero decoded bytes must be rejected");
    assert!(
        decoded_error.to_string().contains("decoded-byte"),
        "unexpected decoded ceiling error: {decoded_error}"
    );

    let instance_error = DicomReadBudget::try_new_with_max_instances(ParseBudget::DEFAULT, 1, 1, 0)
        .expect_err("zero candidate instances must be rejected");
    assert!(
        instance_error.to_string().contains("instance-count"),
        "unexpected instance ceiling error: {instance_error}"
    );
}

/// Both scanners admit n bytes at limit n and reject them at n - 1,
/// independent of the retained-study and decoded-image ceilings.
#[test]
fn named_scans_preserve_the_parser_byte_boundary() {
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let arrange = tracing::info_span!("arrange").entered();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("slice.dcm");
    let uid = "2.25.72001.1";
    super::support::write_stub_dicom(&path, "1.2.840.10008.5.1.4.1.1.2", uid);
    let bytes = std::fs::read(path).unwrap();
    let files = [("slice.dcm", bytes.as_slice())];
    let n = bytes.len();
    let [exact, short] = [n, n - 1].map(|limit| {
        DicomReadBudget::try_new(ParseBudget::new(limit, 100, 8), n, n)
            .expect("nonempty Part 10 file")
    });
    drop(arrange);

    let act = tracing::info_span!("act").entered();
    let results = [
        scan_dicom_part10_bytes_with_budget,
        scan_dicom_import_bytes_with_budget,
    ]
    .map(|scan| (scan(&files, &exact), scan(&files, &short)));
    let offered = bytes.clone();
    let allocated = offered.as_ptr();
    let owned = super::super::scan::scan_dicom_part10_owned_with_budget(
        vec![("slice.dcm".into(), offered)],
        &exact,
    )
    .expect("owned admission");
    drop(act);

    let _assert = tracing::info_span!("assert").entered();
    let retained = owned.metadata.slices[0]
        .part10_bytes
        .as_ref()
        .expect("original bytes");
    assert_eq!(retained, &bytes);
    assert_eq!(retained.as_ptr(), allocated);
    for (accepted, rejected) in results {
        let series = accepted.expect("the byte limit is inclusive");
        assert_eq!(series.num_slices, 1);
        let slice = &series.metadata.slices[0];
        assert_eq!(slice.sop_instance_uid.as_deref(), Some(uid));
        assert_eq!(slice.part10_bytes.as_deref(), Some(bytes.as_slice()));

        let error = rejected.expect_err("one excess byte must prevent admission");
        assert_eq!(error.to_string(), "DICOM input exceeds parse budget");
        assert_eq!(
            error.root_cause().to_string(),
            format!(
                "parse budget exceeded: DICOM encoded input declared {n}, limit {}",
                n - 1
            )
        );
    }
}
