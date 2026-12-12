//! Anonymization file roundtrip, statistics, and clean_private_tags tests.
//!
//! This file covers the file I/O roundtrip test, per-object statistics
//! tracking, UID cross-reference consistency, and the `clean_private_tags`
//! option behaviour.
//!
//! # Test Coverage Index (this file)
//! 1. anonymize_dicom_file_roundtrip_strips_patient_identifying_data
//! 2. anonymize_object_statistics_match_operations
//! 3. anonymize_object_uid_statistics
//! 4. anonymize_object_uid_cross_reference_consistency
//! 5. profile_mandated_removal_applies_when_clean_private_tags_is_skip
//! 6. clean_private_tags_true_removes_private_elements
//! 7. clean_private_tags_true_preserves_standard_elements
//! 8. private_tags_removed_equals_the_private_elements_the_output_lost
//! 9. private_tags_removed_credits_nothing_when_there_is_nothing_to_remove

use super::{generate_uid_from_hash, AnonymizationProfile, AnonymizeOptions, CleaningPolicy};
use ritk_dicom::dataset::{DataElement, DicomTag, PrimitiveValue, VR};
use ritk_dicom::dataset::{Dataset, DicomFile, FileMetaBuilder};

// ─── Helpers ──────────────────────────────────────────────────────────────────

/// Build a minimal, self-consistent `DicomFile` with:
/// - PatientName (0010,0010) PN "Doe^John"
/// - PatientID (0010,0020) LO "PAT001"
/// - PatientBirthDate (0010,0030) DA "19900101"
/// - InstitutionName (0008,0080) LO "General Hospital"
/// - AccessionNumber (0008,0050) SH "ACC123"
/// - SOPInstanceUID (0008,0018) UI "1.2.3.4.5"
/// - StudyInstanceUID (0020,000D) UI "1.2.3.4.6"
/// - SeriesInstanceUID (0020,000E) UI "1.2.3.4.7"
/// - SOPClassUID (0008,0016) UI "1.2.840.10008.5.1.4.1.1.2"
/// - Modality (0008,0060) CS "CT"
/// - Rows (0028,0010) US 512
/// - Columns (0028,0011) US 512
/// - PixelSpacing (0028,0030) DS "0.5\\0.5"
/// - ImagePositionPatient (0020,0032) DS "0\\0\\0"
/// - ImageOrientationPatient (0020,0037) DS "1\\0\\0\\0\\1\\0"
/// - SliceThickness (0018,0050) DS "1.0"
fn make_test_object() -> DicomFile {
    let mut obj = Dataset::new();
    obj.put(DataElement::new(
        DicomTag::new(0x0010, 0x0010),
        VR::PN,
        PrimitiveValue::from("Doe^John"),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0010, 0x0020),
        VR::LO,
        PrimitiveValue::from("PAT001"),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0010, 0x0030),
        VR::DA,
        PrimitiveValue::from("19900101"),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0008, 0x0080),
        VR::LO,
        PrimitiveValue::from("General Hospital"),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0008, 0x0050),
        VR::SH,
        PrimitiveValue::from("ACC123"),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0008, 0x0018),
        VR::UI,
        PrimitiveValue::from("1.2.3.4.5"),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0020, 0x000D),
        VR::UI,
        PrimitiveValue::from("1.2.3.4.6"),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0020, 0x000E),
        VR::UI,
        PrimitiveValue::from("1.2.3.4.7"),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0008, 0x0016),
        VR::UI,
        PrimitiveValue::from("1.2.840.10008.5.1.4.1.1.2"),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0008, 0x0060),
        VR::CS,
        PrimitiveValue::from("CT"),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0028, 0x0010),
        VR::US,
        PrimitiveValue::from(512u16),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0028, 0x0011),
        VR::US,
        PrimitiveValue::from(512u16),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0028, 0x0030),
        VR::DS,
        PrimitiveValue::from("0.5\\0.5"),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0020, 0x0032),
        VR::DS,
        PrimitiveValue::from("0\\0\\0"),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0020, 0x0037),
        VR::DS,
        PrimitiveValue::from("1\\0\\0\\0\\1\\0"),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0018, 0x0050),
        VR::DS,
        PrimitiveValue::from("1.0"),
    ));
    obj.with_meta(
        FileMetaBuilder::new()
            .media_storage_sop_class_uid("1.2.840.10008.5.1.4.1.1.2")
            .media_storage_sop_instance_uid("1.2.3.4.5")
            .transfer_syntax("1.2.840.10008.1.2.1"),
    )
    .expect("FileMetaBuilder must succeed for test fixture")
}

/// Count private elements (odd group, excluding the file meta group) in `object`.
///
/// Measuring the data set is what makes the reported count checkable against
/// what the object holds rather than against a second counter.
fn private_element_count(object: &DicomFile) -> usize {
    object
        .iter()
        .filter(|element| {
            let group = element.tag().group;
            group & 1 == 1 && group != 0x0002
        })
        .count()
}

/// Insert a synthetic private element at each of `tags`.
fn with_private_elements(object: &mut DicomFile, tags: impl IntoIterator<Item = DicomTag>) {
    for tag in tags {
        object.put(DataElement::new(
            tag,
            VR::LO,
            PrimitiveValue::from("vendor_payload"),
        ));
    }
}

// ─── anonymize_dicom_file (roundtrip with tempfile) ───────────────────────────

#[test]
fn anonymize_dicom_file_roundtrip_strips_patient_identifying_data() {
    let tmp = tempfile::tempdir().expect("tempdir must be creatable");
    let input_path = tmp.path().join("input.dcm");
    let output_path = tmp.path().join("output.dcm");
    make_test_object()
        .write_to_file(&input_path)
        .expect("test fixture must write to disk");
    super::anonymize_dicom_file(&input_path, &output_path, &AnonymizeOptions::default())
        .expect("anonymize_dicom_file must succeed");
    let result = ritk_dicom::dataset::DicomFile::open(&output_path)
        .expect("anonymized file must be readable");
    let name = result
        .element(DicomTag::new(0x0010, 0x0010))
        .expect("PatientName must exist in output")
        .to_str()
        .expect("must be string")
        .trim()
        .to_owned();
    assert_eq!(name, "ANONYMOUS", "PatientName roundtrip value mismatch");
    // InstitutionName must be absent.
    assert!(
        result.element(DicomTag::new(0x0008, 0x0080)).is_err(),
        "InstitutionName must be absent in anonymized output"
    );
    // Modality must be preserved.
    let modality = result
        .element(DicomTag::new(0x0008, 0x0060))
        .expect("Modality must exist in output")
        .to_str()
        .expect("must be string")
        .trim()
        .to_owned();
    assert_eq!(modality, "CT", "Modality must be preserved");
}

// ─── Statistics tracking ──────────────────────────────────────────────────────

#[test]
fn anonymize_object_statistics_match_operations() {
    let obj = make_test_object();
    let opts = AnonymizeOptions::default();
    let (_anon, result) =
        super::anonymize_object(obj, &opts).expect("anonymize_object must succeed");
    // Basic profile: at minimum, the test object has InstitutionName (Remove)
    // and several other tags that will be acted upon.
    assert!(
        result.tags_deleted > 0,
        "tags_deleted must be > 0 (InstitutionName, etc. are removed), got {}",
        result.tags_deleted
    );
    assert!(
        result.tags_zeroed > 0,
        "tags_zeroed must be > 0 (PatientName, PatientID, PatientBirthDate, AccessionNumber, etc.), got {}",
        result.tags_zeroed
    );
    assert_eq!(
        result.uids_remapped, 0,
        "uids_remapped must be 0 in Basic profile (no ReplaceUid actions)"
    );
}

#[test]
fn anonymize_object_uid_statistics() {
    let opts = AnonymizeOptions {
        profile: AnonymizationProfile::BasicReplaceUids,
        ..AnonymizeOptions::default()
    };
    let (_anon, result) =
        super::anonymize_object(make_test_object(), &opts).expect("anonymize_object must succeed");
    // Test object has SOPInstanceUID (0008,0018), StudyInstanceUID (0020,000D),
    // SeriesInstanceUID (0020,000E) — 3 UID elements that get ReplaceUid.
    assert_eq!(
        result.uids_remapped, 3,
        "uids_remapped must be 3 (SOPInstanceUID, StudyInstanceUID, SeriesInstanceUID), got {}",
        result.uids_remapped
    );
    assert_eq!(
        result.uid_map.len(),
        3,
        "uid_map must contain 3 entries, got {}",
        result.uid_map.len()
    );
    // All mapped UIDs must use 2.25. root.
    for (original, replacement) in &result.uid_map {
        assert!(
            replacement.starts_with("2.25."),
            "Mapped UID for {original} must use 2.25. root, got: {replacement}"
        );
    }
}

// ─── UID cross-reference consistency ──────────────────────────────────────────

#[test]
fn anonymize_object_uid_cross_reference_consistency() {
    let opts = AnonymizeOptions {
        profile: AnonymizationProfile::BasicReplaceUids,
        ..AnonymizeOptions::default()
    };
    let (_anon, result) =
        super::anonymize_object(make_test_object(), &opts).expect("anonymize_object must succeed");
    // The uid_map must contain mappings for the original UIDs in the test object.
    assert!(
        result.uid_map.contains_key("1.2.3.4.5"),
        "uid_map must contain mapping for original SOPInstanceUID"
    );
    assert!(
        result.uid_map.contains_key("1.2.3.4.6"),
        "uid_map must contain mapping for original StudyInstanceUID"
    );
    assert!(
        result.uid_map.contains_key("1.2.3.4.7"),
        "uid_map must contain mapping for original SeriesInstanceUID"
    );
    // Verify the hash function produces the same result as the map entries.
    let expected_sop = generate_uid_from_hash("1.2.3.4.5", &opts.uid_salt);
    assert_eq!(
        result.uid_map.get("1.2.3.4.5"),
        Some(&expected_sop),
        "uid_map entry for SOPInstanceUID must match generate_uid_from_hash output"
    );
}

// ─── clean_private_tags ──────────────────────────────────────────────────────

/// Private elements are removed by the profile itself (#1314): the Basic
/// profile mandates removal, so `clean_private_tags = Skip` no longer keeps
/// them. Table E.1-1 gives private attributes action X at the Basic level.
#[test]
fn profile_mandated_removal_applies_when_clean_private_tags_is_skip() {
    let mut obj = make_test_object();
    // Insert a synthetic private element: group 0x0009 (odd) is private.
    obj.put(DataElement::new(
        DicomTag::new(0x0009, 0x0010),
        VR::UT,
        PrimitiveValue::from("vendor_specific_data"),
    ));
    let opts = AnonymizeOptions {
        profile: AnonymizationProfile::Basic,
        clean_private_tags: CleaningPolicy::Skip,
        ..AnonymizeOptions::default()
    };
    let (anon, result) =
        super::anonymize_object(obj, &opts).expect("anonymize_object must succeed");
    assert!(
        anon.element(DicomTag::new(0x0009, 0x0010)).is_err(),
        "private tag (0009,0010) must be removed by the Basic profile itself"
    );
    assert_eq!(
        result.private_tags_removed, 1,
        "the removal must be credited to the run"
    );
}

/// `clean_private_tags = true` removes all private elements.
#[test]
fn clean_private_tags_true_removes_private_elements() {
    let mut obj = make_test_object();
    obj.put(DataElement::new(
        DicomTag::new(0x0009, 0x0010),
        VR::UT,
        PrimitiveValue::from("vendor_data"),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0019, 0x0010),
        VR::LO,
        PrimitiveValue::from("another_private"),
    ));
    let opts = AnonymizeOptions {
        profile: AnonymizationProfile::Basic,
        clean_private_tags: CleaningPolicy::Clean,
        ..AnonymizeOptions::default()
    };
    let (anon, result) = super::anonymize_object(obj, &opts).expect("anonymize_object");

    assert!(
        anon.element(DicomTag::new(0x0009, 0x0010)).is_err(),
        "private tag (0009,0010) must be removed when clean_private_tags=Clean"
    );
    assert!(
        anon.element(DicomTag::new(0x0019, 0x0010)).is_err(),
        "private tag (0019,0010) must be removed when clean_private_tags=Clean"
    );
    assert_eq!(
        result.private_tags_removed, 2,
        "AnonymizeResult.private_tags_removed must be 2"
    );
}

/// The reported private-tag count must equal the number of private elements the
/// output actually lost.
///
/// The comparison is against the output data set, not against a second counter:
/// a count taken from the candidates found rather than from the removals
/// performed would overstate de-identification, which is the one direction this
/// report must not err in.
#[test]
fn private_tags_removed_equals_the_private_elements_the_output_lost() {
    let mut obj = make_test_object();
    with_private_elements(
        &mut obj,
        [
            DicomTag::new(0x0009, 0x0010),
            DicomTag::new(0x0009, 0x1001),
            DicomTag::new(0x0019, 0x0010),
            DicomTag::new(0x0029, 0x1010),
        ],
    );
    let before = private_element_count(&obj);
    assert_eq!(before, 4, "the fixture must carry four private elements");

    let opts = AnonymizeOptions {
        profile: AnonymizationProfile::Basic,
        clean_private_tags: CleaningPolicy::Clean,
        ..AnonymizeOptions::default()
    };
    let (anon, result) =
        super::anonymize_object(obj, &opts).expect("anonymize_object must succeed");

    let after = private_element_count(&anon);
    assert_eq!(
        after, 0,
        "every private element must be absent from the output"
    );
    assert_eq!(
        result.private_tags_removed,
        before - after,
        "the report must credit exactly the private elements the output lost"
    );
}

/// An object holding no private elements must credit no removals: the
/// count is taken from the removals performed, never from a survey, so a
/// run over an already-clean object reports zero.
#[test]
fn private_tags_removed_credits_nothing_when_there_is_nothing_to_remove() {
    let obj = make_test_object();
    assert_eq!(
        private_element_count(&obj),
        0,
        "the fixture must carry no private elements"
    );

    let opts = AnonymizeOptions {
        profile: AnonymizationProfile::Basic,
        clean_private_tags: CleaningPolicy::Skip,
        ..AnonymizeOptions::default()
    };
    let (anon, result) =
        super::anonymize_object(obj, &opts).expect("anonymize_object must succeed");

    assert_eq!(private_element_count(&anon), 0);
    assert_eq!(
        result.private_tags_removed, 0,
        "the report must credit no removal when nothing was removed"
    );
}

/// Standard (even-group) elements must not be removed by `clean_private_tags`.
#[test]
fn clean_private_tags_true_preserves_standard_elements() {
    let obj = make_test_object();
    let opts = AnonymizeOptions {
        profile: AnonymizationProfile::Basic,
        clean_private_tags: CleaningPolicy::Clean,
        ..AnonymizeOptions::default()
    };
    let (anon, _result) =
        super::anonymize_object(obj, &opts).expect("anonymize_object must succeed");
    // PatientName (0010,0010) is an even-group tag, anonymized to ANONYMOUS
    let name = anon
        .element(DicomTag::new(0x0010, 0x0010))
        .expect("PatientName must exist in output after clean_private_tags")
        .to_str()
        .expect("must be string")
        .trim()
        .to_owned();
    assert_eq!(
        name, "ANONYMOUS",
        "PatientName must be anonymized, not removed"
    );
}
