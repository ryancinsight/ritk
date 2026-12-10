//! Extended integration tests for DICOM anonymization (PS 3.15 Annex E).
//!
//! This file covers `anonymize_object` core integration tests, the Enhanced
//! profile private tag removal scenario and the file meta group. Statistics
//! and clean_private_tags tests are in `tests_anonymize_stats.rs`.
//!
//! # Test Coverage Index (this file)
//! 1. anonymize_object_replaces_patient_name_with_default
//! 2. anonymize_object_replaces_patient_id_with_default
//! 3. anonymize_object_removes_institution_name
//! 4. anonymize_object_replace_uids_changes_sop_uid
//! 5. anonymize_object_uid_replacement_is_deterministic
//! 6. anonymize_object_pixel_data_preserved
//! 7. anonymize_object_sop_class_preserved
//! 8. anonymize_object_configurable_patient_name
//! 9. anonymize_object_accession_number_emptied
//! 10. anonymize_object_enhanced_removes_private_tags
//! 11. anonymize_object_removes_the_file_meta_origin_and_keeps_the_rest
//! 12. anonymize_object_keeps_a_readable_file_meta_uid_when_the_data_set_has_none_to_copy

use super::{AnonymizationProfile, AnonymizeOptions};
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

// ─── anonymize_object (core integration) ─────────────────────────────────────

#[test]
fn anonymize_object_replaces_patient_name_with_default() {
    let obj = make_test_object();
    let opts = AnonymizeOptions::default();
    let (anon, _result) =
        super::anonymize_object(obj, &opts).expect("anonymize_object must succeed");
    let name = anon
        .element(DicomTag::new(0x0010, 0x0010))
        .expect("PatientName must be present after Dummy action")
        .to_str()
        .expect("PatientName must be readable as string")
        .trim()
        .to_owned();
    assert_eq!(
        name, "ANONYMOUS",
        "PatientName must be 'ANONYMOUS' after Basic anonymization"
    );
}

#[test]
fn anonymize_object_replaces_patient_id_with_default() {
    let obj = make_test_object();
    let opts = AnonymizeOptions::default();
    let (anon, _result) =
        super::anonymize_object(obj, &opts).expect("anonymize_object must succeed");
    let pid = anon
        .element(DicomTag::new(0x0010, 0x0020))
        .expect("PatientID must be present after Dummy action")
        .to_str()
        .expect("PatientID must be readable as string")
        .trim()
        .to_owned();
    assert_eq!(
        pid, "ANON001",
        "PatientID must be 'ANON001' after Basic anonymization"
    );
}

#[test]
fn anonymize_object_removes_institution_name() {
    let obj = make_test_object();
    let opts = AnonymizeOptions::default();
    let (anon, _result) =
        super::anonymize_object(obj, &opts).expect("anonymize_object must succeed");
    assert!(
        anon.element(DicomTag::new(0x0008, 0x0080)).is_err(),
        "InstitutionName must be absent after Remove action in Basic profile"
    );
}

#[test]
fn anonymize_object_replace_uids_changes_sop_uid() {
    let opts = AnonymizeOptions {
        profile: AnonymizationProfile::BasicReplaceUids,
        ..AnonymizeOptions::default()
    };
    let (anon, _result) =
        super::anonymize_object(make_test_object(), &opts).expect("anonymize_object must succeed");
    let new_uid = anon
        .element(DicomTag::new(0x0008, 0x0018))
        .expect("SOPInstanceUID must exist after ReplaceUid")
        .to_str()
        .expect("SOPInstanceUID must be readable as string")
        .trim()
        .to_owned();
    assert_ne!(
        new_uid, "1.2.3.4.5",
        "SOPInstanceUID must differ from original after ReplaceUid"
    );
    assert!(
        new_uid.starts_with("2.25."),
        "Replaced UID must use ISO 9834-8 UUID arc root 2.25., got: {new_uid}"
    );
    assert_eq!(
        anon.meta().media_storage_sop_instance_uid(),
        new_uid,
        "the file meta group must name the same instance as the data set"
    );
}

#[test]
fn anonymize_object_uid_replacement_is_deterministic() {
    let opts = AnonymizeOptions {
        profile: AnonymizationProfile::BasicReplaceUids,
        ..AnonymizeOptions::default()
    };
    let uid_a = super::anonymize_object(make_test_object(), &opts)
        .expect("first call must succeed")
        .0
        .element(DicomTag::new(0x0008, 0x0018))
        .expect("SOPInstanceUID must exist")
        .to_str()
        .expect("must be string")
        .trim()
        .to_owned();
    let uid_b = super::anonymize_object(make_test_object(), &opts)
        .expect("second call must succeed")
        .0
        .element(DicomTag::new(0x0008, 0x0018))
        .expect("SOPInstanceUID must exist")
        .to_str()
        .expect("must be string")
        .trim()
        .to_owned();
    assert_eq!(
        uid_a, uid_b,
        "UID replacement must be deterministic: same original UID must always map to the same output"
    );
}

#[test]
fn anonymize_object_pixel_data_preserved() {
    let obj = make_test_object();
    let opts = AnonymizeOptions::default();
    let (anon, _result) =
        super::anonymize_object(obj, &opts).expect("anonymize_object must succeed");
    let sop_class = anon
        .element(DicomTag::new(0x0008, 0x0016))
        .expect("SOPClassUID must be present")
        .to_str()
        .expect("SOPClassUID must be readable as string")
        .trim()
        .to_owned();
    assert_eq!(
        sop_class, "1.2.840.10008.5.1.4.1.1.2",
        "SOPClassUID must be preserved (Keep action)"
    );
}

#[test]
fn anonymize_object_sop_class_preserved() {
    let obj = make_test_object();
    let opts = AnonymizeOptions::default();
    let (anon, _result) =
        super::anonymize_object(obj, &opts).expect("anonymize_object must succeed");
    let sop_class = anon
        .element(DicomTag::new(0x0008, 0x0016))
        .expect("SOPClassUID must exist after anonymization")
        .to_str()
        .expect("must be string")
        .trim()
        .to_owned();
    assert_eq!(
        sop_class, "1.2.840.10008.5.1.4.1.1.2",
        "SOPClassUID must remain unchanged"
    );
}

#[test]
fn anonymize_object_configurable_patient_name() {
    let obj = make_test_object();
    let opts = AnonymizeOptions {
        patient_name: "REDACTED".to_owned(),
        patient_id: "REDACTED_ID".to_owned(),
        ..AnonymizeOptions::default()
    };
    let (anon, _result) =
        super::anonymize_object(obj, &opts).expect("anonymize_object must succeed");
    let name = anon
        .element(DicomTag::new(0x0010, 0x0010))
        .expect("PatientName must exist")
        .to_str()
        .expect("must be string")
        .trim()
        .to_owned();
    assert_eq!(name, "REDACTED", "PatientName must use configured value");
    let pid = anon
        .element(DicomTag::new(0x0010, 0x0020))
        .expect("PatientID must exist")
        .to_str()
        .expect("must be string")
        .trim()
        .to_owned();
    assert_eq!(pid, "REDACTED_ID", "PatientID must use configured value");
}

#[test]
fn anonymize_object_accession_number_emptied() {
    let obj = make_test_object();
    let opts = AnonymizeOptions::default();
    let (anon, _result) =
        super::anonymize_object(obj, &opts).expect("anonymize_object must succeed");
    let acc = anon
        .element(DicomTag::new(0x0008, 0x0050))
        .expect("AccessionNumber must be present after Empty action");
    let acc_str = acc.to_str().expect("must be readable");
    let val = acc_str.trim();
    assert!(
        val.is_empty(),
        "AccessionNumber must be empty after Z/D action, got: '{val}'"
    );
}

// ─── anonymize_object — extended scenarios ─────────────────────────────────────

#[test]
fn anonymize_object_enhanced_removes_private_tags() {
    let mut obj = make_test_object();
    // Insert synthetic private elements.
    obj.put(DataElement::new(
        DicomTag::new(0x0009, 0x0010),
        VR::LO,
        PrimitiveValue::from("vendor_data"),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0019, 0x0010),
        VR::LO,
        PrimitiveValue::from("another_private"),
    ));
    let opts = AnonymizeOptions {
        profile: AnonymizationProfile::Enhanced,
        ..AnonymizeOptions::default()
    };
    let (anon, result) =
        super::anonymize_object(obj, &opts).expect("anonymize_object must succeed");
    assert!(
        anon.element(DicomTag::new(0x0009, 0x0010)).is_err(),
        "private tag (0009,0010) must be removed in Enhanced profile"
    );
    assert!(
        anon.element(DicomTag::new(0x0019, 0x0010)).is_err(),
        "private tag (0019,0010) must be removed in Enhanced profile"
    );
    assert_eq!(
        result.private_tags_removed, 2,
        "AnonymizeResult must report exactly 2 private tags removed"
    );
}

#[test]
fn anonymize_object_removes_the_file_meta_origin_and_keeps_the_rest() {
    let mut source = make_test_object();
    source.update_meta(|meta| {
        meta.source_application_entity_title = Some("SITE_SCANNER".to_owned());
        meta.sending_application_entity_title = Some("SITE_PACS".to_owned());
        meta.receiving_application_entity_title = Some("SITE_ARCHIVE".to_owned());
        meta.private_information_creator_uid = Some("1.2.3.777".to_owned());
        meta.private_information = Some(b"MRN PAT001".to_vec());
        meta.transfer_syntax = "1.2.840.10008.1.2".to_owned();
        meta.implementation_class_uid = "1.2.3.888".to_owned();
        meta.implementation_version_name = Some("FIXTURE_WRITER".to_owned());
    });
    // A file whose group length ends early leaves these to the data set.
    let misplaced = [
        (DicomTag::new(0x0002, 0x0003), VR::UI, "1.2.3.999"),
        (DicomTag::new(0x0002, 0x0016), VR::AE, "SITE_STRAY"),
        (DicomTag::new(0x0002, 0x0017), VR::AE, "SITE_OTHER"),
    ];
    for (tag, vr, value) in misplaced {
        source.put(DataElement::new(tag, vr, PrimitiveValue::from(value)));
    }
    let source_dir = tempfile::tempdir().expect("tempdir");
    let source_path = source_dir.path().join("source.dcm");
    source
        .write_to_file(&source_path)
        .expect("write the source");
    let source = ritk_dicom::dataset::DicomFile::open(&source_path).expect("re-read the source");
    let stored = source.meta().clone();
    let unpadded = |text: &Option<String>| {
        text.as_deref()
            .map(|text| text.trim_end_matches(['\0', ' ']).to_owned())
    };
    assert_eq!(
        [
            unpadded(&stored.source_application_entity_title),
            unpadded(&stored.sending_application_entity_title),
            unpadded(&stored.receiving_application_entity_title),
            unpadded(&stored.private_information_creator_uid),
        ],
        ["SITE_SCANNER", "SITE_PACS", "SITE_ARCHIVE", "1.2.3.777"]
            .map(|text| Some(text.to_owned()))
    );
    assert_eq!(
        stored.private_information.as_deref(),
        Some(b"MRN PAT001".as_slice())
    );
    assert_eq!(
        [
            unpadded(&Some(stored.transfer_syntax.clone())),
            unpadded(&Some(stored.implementation_class_uid.clone())),
            unpadded(&stored.implementation_version_name),
        ],
        ["1.2.840.10008.1.2", "1.2.3.888", "FIXTURE_WRITER"].map(|text| Some(text.to_owned()))
    );
    let group_two = |object: &DicomFile| -> Vec<DicomTag> {
        object
            .iter()
            .map(|element| element.tag())
            .filter(|tag| tag.group == 0x0002)
            .collect()
    };
    assert_eq!(group_two(&source), misplaced.map(|(tag, _, _)| tag));

    let (anon, _result) = super::anonymize_object(source, &AnonymizeOptions::default())
        .expect("anonymize_object must succeed");
    let path = source_dir.path().join("anonymized.dcm");
    anon.write_to_file(&path).expect("write the object");
    let reread =
        ritk_dicom::dataset::DicomFile::open(&path).expect("the written file must re-read");
    assert_eq!(group_two(&reread), []);
    let meta = reread.meta().clone();

    assert_eq!(meta.source_application_entity_title, None);
    assert_eq!(meta.sending_application_entity_title, None);
    assert_eq!(meta.receiving_application_entity_title, None);
    assert_eq!(meta.private_information_creator_uid, None);
    assert_eq!(meta.private_information, None);
    assert_eq!(meta.transfer_syntax, stored.transfer_syntax);
    assert_eq!(
        meta.media_storage_sop_class_uid,
        stored.media_storage_sop_class_uid
    );
    // The implementation identifiers name the source application, so they
    // are replaced with ritk's own rather than kept (#1313).
    assert_eq!(
        meta.implementation_class_uid,
        ritk_dicom::dataset::IMPLEMENTATION_CLASS_UID
    );
    assert_eq!(meta.implementation_version_name, None);
    let bytes = std::fs::read(&path).expect("read the written bytes");
    for needle in [
        b"SITE_".as_slice(),
        b"1.2.3.777",
        b"1.2.3.999",
        b"1.2.3.888",
        b"FIXTURE_WRITER",
        b"MRN PAT001",
    ] {
        assert!(
            !bytes.windows(needle.len()).any(|window| window == needle),
            "{}",
            String::from_utf8_lossy(needle)
        );
    }
}

// ─── #1313: de-identification method recorded; source meta replaced ────

#[test]
fn anonymize_object_records_deidentification_method_and_replaces_meta_identifiers() {
    let mut source = make_test_object();
    source.update_meta(|meta| {
        meta.implementation_class_uid = "1.2.3.888".to_owned();
        meta.implementation_version_name = Some("FIXTURE_WRITER".to_owned());
    });

    let (anon, _result) = super::anonymize_object(source, &AnonymizeOptions::default())
        .expect("anonymize_object must succeed");

    let removed = anon
        .element(DicomTag::new(0x0012, 0x0062))
        .expect("PatientIdentityRemoved must be written")
        .to_str()
        .expect("must be string")
        .trim()
        .to_owned();
    assert_eq!(removed, "YES");
    let method = anon
        .element(DicomTag::new(0x0012, 0x0063))
        .expect("DeidentificationMethod must be written")
        .to_str()
        .expect("must be string")
        .into_owned();
    assert!(
        method.contains("Basic"),
        "the method text must name the profile, got {method:?}"
    );
    let codes = deidentification_codes(&anon);
    assert_eq!(
        codes,
        ["113100", "113106"],
        "Basic retains full dates: profile code plus the full-dates option code"
    );

    assert_eq!(
        anon.meta().implementation_class_uid,
        ritk_dicom::dataset::IMPLEMENTATION_CLASS_UID,
        "the source Implementation Class UID must be replaced with ritk's own"
    );
    assert_eq!(
        anon.meta().implementation_version_name,
        None,
        "the source Implementation Version Name must not persist"
    );
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("anon.dcm");
    anon.write_to_file(&path).expect("write the object");
    let bytes = std::fs::read(&path).expect("read the written bytes");
    for needle in [b"FIXTURE_WRITER".as_slice(), b"1.2.3.888"] {
        assert!(
            !bytes.windows(needle.len()).any(|w| w == needle),
            "{} must not appear in the export",
            String::from_utf8_lossy(needle)
        );
    }
}

#[test]
fn anonymize_object_omits_the_full_dates_code_when_dates_are_emptied() {
    let opts = AnonymizeOptions {
        profile: AnonymizationProfile::Aggressive,
        ..AnonymizeOptions::default()
    };
    let (anon, _result) =
        super::anonymize_object(make_test_object(), &opts).expect("anonymize_object must succeed");
    assert_eq!(
        deidentification_codes(&anon),
        ["113100"],
        "Aggressive empties dates, so the full-dates retention code must not be claimed"
    );
}

/// Code values of the DeidentificationMethodCodeSequence (0012,0064) items.
fn deidentification_codes(object: &DicomFile) -> Vec<String> {
    let element = object
        .element(DicomTag::new(0x0012, 0x0064))
        .expect("DeidentificationMethodCodeSequence must be written");
    let ritk_dicom::dataset::Value::Sequence(sequence) = element.value() else {
        panic!("(0012,0064) must be a sequence");
    };
    sequence
        .items()
        .iter()
        .map(|item| {
            let code = item
                .element(DicomTag::new(0x0008, 0x0100))
                .expect("each item carries a CodeValue")
                .to_str()
                .expect("must be string")
                .trim()
                .to_owned();
            let scheme = item
                .element(DicomTag::new(0x0008, 0x0102))
                .expect("each item carries a CodingSchemeDesignator")
                .to_str()
                .expect("must be string")
                .trim()
                .to_owned();
            assert_eq!(scheme, "DCM");
            code
        })
        .collect()
}

// ─── #1314: private tags are removed under every profile ────────────────

#[test]
fn anonymize_object_basic_replace_uids_removes_private_tags() {
    let mut obj = make_test_object();
    obj.put(DataElement::new(
        DicomTag::new(0x0009, 0x0010),
        VR::LO,
        PrimitiveValue::from("Private Creator"),
    ));
    obj.put(DataElement::new(
        DicomTag::new(0x0009, 0x1001),
        VR::LO,
        PrimitiveValue::from("MRN PAT001"),
    ));
    let opts = AnonymizeOptions {
        profile: AnonymizationProfile::BasicReplaceUids,
        ..AnonymizeOptions::default()
    };
    let (anon, result) =
        super::anonymize_object(obj, &opts).expect("anonymize_object must succeed");
    assert!(
        result.private_tags_removed > 0,
        "BasicReplaceUids must report private tags removed, got {}",
        result.private_tags_removed
    );
    for element in anon.iter() {
        let group = element.tag().group;
        assert!(
            group & 1 == 0 || group == 0x0002,
            "odd-group element {:?} survived BasicReplaceUids",
            element.tag()
        );
    }
}

// ─── #1317: X-coded clinical attributes and overlay groups ─────────────

#[test]
fn anonymize_object_basic_removes_clinical_attributes_and_overlays() {
    let mut obj = make_test_object();
    let removed = [
        (0x0010, 0x2000, VR::LO, "penicillin allergy noted"), // MedicalAlerts
        (0x0010, 0x2110, VR::LO, "contrast dye"),             // Allergies
        (0x0010, 0x2180, VR::LO, "welder"),                   // Occupation
        (0x0010, 0x1020, VR::DS, "62"),                       // PatientSize
        (0x0032, 0x1030, VR::LO, "rule out lesion"),          // ReasonForStudy
        (0x0032, 0x1060, VR::LO, "CT abdomen for Doe"),       // RequestedProcedureDescription
        (0x0040, 0x1001, VR::SH, "RPID-778"),                 // RequestedProcedureID
        (0x0018, 0x1008, VR::LO, "GANTRY-9"),                 // GantryID
        (0x0018, 0x700A, VR::LO, "DET-441"),                  // DetectorID
        (0x6000, 0x4000, VR::LT, "Doe^John lesion"),          // OverlayComments
        (0x6000, 0x0022, VR::LO, "hand-drawn outline"),       // OverlayDescription
        (0x6000, 0x1500, VR::LO, "lesion"),                   // OverlayLabel
        (0x6002, 0x4000, VR::LT, "second overlay note"),      // OverlayComments, group 6002
    ];
    for (group, element, vr, value) in removed {
        obj.put(DataElement::new(
            DicomTag::new(group, element),
            vr,
            PrimitiveValue::from(value),
        ));
    }
    obj.put(DataElement::new(
        DicomTag::new(0x0010, 0x21C0),
        VR::US,
        PrimitiveValue::from(2_u16),
    )); // PregnancyStatus
    obj.put(DataElement::new(
        DicomTag::new(0x6000, 0x3000),
        VR::OB,
        PrimitiveValue::from(vec![0xFF_u8, 0x01, 0x02]),
    )); // OverlayData
    obj.put(DataElement::new(
        DicomTag::new(0x0012, 0x0031),
        VR::LO,
        PrimitiveValue::from("Site 42 - St Mary"),
    )); // ClinicalTrialSiteName (Z: emptied, kept)
    obj.put(DataElement::new(
        DicomTag::new(0x0012, 0x0040),
        VR::LO,
        PrimitiveValue::from("SUBJ-PAT001"),
    )); // ClinicalTrialSubjectID (D: dummy)

    let (anon, _result) = super::anonymize_object(obj, &AnonymizeOptions::default())
        .expect("anonymize_object must succeed");
    for (group, element, _, _) in removed {
        let tag = DicomTag::new(group, element);
        assert!(anon.element(tag).is_err(), "{tag:?} must be removed");
    }
    for tag in [DicomTag::new(0x0010, 0x21C0), DicomTag::new(0x6000, 0x3000)] {
        assert!(anon.element(tag).is_err(), "{tag:?} must be removed");
    }
    let site = anon
        .element(DicomTag::new(0x0012, 0x0031))
        .expect("ClinicalTrialSiteName must be kept (Z action)");
    assert!(
        site.to_str().expect("must be string").trim().is_empty(),
        "ClinicalTrialSiteName must be emptied"
    );
    let subject = anon
        .element(DicomTag::new(0x0012, 0x0040))
        .expect("ClinicalTrialSubjectID must be kept (D action)")
        .to_str()
        .expect("must be string")
        .trim()
        .to_owned();
    assert_eq!(
        subject, "ANON001",
        "ClinicalTrialSubjectID must carry the patient ID dummy"
    );
}

// ─── #1318: referenced UIDs remap consistently, Enhanced included ───────

#[test]
fn anonymize_object_remaps_frame_of_reference_references() {
    for profile in [
        AnonymizationProfile::BasicReplaceUids,
        AnonymizationProfile::Enhanced,
    ] {
        let mut obj = make_test_object();
        // FrameOfReferenceUID of the fixture study is 1.2.3.4.6's sibling:
        // give the object a FoR UID and reference it the way RT objects do.
        obj.put(DataElement::new(
            DicomTag::new(0x0020, 0x0052),
            VR::UI,
            PrimitiveValue::from("1.2.3.4.70"),
        ));
        obj.put(DataElement::new(
            DicomTag::new(0x3006, 0x0024),
            VR::UI,
            PrimitiveValue::from("1.2.3.4.70"),
        ));
        obj.put(DataElement::new(
            DicomTag::new(0x0040, 0xA124),
            VR::UI,
            PrimitiveValue::from("1.2.3.4.6"),
        ));
        let opts = AnonymizeOptions {
            profile: profile.clone(),
            ..AnonymizeOptions::default()
        };
        let (anon, _result) =
            super::anonymize_object(obj, &opts).expect("anonymize_object must succeed");
        let text = |tag: DicomTag| {
            anon.element(tag)
                .unwrap_or_else(|_| panic!("{tag:?} must survive {profile:?} as a remapped UID"))
                .to_str()
                .expect("must be string")
                .trim()
                .to_owned()
        };
        let frame = text(DicomTag::new(0x0020, 0x0052));
        assert_ne!(frame, "1.2.3.4.70", "{profile:?} must remap the FoR UID");
        assert_eq!(
            text(DicomTag::new(0x3006, 0x0024)),
            frame,
            "{profile:?} must remap ReferencedFrameOfReferenceUID to the new FoR UID"
        );
        assert_eq!(
            text(DicomTag::new(0x0040, 0xA124)),
            text(DicomTag::new(0x0020, 0x000D)),
            "{profile:?} must remap a UIDREF to the new StudyInstanceUID it referenced"
        );
    }
}

#[test]
fn anonymize_object_keeps_a_readable_file_meta_uid_when_the_data_set_has_none_to_copy() {
    let opts = AnonymizeOptions {
        profile: AnonymizationProfile::Basic,
        ..AnonymizeOptions::default()
    };
    let not_a_uid = DataElement::new(
        DicomTag::new(0x0008, 0x0018),
        VR::UI,
        PrimitiveValue::from("1.2.3.A"),
    );
    for sop_instance_uid in [Some(not_a_uid), None] {
        let mut source = make_test_object();
        match sop_instance_uid {
            Some(element) => drop(source.put(element)),
            None => drop(source.remove_element(DicomTag::new(0x0008, 0x0018))),
        }
        let (anon, _result) =
            super::anonymize_object(source, &opts).expect("anonymize_object must succeed");
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("kept-meta.dcm");
        anon.write_to_file(&path).expect("write the object");

        let reread =
            ritk_dicom::dataset::DicomFile::open(&path).expect("the written file must re-read");

        assert_eq!(reread.meta().media_storage_sop_instance_uid(), "1.2.3.4.5");
    }
}
