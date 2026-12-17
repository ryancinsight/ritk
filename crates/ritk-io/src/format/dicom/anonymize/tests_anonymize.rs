//! Unit tests for DICOM anonymization (PS 3.15 Annex E).
//!
//! This file covers profile tag-action verification and UID hash generation.
//! Integration tests for `anonymize_object` and related functions are in
//! `tests_anonymize_extended.rs`.
//!
//! # Test Coverage Index (this file)
//! 1. profile_basic_has_patient_name_dummy
//! 2. profile_basic_has_patient_id_dummy
//! 3. profile_basic_has_institution_name_remove
//! 4. profile_basic_has_patient_birth_date_empty
//! 5. profile_basic_minimum_tag_count
//! 6. profile_basic_covers_all_required_demographic_removes
//! 7. profile_basic_replace_uids_includes_sop_instance_uid
//! 8. profile_basic_replace_uids_includes_all_uids
//! 9. profile_basic_replace_uids_retains_basic_actions
//! 10. profile_aggressive_includes_study_date_empty
//! 11. profile_aggressive_includes_all_date_fields
//! 12. profile_aggressive_includes_all_time_fields
//! 13. profile_aggressive_includes_protocol_name_remove
//! 14. profile_enhanced_includes_basic_actions
//! 15. profile_enhanced_has_derivation_description_remove
//! 16. profile_enhanced_removes_private_tags_by_default
//! 17. generate_uid_hash_is_deterministic
//! 18. generate_uid_hash_changes_with_input
//! 19. generate_uid_hash_output_format_is_valid_dicom_uid
//! 20. generate_uid_hash_salt_differentiates_same_original
//! 21. generate_uid_hash_uses_sha256_2_25_root

use super::{generate_uid_from_hash, AnonymizationProfile, TagAction};
use ritk_dicom::dataset::DicomTag;

// ─── Helpers ──────────────────────────────────────────────────────────────────

/// Return the action for `tag` within `actions`, or `None` if absent.
fn find_action(actions: &[(DicomTag, TagAction)], tag: DicomTag) -> Option<TagAction> {
    actions
        .iter()
        .find(|(t, _)| *t == tag)
        .copied()
        .map(|(_, a)| a)
}

// ─── Profile: Basic ───────────────────────────────────────────────────────────

#[test]
fn profile_basic_has_patient_name_dummy() {
    let actions = AnonymizationProfile::Basic.tag_actions();
    assert_eq!(
        find_action(&actions, DicomTag::new(0x0010, 0x0010)),
        Some(TagAction::Dummy),
        "PatientName (0010,0010) must map to Dummy in Basic profile"
    );
}

#[test]
fn profile_basic_has_patient_id_dummy() {
    let actions = AnonymizationProfile::Basic.tag_actions();
    assert_eq!(
        find_action(&actions, DicomTag::new(0x0010, 0x0020)),
        Some(TagAction::Dummy),
        "PatientID (0010,0020) must map to Dummy in Basic profile"
    );
}

#[test]
fn profile_basic_has_institution_name_remove() {
    let actions = AnonymizationProfile::Basic.tag_actions();
    assert_eq!(
        find_action(&actions, DicomTag::new(0x0008, 0x0080)),
        Some(TagAction::Remove),
        "InstitutionName (0008,0080) must map to Remove in Basic profile"
    );
}

#[test]
fn profile_basic_has_patient_birth_date_empty() {
    let actions = AnonymizationProfile::Basic.tag_actions();
    assert_eq!(
        find_action(&actions, DicomTag::new(0x0010, 0x0030)),
        Some(TagAction::Empty),
        "PatientBirthDate (0010,0030) must map to Empty in Basic profile"
    );
}

#[test]
fn profile_basic_minimum_tag_count() {
    let actions = AnonymizationProfile::Basic.tag_actions();
    assert!(
        actions.len() >= 60,
        "Basic profile must cover at least 60 tags (PS 3.15 Annex E), got {}",
        actions.len()
    );
}

#[test]
fn profile_basic_covers_all_required_demographic_removes() {
    let actions = AnonymizationProfile::Basic.tag_actions();
    let remove_tags = [
        (DicomTag::new(0x0010, 0x1010), "PatientAge"),
        (DicomTag::new(0x0010, 0x1030), "PatientWeight"),
        (DicomTag::new(0x0010, 0x1000), "OtherPatientIDs"),
        (DicomTag::new(0x0010, 0x1040), "PatientAddress"),
        (DicomTag::new(0x0010, 0x2154), "PatientTelephoneNumbers"),
        (DicomTag::new(0x0008, 0x0080), "InstitutionName"),
        (DicomTag::new(0x0008, 0x0081), "InstitutionAddress"),
        (DicomTag::new(0x0008, 0x1010), "StationName"),
        (DicomTag::new(0x0008, 0x1070), "OperatorsName"),
        (DicomTag::new(0x0008, 0x1050), "PerformingPhysicianName"),
        (
            DicomTag::new(0x0008, 0x1060),
            "NameOfPhysiciansReadingStudy",
        ),
        (DicomTag::new(0x0018, 0x1000), "DeviceSerialNumber"),
        (DicomTag::new(0x0018, 0x1002), "DeviceUID"),
        (DicomTag::new(0x0020, 0x4000), "ImageComments"),
        (DicomTag::new(0x0028, 0x4000), "ImagePresentationComments"),
        (DicomTag::new(0x0040, 0x0275), "RequestAttributeSequence"),
        (DicomTag::new(0x0400, 0x0100), "DigitalSignatureUID"),
        (DicomTag::new(0xFFFA, 0xFFFA), "DigitalSignaturesSequence"),
        (DicomTag::new(0xFFFC, 0xFFFC), "EncryptedAttributesSequence"),
    ];
    for (tag, name) in remove_tags {
        let action = find_action(&actions, tag);
        assert!(
            matches!(action, Some(TagAction::Remove)),
            "{name} ({tag:?}) must map to Remove in Basic profile, got {action:?}"
        );
    }
}

// ─── Profile: BasicReplaceUids ────────────────────────────────────────────────

#[test]
fn profile_basic_replace_uids_includes_sop_instance_uid() {
    let actions = AnonymizationProfile::BasicReplaceUids.tag_actions();
    assert_eq!(
        find_action(&actions, DicomTag::new(0x0008, 0x0018)),
        Some(TagAction::ReplaceUid),
        "SOPInstanceUID (0008,0018) must map to ReplaceUid in BasicReplaceUids"
    );
}

#[test]
fn profile_basic_replace_uids_includes_all_uids() {
    let actions = AnonymizationProfile::BasicReplaceUids.tag_actions();
    let uid_tags = [
        (DicomTag::new(0x0020, 0x000D), "StudyInstanceUID"),
        (DicomTag::new(0x0020, 0x000E), "SeriesInstanceUID"),
        (DicomTag::new(0x0008, 0x0018), "SOPInstanceUID"),
        (DicomTag::new(0x0020, 0x0052), "FrameOfReferenceUID"),
        (DicomTag::new(0x0008, 0x1155), "ReferencedSOPInstanceUID"),
        (DicomTag::new(0x0008, 0x0019), "SourceImageSequence"),
    ];
    for (tag, name) in uid_tags {
        assert_eq!(
            find_action(&actions, tag),
            Some(TagAction::ReplaceUid),
            "{name} ({tag:?}) must map to ReplaceUid in BasicReplaceUids"
        );
    }
}

/// UID attributes Basic removes but a UID-replacing profile remaps instead:
/// the later UID entry supersedes the Basic removal.
const SUPERSEDED_BY_UID_REMAP: [DicomTag; 4] = [
    DicomTag::new(0x0018, 0x1002),
    DicomTag::new(0x0020, 0x0200),
    DicomTag::new(0x0088, 0x0140),
    DicomTag::new(0x0400, 0x0100),
];

/// Whether a UID-replacing profile remaps `tag` where Basic does not: the
/// superseded removals above, and the U-coded Table E.1-1 rows Basic keeps
/// (Retain UIDs Option).
fn remapped_beyond_basic(tag: DicomTag) -> bool {
    SUPERSEDED_BY_UID_REMAP.contains(&tag)
        || super::profile::table::rows()
            .any(|row| row.tag == tag && row.code == super::profile::table::BasicCode::U)
}

#[test]
fn profile_basic_replace_uids_retains_basic_actions() {
    let basic = AnonymizationProfile::Basic.tag_actions();
    let replace = AnonymizationProfile::BasicReplaceUids.tag_actions();
    // Every tag from Basic must appear in BasicReplaceUids with the same
    // action, except the superseded UID attributes, which remap.
    for (tag, expected_action) in basic {
        let expected = if remapped_beyond_basic(tag) {
            TagAction::ReplaceUid
        } else {
            expected_action
        };
        assert_eq!(
            find_action(&replace, tag),
            Some(expected),
            "BasicReplaceUids must contain all Basic actions; missing {tag:?}"
        );
    }
}

// ─── Profile: Aggressive ─────────────────────────────────────────────────────

#[test]
fn profile_aggressive_includes_study_date_empty() {
    let actions = AnonymizationProfile::Aggressive.tag_actions();
    assert_eq!(
        find_action(&actions, DicomTag::new(0x0008, 0x0020)),
        Some(TagAction::Empty),
        "StudyDate (0008,0020) must map to Empty in Aggressive"
    );
}

#[test]
fn profile_aggressive_includes_all_date_fields() {
    let actions = AnonymizationProfile::Aggressive.tag_actions();
    let date_tags = [
        (DicomTag::new(0x0008, 0x0020), "StudyDate"),
        (DicomTag::new(0x0008, 0x0021), "SeriesDate"),
        (DicomTag::new(0x0008, 0x0022), "AcquisitionDate"),
        (DicomTag::new(0x0008, 0x0023), "ContentDate"),
        (DicomTag::new(0x0008, 0x0024), "OverlayDate"),
        (DicomTag::new(0x0008, 0x0025), "CurveDate"),
        (DicomTag::new(0x0008, 0x002A), "AcquisitionDateTime"),
    ];
    for (tag, name) in date_tags {
        assert_eq!(
            find_action(&actions, tag),
            Some(TagAction::Empty),
            "{name} ({tag:?}) must map to Empty in Aggressive"
        );
    }
}

#[test]
fn profile_aggressive_includes_all_time_fields() {
    let actions = AnonymizationProfile::Aggressive.tag_actions();
    let time_tags = [
        (DicomTag::new(0x0008, 0x0030), "StudyTime"),
        (DicomTag::new(0x0008, 0x0031), "SeriesTime"),
        (DicomTag::new(0x0008, 0x0032), "AcquisitionTime"),
        (DicomTag::new(0x0008, 0x0033), "ContentTime"),
        (DicomTag::new(0x0008, 0x0034), "OverlayTime"),
        (DicomTag::new(0x0008, 0x0035), "CurveTime"),
        (DicomTag::new(0x0008, 0x0201), "TimezoneOffsetFromUTC"),
    ];
    for (tag, name) in time_tags {
        assert_eq!(
            find_action(&actions, tag),
            Some(TagAction::Empty),
            "{name} ({tag:?}) must map to Empty in Aggressive"
        );
    }
}

#[test]
fn profile_aggressive_includes_protocol_name_remove() {
    let actions = AnonymizationProfile::Aggressive.tag_actions();
    assert_eq!(
        find_action(&actions, DicomTag::new(0x0018, 0x1030)),
        Some(TagAction::Remove),
        "ProtocolName (0018,1030) must map to Remove in Aggressive"
    );
}

// ─── Profile: Enhanced ────────────────────────────────────────────────────────

/// Whether Basic keeps `tag` only because it retains full dates, which
/// Enhanced does not (PS3.15 E.3.6.1).
fn kept_for_full_dates(tag: DicomTag) -> bool {
    super::profile::table::rows().any(|row| row.tag == tag && row.keeps_full_dates)
}

#[test]
fn profile_enhanced_includes_basic_actions() {
    let basic = AnonymizationProfile::Basic.tag_actions();
    let enhanced = AnonymizationProfile::Enhanced.tag_actions();
    let enhanced_rows = AnonymizationProfile::Enhanced.row_options();
    for (tag, expected_action) in &basic {
        let expected = if remapped_beyond_basic(*tag) {
            TagAction::ReplaceUid
        } else if kept_for_full_dates(*tag) {
            // Enhanced retains no dates, so the row takes its Basic code.
            super::profile::table::rows()
                .find(|row| row.tag == *tag)
                .map_or(*expected_action, |row| row.action(enhanced_rows))
        } else {
            *expected_action
        };
        assert_eq!(
            find_action(&enhanced, *tag),
            Some(expected),
            "Enhanced must contain all Basic actions; missing {tag:?}"
        );
    }
}

#[test]
fn profile_enhanced_has_derivation_description_remove() {
    let actions = AnonymizationProfile::Enhanced.tag_actions();
    assert_eq!(
        find_action(&actions, DicomTag::new(0x0008, 0x2111)),
        Some(TagAction::Remove),
        "DerivationDescription (0008,2111) must map to Remove in Enhanced"
    );
}

#[test]
fn profile_enhanced_removes_private_tags_by_default() {
    // Every profile mandates private tag removal (#1314): Table E.1-1
    // gives private attributes action X already at the Basic level.
    for profile in [
        AnonymizationProfile::Basic,
        AnonymizationProfile::BasicReplaceUids,
        AnonymizationProfile::Aggressive,
        AnonymizationProfile::Enhanced,
    ] {
        assert!(
            profile.removes_private_tags(),
            "{profile:?} must mandate private tag removal"
        );
    }
}

// ─── UID hash ─────────────────────────────────────────────────────────────────

#[test]
fn generate_uid_hash_is_deterministic() {
    let a = generate_uid_from_hash("1.2.3.4.5", "ritk-anon-salt");
    let b = generate_uid_from_hash("1.2.3.4.5", "ritk-anon-salt");
    assert_eq!(a, b, "same (original, salt) must produce identical UID");
}

#[test]
fn generate_uid_hash_changes_with_input() {
    let a = generate_uid_from_hash("1.2.3.4.5", "ritk-anon-salt");
    let b = generate_uid_from_hash("1.2.3.4.6", "ritk-anon-salt");
    assert_ne!(
        a, b,
        "distinct original UIDs must produce distinct hashed UIDs"
    );
}

#[test]
fn generate_uid_hash_output_format_is_valid_dicom_uid() {
    let uid = generate_uid_from_hash("1.2.840.10008.5.1.4.1.1.2", "ritk-anon-salt");
    assert!(
        uid.starts_with("2.25."),
        "UID must start with ISO 9834-8 UUID arc 2.25., got: {uid}"
    );
    assert!(
        uid.chars().all(|c| c.is_ascii_digit() || c == '.'),
        "UID must contain only ASCII digits and dots, got: {uid}"
    );
    assert!(
        uid.len() <= 64,
        "DICOM UID max length is 64 characters, got {} for: {uid}",
        uid.len()
    );
    // No leading-zero components after the root.
    for component in uid.split('.') {
        if !component.is_empty() {
            assert!(
                !component.starts_with('0') || component == "0",
                "UID component '{component}' has leading zero in: {uid}"
            );
        }
    }
}

#[test]
fn generate_uid_hash_salt_differentiates_same_original() {
    let a = generate_uid_from_hash("1.2.3.4.5", "salt_alpha");
    let b = generate_uid_from_hash("1.2.3.4.5", "salt_beta");
    assert_ne!(
        a, b,
        "distinct salts must produce distinct UIDs for the same original"
    );
}

#[test]
fn generate_uid_hash_matches_the_uuid_arc_reference_vector() {
    // uuid.UUID(version=8) applied to the first 16 bytes of the SHA-256 digest.
    assert_eq!(
        generate_uid_from_hash("1.2.3.4.5", "ritk-anon-salt"),
        "2.25.111238463163309220427538469299114958461"
    );
}
