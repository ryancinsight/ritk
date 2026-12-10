//! Anonymization profiles and per-tag actions (DICOM PS 3.15 Annex E).
//!
//! # Specification
//! RITK implements selected attribute rules from PS3.15 Annex E Table E.1-1.
//! Its Basic profile retains entity UIDs.
//!
//! BasicReplaceUids extends Basic by deterministically replacing instance,
//! series, study, frame-of-reference, and irradiation-event UIDs.
//!
//! Aggressive extends BasicReplaceUids by additionally emptying selected date
//! and time fields and removing descriptive text attributes.
//!
//! Enhanced extends Aggressive with additional removal of procedure-step
//! attributes and content annotations. Private attributes are removed by
//! every profile, Basic included (Table E.1-1 action X).

use ritk_dicom::dataset::DicomTag;

/// Action to apply to a DICOM attribute during anonymization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TagAction {
    /// Replace with a profile-defined dummy placeholder value.
    Dummy,
    /// Replace with an empty / zero value, preserving the element.
    Empty,
    /// Remove the element entirely.
    Remove,
    /// Keep unchanged.
    Keep,
    /// Replace UID with a deterministically hashed equivalent,
    /// preserving intra-study referential consistency.
    ReplaceUid,
}

/// Anonymization profile controlling which standard DICOM tags are acted upon.
///
/// Profiles are additive: each level extends the previous.
#[derive(Debug, Clone)]
pub enum AnonymizationProfile {
    /// Removes or replaces selected identifying attributes from Annex E
    /// Table E.1-1 and retains entity UIDs.
    Basic,
    /// Extends `Basic` by replacing study, series, instance, frame-of-reference,
    /// and irradiation-event UIDs and remaps referenced SOP instance UIDs.
    BasicReplaceUids,
    /// Extends `BasicReplaceUids` by emptying selected date and time fields
    /// and removing descriptive text attributes.
    Aggressive,
    /// Extends `Aggressive` with additional removal of procedure-step
    /// attributes, content annotations, digital signatures, and encrypted
    /// attributes.
    Enhanced,
}

impl AnonymizationProfile {
    /// Return the ordered list of `(DicomTag, TagAction)` pairs for this profile.
    ///
    /// Tags not present in the list are left unchanged. Later entries for the
    /// same tag supersede earlier ones: the lists are combined in profile
    /// order and collapsed here, last entry wins, so each tag is emitted
    /// exactly once with its effective action.
    pub fn tag_actions(&self) -> Vec<(DicomTag, TagAction)> {
        let mut actions = basic_actions();
        match self {
            AnonymizationProfile::Basic => {}
            AnonymizationProfile::BasicReplaceUids => {
                actions.extend(uid_actions());
            }
            AnonymizationProfile::Aggressive => {
                actions.extend(uid_actions());
                actions.extend(aggressive_actions());
            }
            AnonymizationProfile::Enhanced => {
                actions.extend(uid_actions());
                actions.extend(aggressive_actions());
                actions.extend(enhanced_actions());
            }
        }
        let mut collapsed: Vec<(DicomTag, TagAction)> = Vec::with_capacity(actions.len());
        for (tag, action) in actions {
            if let Some(entry) = collapsed.iter_mut().find(|(t, _)| *t == tag) {
                entry.1 = action;
            } else {
                collapsed.push((tag, action));
            }
        }
        collapsed
    }

    /// Whether this profile mandates private tag removal by default.
    ///
    /// Every profile does: Table E.1-1 gives private attributes action X
    /// (remove) at the Basic level already, so no profile ships them.
    pub fn removes_private_tags(&self) -> bool {
        true
    }
}

// ─── Basic profile (PS 3.15 Annex E Table E.1-1) ─────────────────────────────
//
// Actions here operate on existing attributes. Annex E distinguishes X
// (remove), Z (empty or replace) and D (replace with a non-empty value).

fn basic_actions() -> Vec<(DicomTag, TagAction)> {
    let mut actions = vec![
        // ── D (Delete / Remove) — patient demographics ──────────────────
        (DicomTag::new(0x0010, 0x0010), TagAction::Dummy), // PatientName → configurable dummy
        (DicomTag::new(0x0010, 0x0020), TagAction::Dummy), // PatientID → configurable dummy
        (DicomTag::new(0x0010, 0x0030), TagAction::Empty), // PatientBirthDate
        (DicomTag::new(0x0010, 0x0032), TagAction::Remove), // PatientBirthTime
        (DicomTag::new(0x0010, 0x0050), TagAction::Remove), // PatientInsurancePlanCodeSequence
        (DicomTag::new(0x0010, 0x0101), TagAction::Remove), // PatientPrimaryLanguageCodeSequence
        (DicomTag::new(0x0010, 0x1000), TagAction::Remove), // OtherPatientIDs
        (DicomTag::new(0x0010, 0x1001), TagAction::Remove), // OtherPatientNames
        (DicomTag::new(0x0010, 0x1002), TagAction::Remove), // OtherPatientIDsSequence
        (DicomTag::new(0x0010, 0x1005), TagAction::Remove), // PatientBirthName
        (DicomTag::new(0x0010, 0x1010), TagAction::Remove), // PatientAge
        (DicomTag::new(0x0010, 0x1030), TagAction::Remove), // PatientWeight
        (DicomTag::new(0x0010, 0x1040), TagAction::Remove), // PatientAddress
        (DicomTag::new(0x0010, 0x1060), TagAction::Remove), // PatientMotherBirthName
        (DicomTag::new(0x0010, 0x1090), TagAction::Remove), // MedicalRecordLocator
        (DicomTag::new(0x0010, 0x1100), TagAction::Remove), // ReferencedPatientPhotoSequence
        (DicomTag::new(0x0010, 0x2150), TagAction::Remove), // CountryOfResidence
        (DicomTag::new(0x0010, 0x2152), TagAction::Remove), // RegionOfResidence
        (DicomTag::new(0x0010, 0x2154), TagAction::Remove), // PatientTelephoneNumbers
        (DicomTag::new(0x0010, 0x2155), TagAction::Remove), // PatientTelecomInformation
        (DicomTag::new(0x0010, 0x21B0), TagAction::Remove), // AdditionalPatientHistory
        (DicomTag::new(0x0010, 0x4000), TagAction::Remove), // PatientComments
        // ── D (Delete / Remove) — institution & personnel ───────────────
        (DicomTag::new(0x0008, 0x0050), TagAction::Empty), // AccessionNumber (Z/D per Annex E)
        (DicomTag::new(0x0008, 0x0080), TagAction::Remove), // InstitutionName
        (DicomTag::new(0x0008, 0x0081), TagAction::Remove), // InstitutionAddress
        (DicomTag::new(0x0008, 0x0082), TagAction::Remove), // InstitutionCodeSequence
        (DicomTag::new(0x0008, 0x0090), TagAction::Empty), // ReferringPhysicianName
        (DicomTag::new(0x0008, 0x0092), TagAction::Remove), // ReferringPhysicianAddress
        (DicomTag::new(0x0008, 0x0094), TagAction::Remove), // ReferringPhysicianTelephoneNumbers
        (DicomTag::new(0x0008, 0x0096), TagAction::Remove), // ReferringPhysicianIdentificationSequence
        (DicomTag::new(0x0008, 0x1010), TagAction::Remove), // StationName
        (DicomTag::new(0x0008, 0x1040), TagAction::Remove), // InstitutionalDepartmentName
        (DicomTag::new(0x0008, 0x1049), TagAction::Remove), // InstitutionalDepartmentTypeCodeSequence
        (DicomTag::new(0x0008, 0x1050), TagAction::Remove), // PerformingPhysicianName
        (DicomTag::new(0x0008, 0x1052), TagAction::Remove), // PerformingPhysicianIdentificationSequence
        (DicomTag::new(0x0008, 0x1060), TagAction::Remove), // NameOfPhysiciansReadingStudy
        (DicomTag::new(0x0008, 0x1070), TagAction::Remove), // OperatorsName
        (DicomTag::new(0x0008, 0x1080), TagAction::Remove), // AdmittingDiagnosesDescription
        (DicomTag::new(0x0008, 0x1110), TagAction::Remove), // ReferencedStudySequence
        // ── Z (Zero / Empty) — additional personnel ─────────────────────
        (DicomTag::new(0x0008, 0x009C), TagAction::Empty), // ConsultingPhysicianName
        (DicomTag::new(0x0008, 0x1048), TagAction::Empty), // PhysicianApprovingInterpretation
        (DicomTag::new(0x0010, 0x0021), TagAction::Empty), // IssuerOfPatientID
        // SOP Common and Contributing Equipment optional source provenance.
        (DicomTag::new(0x0008, 0x0012), TagAction::Remove), // InstanceCreationDate
        (DicomTag::new(0x0008, 0x0013), TagAction::Remove), // InstanceCreationTime
        (DicomTag::new(0x0018, 0xA002), TagAction::Remove), // ContributionDateTime
        (DicomTag::new(0x0018, 0xA003), TagAction::Remove), // ContributionDescription
        // ── D (Delete / Remove) — device & protocol ─────────────────────
        (DicomTag::new(0x0018, 0x1000), TagAction::Remove), // DeviceSerialNumber
        (DicomTag::new(0x0018, 0x1002), TagAction::Remove), // DeviceUID
        (DicomTag::new(0x0018, 0x1030), TagAction::Remove), // ProtocolName
        // ── X (Remove) — image comments ─────────────────────────────────
        (DicomTag::new(0x0020, 0x4000), TagAction::Remove), // ImageComments
        (DicomTag::new(0x0028, 0x4000), TagAction::Remove), // ImagePresentationComments (retired)
        // ── D (Delete / Remove) — study-level references ────────────────
        (DicomTag::new(0x0020, 0x0200), TagAction::Remove), // SynchronizationFrameOfReferenceUID
        (DicomTag::new(0x0020, 0x3404), TagAction::Remove), // FrameOfReferenceTransformDescription
        // ── D (Delete / Remove) — request & procedure ───────────────────
        (DicomTag::new(0x0032, 0x1032), TagAction::Remove), // RequestingPhysician
        (DicomTag::new(0x0032, 0x1033), TagAction::Remove), // RequestingService
        (DicomTag::new(0x0038, 0x0010), TagAction::Remove), // AdmissionID
        (DicomTag::new(0x0038, 0x0011), TagAction::Remove), // IssuerOfAdmissionID
        (DicomTag::new(0x0038, 0x0040), TagAction::Remove), // DischargeDiagnosisDescription
        // ── D (Delete / Remove) — scheduled procedure steps ─────────────
        (DicomTag::new(0x0040, 0x0001), TagAction::Remove), // ScheduledStationAETitle
        (DicomTag::new(0x0040, 0x0002), TagAction::Remove), // ScheduledProcedureStepStartDate
        (DicomTag::new(0x0040, 0x0003), TagAction::Remove), // ScheduledProcedureStepStartTime
        (DicomTag::new(0x0040, 0x0004), TagAction::Remove), // ScheduledProcedureStepEndDate
        (DicomTag::new(0x0040, 0x0005), TagAction::Remove), // ScheduledProcedureStepEndTime
        (DicomTag::new(0x0040, 0x0006), TagAction::Remove), // ScheduledPerformingPhysicianName
        (DicomTag::new(0x0040, 0x000B), TagAction::Remove), // ScheduledPerformingPhysicianIdentificationSequence
        (DicomTag::new(0x0040, 0x0010), TagAction::Remove), // ScheduledStationName
        (DicomTag::new(0x0040, 0x0011), TagAction::Remove), // ScheduledProcedureStepLocation
        // ── D (Delete / Remove) — performed procedure steps ─────────────
        (DicomTag::new(0x0040, 0x0241), TagAction::Remove), // PerformedStationAETitle
        (DicomTag::new(0x0040, 0x0242), TagAction::Remove), // PerformedStationName
        (DicomTag::new(0x0040, 0x0243), TagAction::Remove), // PerformedLocation
        (DicomTag::new(0x0040, 0x0244), TagAction::Remove), // PerformedProcedureStepStartDate
        (DicomTag::new(0x0040, 0x0245), TagAction::Remove), // PerformedProcedureStepStartTime
        (DicomTag::new(0x0040, 0x0250), TagAction::Remove), // PerformedProcedureStepEndDate
        (DicomTag::new(0x0040, 0x0251), TagAction::Remove), // PerformedProcedureStepEndTime
        (DicomTag::new(0x0040, 0x0253), TagAction::Remove), // PerformedProcedureStepID
        (DicomTag::new(0x0040, 0x0254), TagAction::Remove), // PerformedProcedureStepDescription
        (DicomTag::new(0x0040, 0x0275), TagAction::Remove), // RequestAttributeSequence
        (DicomTag::new(0x0040, 0x0280), TagAction::Remove), // CommentsOnThePerformedProcedureStep
        // ── D (Delete / Remove) — verification & content ────────────────
        (DicomTag::new(0x0040, 0xA024), TagAction::Remove), // VerifyingOrganization
        (DicomTag::new(0x0040, 0xA120), TagAction::Remove), // DateTime
        (DicomTag::new(0x0040, 0xA123), TagAction::Remove), // PersonName
        // ── D (Delete / Remove) — annotations & graphic content ─────────
        (DicomTag::new(0x0070, 0x0001), TagAction::Remove), // GraphicAnnotationSequence
        (DicomTag::new(0x0070, 0x0084), TagAction::Remove), // ContentCreatorName
        // ── D (Delete / Remove) — storage & icon ────────────────────────
        (DicomTag::new(0x0088, 0x0140), TagAction::Remove), // StorageMediaFileSetUID
        (DicomTag::new(0x0088, 0x0200), TagAction::Remove), // IconImageSequence
        // ── D (Delete / Remove) — digital signatures & encrypted attrs ──
        (DicomTag::new(0x0400, 0x0100), TagAction::Remove), // DigitalSignatureUID
        (DicomTag::new(0x0400, 0x0402), TagAction::Remove), // ReferencedDigitalSignatureSequence
        (DicomTag::new(0x0400, 0x0403), TagAction::Remove), // ReferencedSOPInstanceMACSequence
        // Drop any pre-existing recovery envelope; this export does not
        // offer re-identification or generate an encrypted recovery record.
        (DicomTag::new(0x0400, 0x0500), TagAction::Remove), // EncryptedAttributesSequence
        (DicomTag::new(0x0400, 0x0550), TagAction::Remove), // ModifiedAttributesSequence
        (DicomTag::new(0x0400, 0x0551), TagAction::Remove), // NonconformingModifiedAttributesSequence
        (DicomTag::new(0x0400, 0x0552), TagAction::Remove), // NonconformingDataElementValue
        (DicomTag::new(0x0400, 0x0561), TagAction::Remove), // OriginalAttributesSequence
        (DicomTag::new(0xFFFA, 0xFFFA), TagAction::Remove), // DigitalSignaturesSequence
        (DicomTag::new(0xFFFC, 0xFFFC), TagAction::Remove), // DataSetTrailingPadding
        // ── Z/D (Empty) — study/series ID ───────────────────────────────
        (DicomTag::new(0x0020, 0x0010), TagAction::Empty), // StudyID
        (DicomTag::new(0x0010, 0x0040), TagAction::Empty), // PatientSex
        // ── X (Remove) — clinical and trial attributes ──────────────────
        (DicomTag::new(0x0010, 0x2000), TagAction::Remove), // MedicalAlerts
        (DicomTag::new(0x0010, 0x2110), TagAction::Remove), // Allergies
        (DicomTag::new(0x0010, 0x2180), TagAction::Remove), // Occupation
        (DicomTag::new(0x0010, 0x21C0), TagAction::Remove), // PregnancyStatus
        (DicomTag::new(0x0010, 0x1020), TagAction::Remove), // PatientSize
        (DicomTag::new(0x0032, 0x1030), TagAction::Remove), // ReasonForStudy
        (DicomTag::new(0x0032, 0x1060), TagAction::Remove), // RequestedProcedureDescription
        (DicomTag::new(0x0040, 0x1001), TagAction::Remove), // RequestedProcedureID
        (DicomTag::new(0x0018, 0x1008), TagAction::Remove), // GantryID
        (DicomTag::new(0x0018, 0x700A), TagAction::Remove), // DetectorID
        // ── Z/D — clinical trial identification ─────────────────────────
        (DicomTag::new(0x0012, 0x0031), TagAction::Empty), // ClinicalTrialSiteName (Z)
        (DicomTag::new(0x0012, 0x0040), TagAction::Dummy), // ClinicalTrialSubjectID (D)
    ];
    // ── X (Remove) — stored overlays, every group 6000–601E (even) ──────
    // Overlay planes can carry burned-in-style annotations and free text;
    // Table E.1-1 gives the overlay attributes action X.
    for group in (0x6000..=0x601E).step_by(2) {
        for element in [0x3000, 0x4000, 0x0022, 0x1500] {
            actions.push((DicomTag::new(group, element), TagAction::Remove));
        }
    }
    actions
}

/// UID replacement actions added by `BasicReplaceUids`.
///
/// Apply the same mapping to entity UIDs and corresponding references.
fn uid_actions() -> Vec<(DicomTag, TagAction)> {
    vec![
        (DicomTag::new(0x0020, 0x000D), TagAction::ReplaceUid), // StudyInstanceUID
        (DicomTag::new(0x0020, 0x000E), TagAction::ReplaceUid), // SeriesInstanceUID
        (DicomTag::new(0x0008, 0x0018), TagAction::ReplaceUid), // SOPInstanceUID
        (DicomTag::new(0x0020, 0x0052), TagAction::ReplaceUid), // FrameOfReferenceUID
        (DicomTag::new(0x0008, 0x1155), TagAction::ReplaceUid), // ReferencedSOPInstanceUID
        (DicomTag::new(0x0008, 0x3010), TagAction::ReplaceUid), // IrradiationEventUID
        (DicomTag::new(0x0008, 0x0019), TagAction::ReplaceUid), // PyramidUID
        // References and identity-bearing UIDs the Basic list removes: under
        // a UID-replacing profile they must remap instead, or the references
        // they carry dangle (RT frame-of-reference references, SR UIDREFs).
        // These entries supersede the Basic Remove entries for the same tags.
        (DicomTag::new(0x0040, 0xA124), TagAction::ReplaceUid), // UID (UIDREF)
        (DicomTag::new(0x0008, 0x0014), TagAction::ReplaceUid), // InstanceCreatorUID
        (DicomTag::new(0x0020, 0x9164), TagAction::ReplaceUid), // DimensionOrganizationUID
        (DicomTag::new(0x3006, 0x0024), TagAction::ReplaceUid), // ReferencedFrameOfReferenceUID
        (DicomTag::new(0x3006, 0x00C2), TagAction::ReplaceUid), // RelatedFrameOfReferenceUID
        (DicomTag::new(0x0020, 0x0200), TagAction::ReplaceUid), // SynchronizationFrameOfReferenceUID
        (DicomTag::new(0x0018, 0x1002), TagAction::ReplaceUid), // DeviceUID
        (DicomTag::new(0x0400, 0x0100), TagAction::ReplaceUid), // DigitalSignatureUID
        (DicomTag::new(0x0088, 0x0140), TagAction::ReplaceUid), // StorageMediaFileSetUID
    ]
}

/// Additional `Aggressive` actions: temporal metadata and descriptive text.
///
/// Empties selected acquisition dates and times and removes study/series/protocol
/// description strings that could contribute to re-identification.
fn aggressive_actions() -> Vec<(DicomTag, TagAction)> {
    vec![
        // ── Date fields ──────────────────────────────────────────────────
        (DicomTag::new(0x0008, 0x0020), TagAction::Empty), // StudyDate
        (DicomTag::new(0x0008, 0x0021), TagAction::Empty), // SeriesDate
        (DicomTag::new(0x0008, 0x0022), TagAction::Empty), // AcquisitionDate
        (DicomTag::new(0x0008, 0x0023), TagAction::Empty), // ContentDate
        (DicomTag::new(0x0008, 0x0024), TagAction::Empty), // OverlayDate
        (DicomTag::new(0x0008, 0x0025), TagAction::Empty), // CurveDate
        (DicomTag::new(0x0008, 0x002A), TagAction::Empty), // AcquisitionDateTime
        // ── Time fields ──────────────────────────────────────────────────
        (DicomTag::new(0x0008, 0x0030), TagAction::Empty), // StudyTime
        (DicomTag::new(0x0008, 0x0031), TagAction::Empty), // SeriesTime
        (DicomTag::new(0x0008, 0x0032), TagAction::Empty), // AcquisitionTime
        (DicomTag::new(0x0008, 0x0033), TagAction::Empty), // ContentTime
        (DicomTag::new(0x0008, 0x0034), TagAction::Empty), // OverlayTime
        (DicomTag::new(0x0008, 0x0035), TagAction::Empty), // CurveTime
        (DicomTag::new(0x0008, 0x0201), TagAction::Empty), // TimezoneOffsetFromUTC
        // ── Descriptive text ─────────────────────────────────────────────
        (DicomTag::new(0x0008, 0x1030), TagAction::Remove), // StudyDescription
        (DicomTag::new(0x0008, 0x103E), TagAction::Remove), // SeriesDescription
        (DicomTag::new(0x0018, 0x1030), TagAction::Remove), // ProtocolName
    ]
}

/// Additional `Enhanced` actions: procedure-step details, content annotations,
/// and digital signature cleanup beyond the Aggressive profile.
///
/// ReferencedFrameOfReferenceUID (3006,0024) and RelatedFrameOfReferenceUID
/// (3006,00C2) are deliberately absent: the UID actions remap them, and a
/// removal entry here would supersede the remap and break the references
/// they carry.
fn enhanced_actions() -> Vec<(DicomTag, TagAction)> {
    vec![
        // ── Additional procedure-step removal ────────────────────────────
        (DicomTag::new(0x0040, 0x0007), TagAction::Remove), // ScheduledProcedureStepDescription
        (DicomTag::new(0x0040, 0x000E), TagAction::Remove), // ScheduledProcedureStepReason
        // ── Content annotations ──────────────────────────────────────────
        (DicomTag::new(0x0040, 0xA027), TagAction::Remove), // VerifyingObserverName
        (DicomTag::new(0x0040, 0xA030), TagAction::Remove), // VerificationDateTime
        (DicomTag::new(0x0040, 0xA032), TagAction::Remove), // ObservationDateTime
        (DicomTag::new(0x0040, 0xA075), TagAction::Remove), // VerifyingObserverIdentificationCodeSequence
        // ── Additional content ───────────────────────────────────────────
        (DicomTag::new(0x0008, 0x2111), TagAction::Remove), // DerivationDescription
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basic_profile_minimum_tag_count() {
        let actions = AnonymizationProfile::Basic.tag_actions();
        assert!(
            actions.len() >= 60,
            "Basic profile must cover at least 60 tags (PS 3.15 Annex E), got {}",
            actions.len()
        );
    }

    #[test]
    fn basic_removes_annex_e_patient_history_identifiers_and_procedure_details() {
        let actions = AnonymizationProfile::Basic.tag_actions();
        for (group, element) in [
            (0x0010, 0x1002),
            (0x0010, 0x1060),
            (0x0010, 0x21B0),
            (0x0010, 0x4000),
            (0x0040, 0x000B),
            (0x0040, 0x0011),
            (0x0040, 0x0250),
            (0x0040, 0x0251),
            (0x0040, 0x0253),
            (0x0040, 0x0254),
        ] {
            let tag = DicomTag::new(group, element);
            assert_eq!(
                find_action(&actions, tag),
                Some(TagAction::Remove),
                "{tag:?}"
            );
        }
    }

    #[test]
    fn enhanced_includes_basic_actions() {
        // Supersession-aware: the four UID attributes Basic removes are
        // remapped, not removed, once the UID actions join the profile.
        const SUPERSEDED_BY_UID_REMAP: [DicomTag; 4] = [
            DicomTag::new(0x0018, 0x1002),
            DicomTag::new(0x0020, 0x0200),
            DicomTag::new(0x0088, 0x0140),
            DicomTag::new(0x0400, 0x0100),
        ];
        let basic = AnonymizationProfile::Basic.tag_actions();
        let enhanced = AnonymizationProfile::Enhanced.tag_actions();
        for (tag, expected_action) in &basic {
            let expected = if SUPERSEDED_BY_UID_REMAP.contains(tag) {
                TagAction::ReplaceUid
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

    fn find_action(actions: &[(DicomTag, TagAction)], tag: DicomTag) -> Option<TagAction> {
        actions
            .iter()
            .find(|(t, _)| *t == tag)
            .copied()
            .map(|(_, a)| a)
    }

    /// The action the walk ends up applying: the last entry for the tag.
    fn effective_action(actions: &[(DicomTag, TagAction)], tag: DicomTag) -> Option<TagAction> {
        actions
            .iter()
            .rev()
            .find(|(t, _)| *t == tag)
            .copied()
            .map(|(_, a)| a)
    }

    // ─── #1314: private-tag removal is not an Enhanced-only behaviour ────

    #[test]
    fn every_profile_removes_private_tags() {
        for profile in [
            AnonymizationProfile::Basic,
            AnonymizationProfile::BasicReplaceUids,
            AnonymizationProfile::Aggressive,
            AnonymizationProfile::Enhanced,
        ] {
            assert!(
                profile.removes_private_tags(),
                "{profile:?} must mandate private tag removal (PS 3.15 Table E.1-1 action X)"
            );
        }
    }

    // ─── #1317: Table E.1-1 X-coded clinical attributes and overlays ─────

    #[test]
    fn basic_covers_annex_e_x_coded_clinical_attributes() {
        let actions = AnonymizationProfile::Basic.tag_actions();
        for (group, element, expected) in [
            (0x0010, 0x2000, TagAction::Remove), // MedicalAlerts
            (0x0010, 0x2110, TagAction::Remove), // Allergies
            (0x0010, 0x2180, TagAction::Remove), // Occupation
            (0x0010, 0x21C0, TagAction::Remove), // PregnancyStatus
            (0x0010, 0x1020, TagAction::Remove), // PatientSize
            (0x0032, 0x1030, TagAction::Remove), // ReasonForStudy
            (0x0032, 0x1060, TagAction::Remove), // RequestedProcedureDescription
            (0x0040, 0x1001, TagAction::Remove), // RequestedProcedureID
            (0x0018, 0x1008, TagAction::Remove), // GantryID
            (0x0018, 0x700A, TagAction::Remove), // DetectorID
            (0x0012, 0x0031, TagAction::Empty),  // ClinicalTrialSiteName (Z)
            (0x0012, 0x0040, TagAction::Dummy),  // ClinicalTrialSubjectID (D)
        ] {
            let tag = DicomTag::new(group, element);
            assert_eq!(effective_action(&actions, tag), Some(expected), "{tag:?}");
        }
    }

    #[test]
    fn basic_removes_every_overlay_group() {
        let actions = AnonymizationProfile::Basic.tag_actions();
        for group in (0x6000..=0x601E).step_by(2) {
            for element in [0x3000, 0x4000, 0x0022, 0x1500] {
                let tag = DicomTag::new(group, element);
                assert_eq!(
                    effective_action(&actions, tag),
                    Some(TagAction::Remove),
                    "{tag:?}"
                );
            }
        }
    }

    // ─── #1318: UID remap coverage and supersession ──────────────────────

    #[test]
    fn tag_actions_emit_each_tag_once() {
        for profile in [
            AnonymizationProfile::Basic,
            AnonymizationProfile::BasicReplaceUids,
            AnonymizationProfile::Aggressive,
            AnonymizationProfile::Enhanced,
        ] {
            let actions = profile.tag_actions();
            let mut seen = std::collections::HashSet::new();
            for (tag, _) in &actions {
                assert!(seen.insert(*tag), "{profile:?} emits {tag:?} twice");
            }
        }
    }

    #[test]
    fn uid_profiles_remap_reference_and_device_uids() {
        for profile in [
            AnonymizationProfile::BasicReplaceUids,
            AnonymizationProfile::Aggressive,
            AnonymizationProfile::Enhanced,
        ] {
            let actions = profile.tag_actions();
            for (group, element) in [
                (0x0040, 0xA124), // UID (UIDREF)
                (0x0008, 0x0014), // InstanceCreatorUID
                (0x0020, 0x9164), // DimensionOrganizationUID
                (0x3006, 0x0024), // ReferencedFrameOfReferenceUID
                (0x3006, 0x00C2), // RelatedFrameOfReferenceUID
                (0x0020, 0x0200), // SynchronizationFrameOfReferenceUID
                (0x0018, 0x1002), // DeviceUID
                (0x0400, 0x0100), // DigitalSignatureUID
                (0x0088, 0x0140), // StorageMediaFileSetUID
            ] {
                let tag = DicomTag::new(group, element);
                assert_eq!(
                    effective_action(&actions, tag),
                    Some(TagAction::ReplaceUid),
                    "{profile:?} {tag:?}"
                );
            }
        }
    }

    #[test]
    fn uid_replacement_supersedes_the_basic_removal_of_uid_attributes() {
        let basic = AnonymizationProfile::Basic.tag_actions();
        let remapped = AnonymizationProfile::BasicReplaceUids.tag_actions();
        for (group, element) in [
            (0x0018, 0x1002),
            (0x0020, 0x0200),
            (0x0088, 0x0140),
            (0x0400, 0x0100),
        ] {
            let tag = DicomTag::new(group, element);
            assert_eq!(
                effective_action(&basic, tag),
                Some(TagAction::Remove),
                "Basic {tag:?}"
            );
            assert_eq!(
                effective_action(&remapped, tag),
                Some(TagAction::ReplaceUid),
                "BasicReplaceUids {tag:?}"
            );
        }
    }
}
