//! Anonymization profiles and per-tag actions (DICOM PS 3.15 Annex E).
//!
//! # Specification
//! RITK implements attribute rules from PS3.15 Annex E Table E.1-1: the rows
//! of the static table in `profile::table`, and the hand-maintained lists
//! below for the rows that table does not yet carry. Its Basic profile
//! retains entity UIDs (the Retain UIDs Option, PS3.15 E.3.9) and full dates
//! and times (the Retain Longitudinal Temporal Information with Full Dates
//! Option, E.3.6.1).
//!
//! BasicReplaceUids extends Basic by deterministically replacing instance,
//! series, study, frame-of-reference, and irradiation-event UIDs. It still
//! retains full dates.
//!
//! Aggressive extends BasicReplaceUids by additionally emptying selected date
//! and time fields and removing descriptive text attributes. It retains no
//! dates, so the table rows take their Basic codes.
//!
//! Enhanced extends Aggressive with additional removal of procedure-step
//! attributes and content annotations. Private attributes and the whole of
//! every overlay group 6000–601E are removed by every profile, Basic
//! included (Table E.1-1 action X; PS3.3 C.9.2).

use std::collections::BTreeMap;

use ritk_dicom::dataset::DicomTag;

pub(super) mod table;

use table::RowOptions;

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
    /// Return the `(DicomTag, TagAction)` pairs for this profile, one per
    /// tag, in ascending tag order.
    ///
    /// Tags not present in the list are left unchanged. Every exact-tag row
    /// of the Table E.1-1 table (`profile::table`) contributes the action its
    /// Basic Profile code, or the K of an option the profile applies,
    /// resolves to, and the hand-maintained lists follow in profile order,
    /// then the removal of inherited de-identification assertions. Later
    /// entries for the same tag supersede earlier ones (last entry wins), so
    /// each tag is emitted once with its effective action.
    pub fn tag_actions(&self) -> Vec<(DicomTag, TagAction)> {
        self.tag_actions_with(&[])
    }

    /// [`Self::tag_actions`] with a protocol's per-tag `overrides` applied on
    /// top of the profile, one entry per tag in ascending tag order.
    ///
    /// An override supersedes the profile's action for its tag, so a protocol
    /// can tighten Annex E (Remove where the profile empties, Empty where it
    /// keeps) or name tags the profile does not list. The removal of inherited
    /// de-identification assertions still comes last, so no override keeps
    /// them; private-tag and overlay-group removal do not depend on this list.
    pub fn tag_actions_with(
        &self,
        overrides: &[(DicomTag, TagAction)],
    ) -> Vec<(DicomTag, TagAction)> {
        let options = self.row_options();
        let mut actions: Vec<(DicomTag, TagAction)> = table::rows()
            .map(|row| (row.tag, row.action(options)))
            .collect();
        actions.extend(basic_actions());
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
        actions.extend_from_slice(overrides);
        // Last, so no profile list or override can keep them.
        actions.extend(REMOVE_DEIDENTIFICATION_ASSERTIONS);
        collapse(actions)
    }

    /// The Table E.1-1 options this profile applies to the table rows.
    ///
    /// Basic and BasicReplaceUids keep Study, Series, Acquisition and Content
    /// Date and Time and the Timezone Offset, as the Retain Longitudinal
    /// Temporal Information with Full Dates Option does, so the table rows
    /// that option marks K keep their value. The Basic hand list still removes
    /// 13 dates and times the option would keep (instance creation, scheduled
    /// and performed procedure step, (0040,A024), (0040,A120), (0018,A002)),
    /// which is stricter than the option (#1365). Aggressive and Enhanced empty
    /// those dates and take the Basic codes.
    pub(super) const fn row_options(&self) -> RowOptions {
        match self {
            AnonymizationProfile::Basic => RowOptions {
                retain_uids: true,
                retain_full_dates: true,
            },
            AnonymizationProfile::BasicReplaceUids => RowOptions {
                retain_uids: false,
                retain_full_dates: true,
            },
            AnonymizationProfile::Aggressive | AnonymizationProfile::Enhanced => RowOptions {
                retain_uids: false,
                retain_full_dates: false,
            },
        }
    }

    /// Whether this profile mandates private tag removal by default.
    ///
    /// Every profile does: Table E.1-1 gives private attributes action X
    /// (remove) at the Basic level already, so no profile ships them.
    pub fn removes_private_tags(&self) -> bool {
        true
    }
}

/// Patient Identity Removed (0012,0062), De-identification Method
/// (0012,0063) and its Code Sequence (0012,0064), removed by every profile.
///
/// A scoped export cannot carry forward someone else's assertions. Do not
/// generate method prose that can also match input identifiers in
/// verification.
const REMOVE_DEIDENTIFICATION_ASSERTIONS: [(DicomTag, TagAction); 3] = [
    (DicomTag::new(0x0012, 0x0062), TagAction::Remove),
    (DicomTag::new(0x0012, 0x0063), TagAction::Remove),
    (DicomTag::new(0x0012, 0x0064), TagAction::Remove),
];

/// Collapse `actions` to one entry per tag, the last entry for a tag
/// winning, in ascending tag order.
///
/// The walk looks each element of a data set up in the result by binary
/// search, so the order is part of the contract.
fn collapse(
    actions: impl IntoIterator<Item = (DicomTag, TagAction)>,
) -> Vec<(DicomTag, TagAction)> {
    let effective: BTreeMap<DicomTag, TagAction> = actions.into_iter().collect();
    effective.into_iter().collect()
}

// ─── Basic profile (PS 3.15 Annex E Table E.1-1) ─────────────────────────────
//
// Actions here operate on existing attributes. Annex E distinguishes X
// (remove), Z (empty or replace) and D (replace with a non-empty value).

fn basic_actions() -> Vec<(DicomTag, TagAction)> {
    vec![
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
        (DicomTag::new(0x0040, 0xA024), TagAction::Remove), // FindingsGroupRecordingTimeTrial (retired)
        (DicomTag::new(0x0040, 0xA120), TagAction::Remove), // DateTime
        (DicomTag::new(0x0040, 0xA123), TagAction::Remove), // PersonName
        // SR free text. Table E.1-1 has no row for TextValue itself; the
        // text is governed through ContentSequence (0040,A730), whose
        // action D replaces that sequence with a dummy. But the SR root
        // content item is the top-level data set, so a TEXT root item
        // carries its TextValue outside any ContentSequence, and a
        // TextValue carried through another sequence is likewise outside
        // the dummy's reach. Remove it wherever the walk finds it, like
        // the PersonName and DateTime of the same content items.
        (DicomTag::new(0x0040, 0xA160), TagAction::Remove), // TextValue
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
    ]
    // Overlay groups 6000–601E are not listed here: every profile removes
    // each of those groups whole (`action::remove_repeating_groups`).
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
        (DicomTag::new(0x0040, 0xA027), TagAction::Remove), // VerifyingOrganization
        (DicomTag::new(0x0040, 0xA030), TagAction::Remove), // VerificationDateTime
        (DicomTag::new(0x0040, 0xA032), TagAction::Remove), // ObservationDateTime
        (DicomTag::new(0x0040, 0xA075), TagAction::Remove), // VerifyingObserverName
        // ── Additional content ───────────────────────────────────────────
        (DicomTag::new(0x0008, 0x2111), TagAction::Remove), // DerivationDescription
    ]
}

#[cfg(test)]
mod tests;
