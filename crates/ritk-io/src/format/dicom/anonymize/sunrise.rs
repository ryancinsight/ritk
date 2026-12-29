//! SUNRISE-II CT de-identification request v1.0 as data on the Annex E engine.
//!
//! The request (§§4–6) is expressed with the engine's general parts: the
//! Enhanced profile with per-tag overrides ([`AnonymizationProfile::tag_actions_with`])
//! for Table A, a [`SubjectIdPattern`] for the §6.1 subject code written to
//! Patient's Name and Patient ID, a [`RetentionPolicy`] for Table B and the
//! §6.2/§6.4 verbatim attributes, [`UidConsistency`] for §6.3 and a
//! [`TransferSyntaxPolicy`] for the §6.5 receiver list. Any other trial can
//! state its own protocol the same way.
//!
//! The profile is opt-in. Image pixels are never zero-filled (§4.2): the
//! receiver plans on the original voxels. Series exclusion and the burned-in
//! annotation gate (§4.3) are not part of this module.

use super::subject_id::PATIENT_NAME_AND_ID;
use super::verify::{
    check_retention, check_tag_actions, RetentionPolicy, TransferSyntaxPolicy, UidConsistency,
    VerifyIssue,
};
use super::{
    anonymize_with_actions, file_meta, AnonymizationProfile, AnonymizeOptions, AnonymizeResult,
    CleaningPolicy, SaltError, SubjectId, SubjectIdError, SubjectIdPattern, TagAction,
};
use ritk_dicom::dataset::{DataElement, Dataset, DicomFile, DicomTag as Tag, PrimitiveValue, VR};
use ritk_dicom::{tags, TransferSyntaxKind as Syntax};
use std::sync::LazyLock;

const fn tags<const A: usize, const B: usize, const C: usize>(
    a: [Tag; A],
    b: [Tag; B],
) -> [Tag; C] {
    let mut out = [Tag::new(0, 0); C];
    let mut i = 0;
    while i < A {
        out[i] = a[i];
        i += 1;
    }
    while i < C {
        out[i] = b[i - A];
        i += 1;
    }
    out
}

static DEFAULT_PATTERN: LazyLock<Result<SubjectIdPattern, SubjectIdError>> =
    LazyLock::new(|| SubjectIdPattern::new(SunriseIiProfile::DEFAULT_SUBJECT_ID_PATTERN));

static TABLE_A: LazyLock<Vec<(Tag, TagAction)>> = LazyLock::new(|| {
    let mut actions: Vec<(Tag, TagAction)> = SunriseIiProfile::TABLE_A_EMPTY
        .iter()
        .map(|&(tag, _)| (tag, TagAction::Empty))
        .chain(
            SunriseIiProfile::TABLE_A_REMOVE
                .iter()
                .chain(&SunriseIiProfile::FREE_TEXT_REMOVE)
                .map(|&tag| (tag, TagAction::Remove)),
        )
        .collect();
    actions.sort_unstable_by_key(|&(tag, _)| tag);
    actions
});

static TAG_ACTIONS: LazyLock<Vec<(Tag, TagAction)>> =
    LazyLock::new(|| SunriseIiProfile::BASE.tag_actions_with(&TABLE_A));

/// The SUNRISE-II profile, with the subject code format as its one setting.
#[derive(Debug, Clone, Default)]
pub struct SunriseIiProfile {
    pattern: Option<SubjectIdPattern>,
}

impl SunriseIiProfile {
    /// §6.1 subject code format.
    pub const DEFAULT_SUBJECT_ID_PATTERN: &'static str = r"^S2-\d{2}-\d{3}$";
    /// [`Self::DEFAULT_SUBJECT_ID_PATTERN`] as shown to an operator: each `N`
    /// stands for one digit.
    pub const SUBJECT_ID_FORMAT: &'static str = "S2-NN-NNN";
    /// §6.1: one code in Patient's Name (0010,0010) and Patient ID (0010,0020).
    pub const SUBJECT_ID_TARGETS: [(Tag, VR); 2] = PATIENT_NAME_AND_ID;
    /// The Annex E profile Table A refines.
    pub const BASE: AnonymizationProfile = AnonymizationProfile::Enhanced;
    /// Table A §§4.1–4.2, Empty: the attribute stays, without a value.
    pub const TABLE_A_EMPTY: [(Tag, VR); 5] = [
        (Tag::new(0x0010, 0x0030), VR::DA),
        (Tag::new(0x0010, 0x0040), VR::CS),
        (Tag::new(0x0008, 0x0090), VR::PN),
        (Tag::new(0x0008, 0x0050), VR::SH),
        (Tag::new(0x0020, 0x0010), VR::SH),
    ];
    /// Table A §§4.1–4.2, Remove, with Other Patient IDs Sequence (0010,1002).
    pub const TABLE_A_REMOVE: [Tag; 23] = [
        Tag::new(0x0010, 0x1010),
        Tag::new(0x0010, 0x1040),
        Tag::new(0x0008, 0x1048),
        Tag::new(0x0008, 0x1050),
        Tag::new(0x0008, 0x1070),
        Tag::new(0x0010, 0x0021),
        Tag::new(0x0010, 0x2150),
        Tag::new(0x0010, 0x2154),
        Tag::new(0x0010, 0x2160),
        Tag::new(0x0010, 0x21F0),
        Tag::new(0x0032, 0x1032),
        Tag::new(0x0010, 0x1000),
        Tag::new(0x0010, 0x1002),
        Tag::new(0x0010, 0x1001),
        Tag::new(0x0010, 0x1005),
        Tag::new(0x0010, 0x1060),
        Tag::new(0x0010, 0x0032),
        Tag::new(0x0010, 0x1090),
        Tag::new(0x0010, 0x21B0),
        Tag::new(0x0010, 0x4000),
        Tag::new(0x0008, 0x0080),
        Tag::new(0x0008, 0x0081),
        Tag::new(0x0008, 0x1010),
    ];
    /// Free text §4.2 asks the site to review, removed outright: study and
    /// series descriptions, image comments, and procedure and scheduling code
    /// sequences whose Code Meaning (0008,0104) can repeat them.
    pub const FREE_TEXT_REMOVE: [Tag; 6] = [
        Tag::new(0x0008, 0x1030),
        Tag::new(0x0008, 0x103E),
        Tag::new(0x0020, 0x4000),
        Tag::new(0x0008, 0x1032),
        Tag::new(0x0032, 0x1064),
        Tag::new(0x0040, 0x0008),
    ];
    /// Table B Nos. 1–32. The last, Specific Character Set (0008,0005), is
    /// required only where the source has it.
    pub const TABLE_B: [Tag; 32] = tags(
        [
            Tag::new(0x0002, 0x0001),
            Tag::new(0x0002, 0x0002),
            Tag::new(0x0002, 0x0003),
            Tag::new(0x0002, 0x0010),
            Self::REPLACED_UIDS[2],
            Tag::new(0x0010, 0x0020),
            Self::REPLACED_UIDS[0],
            Self::REPLACED_UIDS[1],
            Self::STUDY_CLOCK[0],
            Self::STUDY_CLOCK[1],
        ],
        Self::TABLE_B_VERBATIM,
    );
    /// Table B attributes that must equal the source exactly (§6.4),
    /// Specific Character Set (0008,0005) last.
    pub const TABLE_B_VERBATIM: [Tag; 22] = [
        Tag::new(0x0008, 0x0008),
        Tag::new(0x0008, 0x0016),
        Tag::new(0x0008, 0x0060),
        Tag::new(0x0020, 0x0011),
        Tag::new(0x0020, 0x0013),
        Tag::new(0x0020, 0x0032),
        Tag::new(0x0020, 0x0037),
        Tag::new(0x0028, 0x0002),
        Tag::new(0x0028, 0x0004),
        Tag::new(0x0028, 0x0010),
        Tag::new(0x0028, 0x0011),
        Tag::new(0x0028, 0x0030),
        Tag::new(0x0028, 0x0100),
        Tag::new(0x0028, 0x0101),
        Tag::new(0x0028, 0x0102),
        Tag::new(0x0028, 0x0103),
        Tag::new(0x0028, 0x1050),
        Tag::new(0x0028, 0x1051),
        Tag::new(0x0028, 0x1052),
        Tag::new(0x0028, 0x1053),
        Tag::new(0x7FE0, 0x0010),
        Tag::new(0x0008, 0x0005),
    ];
    /// Study, Series and SOP Instance UIDs, replaced consistently (§6.3).
    pub const REPLACED_UIDS: [Tag; 3] = [
        tags::STUDY_INSTANCE_UID,
        tags::SERIES_INSTANCE_UID,
        tags::SOP_INSTANCE_UID,
    ];
    /// Study Date and Study Time, never emptied or shifted (§6.2).
    pub const STUDY_CLOCK: [Tag; 2] = [Tag::new(0x0008, 0x0020), Tag::new(0x0008, 0x0030)];
    /// §6.5 receiver encodings. Lossy and JPEG 2000 encodings are refused.
    pub const TRANSFER_SYNTAXES: [Syntax; 5] = [
        Syntax::ImplicitVrLittleEndian,
        Syntax::ExplicitVrLittleEndian,
        Syntax::RleLossless,
        Syntax::JpegLosslessFirstOrderPrediction,
        Syntax::JpegLsLossless,
    ];

    const UNCHANGED: [Tag; 24] = tags(Self::TABLE_B_VERBATIM, Self::STUDY_CLOCK);

    /// The profile with another subject code format.
    ///
    /// # Errors
    /// [`SubjectIdError::Pattern`] when `pattern` does not compile.
    pub fn with_subject_id_pattern(pattern: &str) -> Result<Self, SubjectIdError> {
        Ok(Self {
            pattern: Some(SubjectIdPattern::new(pattern)?),
        })
    }

    /// Validate an operator-entered subject code.
    ///
    /// # Errors
    /// As for [`SubjectIdPattern::validate`].
    pub fn subject_id(&self, entry: &str) -> Result<SubjectId, SubjectIdError> {
        match &self.pattern {
            Some(pattern) => pattern.validate(entry),
            None => DEFAULT_PATTERN.as_ref().map_err(|e| *e)?.validate(entry),
        }
    }

    /// Table A as sorted per-tag overrides: Empty, then Remove for Table A
    /// and the removed free text. Built once and shared by every session.
    #[must_use]
    pub fn table_a() -> &'static [(Tag, TagAction)] {
        &TABLE_A
    }

    /// [`Self::BASE`] with [`Self::table_a`] applied on top, built once.
    #[must_use]
    pub fn tag_actions() -> &'static [(Tag, TagAction)] {
        &TAG_ACTIONS
    }

    /// Table B, the §6.2/§6.4 verbatim attributes and the §6.3 replaced UIDs.
    #[must_use]
    pub fn retention() -> RetentionPolicy<'static> {
        RetentionPolicy {
            required: &Self::TABLE_B[..31],
            required_if_in_source: &Self::TABLE_B[31..],
            unchanged: &Self::UNCHANGED,
            replaced: &Self::REPLACED_UIDS,
        }
    }

    /// The §6.5 receiver allowlist.
    #[must_use]
    pub fn transfer_syntaxes() -> TransferSyntaxPolicy<'static> {
        TransferSyntaxPolicy {
            allowed: &Self::TRANSFER_SYNTAXES,
        }
    }

    /// Start one export batch for `id` with a fresh UID salt, so every
    /// instance of the batch maps a source UID to the same replacement.
    ///
    /// # Errors
    /// [`SaltError`] when the operating system supplies no randomness.
    pub fn session(&self, id: SubjectId) -> Result<SunriseIiSession, SaltError> {
        Ok(SunriseIiSession {
            options: Self::options(id)?,
            id,
        })
    }

    /// After the engine: `id` in both §6.1 targets and every Table A Empty
    /// attribute present without a value, added where absent.
    pub(super) fn populate(data: &mut Dataset, id: SubjectId) {
        id.write_to(data, &Self::SUBJECT_ID_TARGETS);
        for (tag, vr) in Self::TABLE_A_EMPTY {
            data.put(DataElement::new(tag, vr, PrimitiveValue::Empty));
        }
    }

    /// Engine options for one batch: [`Self::BASE`], a fresh salt, the code
    /// as both dummies, private groups removed and pixels never zero-filled.
    pub(super) fn options(id: SubjectId) -> Result<AnonymizeOptions, SaltError> {
        let mut options = AnonymizeOptions::with_fresh_salt(Self::BASE)?;
        options.patient_name = id.as_str().to_owned();
        options.patient_id = id.as_str().to_owned();
        options.clean_pixel_data = CleaningPolicy::Skip;
        options.clean_private_tags = CleaningPolicy::Clean;
        Ok(options)
    }
}

/// One SUNRISE-II export batch. `Debug` omits the subject code and the salt.
pub struct SunriseIiSession {
    options: AnonymizeOptions,
    id: SubjectId,
}

impl std::fmt::Debug for SunriseIiSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SunriseIiSession")
    }
}

impl SunriseIiSession {
    /// De-identify one instance. The top-level Study Date and Study Time are
    /// kept exactly (§6.2); nested dates follow the Enhanced profile. Table A
    /// Empty attributes and both subject code targets are present afterwards.
    ///
    /// # Errors
    /// As for [`super::anonymize_object`]. Errors carry tags, not values.
    pub fn anonymize(&self, mut object: DicomFile) -> anyhow::Result<(DicomFile, AnonymizeResult)> {
        let clock: Vec<_> = SunriseIiProfile::STUDY_CLOCK
            .iter()
            .filter_map(|&tag| object.remove_element(tag))
            .collect();
        let (mut copy, result) =
            anonymize_with_actions(object, &self.options, SunriseIiProfile::tag_actions())?;
        for element in clock {
            copy.put(element);
        }
        SunriseIiProfile::populate(&mut copy, self.id);
        Ok((copy, result))
    }

    /// Check one copy against its source: Table A at every depth, the subject
    /// code in both targets, Table B, §6.2/§6.4 values, §6.3 replaced and
    /// file meta UIDs and the §6.5 allowlist. Empty means the copy passes.
    #[must_use]
    pub fn verify(&self, source: &DicomFile, copy: &DicomFile) -> Vec<VerifyIssue> {
        let mut issues = check_tag_actions(copy, SunriseIiProfile::table_a());
        issues.extend(
            SunriseIiProfile::TABLE_A_EMPTY
                .iter()
                .filter(|&&(tag, _)| copy.get(tag).is_none())
                .map(|&(tag, _)| VerifyIssue::ActionNotApplied {
                    tag,
                    action: TagAction::Empty,
                }),
        );
        issues.extend(
            self.id
                .first_mismatch(copy, &SunriseIiProfile::SUBJECT_ID_TARGETS)
                .map(|tag| VerifyIssue::RequiredAttributeMissing { tag }),
        );
        issues.extend(check_retention(
            source,
            copy,
            &SunriseIiProfile::retention(),
        ));
        issues.extend(file_meta::media_storage_uid_issue(copy));
        issues.extend(file_meta::media_storage_class_issue(copy));
        issues.extend(SunriseIiProfile::transfer_syntaxes().check(copy));
        if [source, copy]
            .into_iter()
            .any(super::coded_study::review::restricted)
        {
            issues.push(VerifyIssue::UnverifiedCompression);
        }
        issues
    }

    /// [`Self::verify`] every `(source, copy)` pair and the §6.3 UID mapping
    /// across them. Issues are paired with the 1-based pair ordinal; any
    /// issue means the caller must discard the whole batch.
    #[must_use]
    pub fn verify_batch<'a>(
        &self,
        pairs: impl IntoIterator<Item = (&'a DicomFile, &'a DicomFile)>,
    ) -> Vec<(usize, VerifyIssue)> {
        let mut mapping = UidConsistency::default();
        let mut issues = Vec::new();
        for (index, (source, copy)) in pairs.into_iter().enumerate() {
            let ordinal = index + 1;
            issues.extend(self.verify(source, copy).into_iter().map(|i| (ordinal, i)));
            if let Err(issue) = mapping.observe(source, copy) {
                issues.push((ordinal, issue));
            }
        }
        issues
    }
}

#[cfg(test)]
#[path = "tests_sunrise.rs"]
mod tests;
