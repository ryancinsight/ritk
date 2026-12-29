//! [`VerifyIssue`], the findings every verification check reports.
//!
//! Variants added for protocol checks name a tag or a transfer syntax UID,
//! never an attribute value, so a report can be logged without disclosing
//! source data.

use crate::format::dicom::anonymize::TagAction;
use ritk_dicom::dataset::DicomTag;

/// A single verification finding. New checks add variants, so match with a
/// wildcard arm.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum VerifyIssue {
    /// The exported file could not be re-parsed as a DICOM Part 10 object.
    ParseFailure(String),
    /// A required UID is missing or empty.
    MissingUid { tag: String },
    /// A UID value is present but not DICOM-conformant.
    InvalidUid { tag: String, value: String },
    /// A UID differs from the value it must repeat: the series-level
    /// expectation (study/series/FoR), or the data set's SOPInstanceUID for
    /// the file meta Media Storage SOP Instance UID.
    UidMismatch {
        tag: String,
        expected: String,
        found: String,
    },
    /// SOPInstanceUID is duplicated across the export set.
    DuplicateSopInstanceUid { value: String },
    /// A tag targeted by a profile still holds a value that is not its
    /// replacement. No check of this module reports it: the gate takes no
    /// profile.
    ResidualIdentifier { tag: String, value: String },
    /// A patient-identifying raw value survived anonymization.
    PatientLeak { tag: DicomTag },
    /// Rows/Columns/BitsAllocated missing or inconsistent with pixel data length.
    GeometryMismatch { tag: DicomTag, detail: String },
    /// A protocol-required attribute is absent or empty ([`RetentionPolicy`](super::RetentionPolicy)).
    RequiredAttributeMissing { tag: DicomTag },
    /// An attribute a protocol keeps verbatim differs from the source
    /// ([`RetentionPolicy::unchanged`](super::RetentionPolicy::unchanged)).
    RetainedValueChanged { tag: DicomTag },
    /// A profile action did not take effect: a Remove tag or private element
    /// is present, or an Empty tag holds a value ([`check_tag_actions`](super::check_tag_actions)).
    ActionNotApplied { tag: DicomTag, action: TagAction },
    /// An attribute a protocol requires replaced still holds the source
    /// value ([`RetentionPolicy::replaced`](super::RetentionPolicy::replaced)).
    ValueNotReplaced { tag: DicomTag },
    /// The file's transfer syntax is outside the receiver's allowlist
    /// ([`TransferSyntaxPolicy`](super::TransferSyntaxPolicy)).
    TransferSyntaxNotAllowed { uid: String },
    /// Prior loss or mixed-mode coding prevents treatment delivery.
    UnverifiedCompression,
    /// One source Study or Series Instance UID maps to two exported UIDs, or
    /// two source UIDs to one ([`UidConsistency`](super::UidConsistency)).
    UidMappingInconsistent { tag: DicomTag },
}

impl std::fmt::Display for VerifyIssue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ParseFailure(_) => f.write_str("DICOM parse failure"),
            Self::MissingUid { tag } => write!(f, "missing required UID tag {tag}"),
            Self::InvalidUid { tag, .. } => write!(f, "invalid UID at {tag}"),
            Self::UidMismatch { tag, .. } => write!(f, "UID mismatch at {tag}"),
            Self::DuplicateSopInstanceUid { .. } => f.write_str("duplicate SOPInstanceUID"),
            Self::ResidualIdentifier { tag, .. } => write!(f, "residual identifier at {tag}"),
            Self::PatientLeak { tag } => write!(f, "PatientLeak at {tag}"),
            Self::GeometryMismatch { tag, .. } => write!(f, "pixel geometry mismatch at {tag}"),
            Self::RequiredAttributeMissing { tag } => write!(f, "required attribute {tag} missing"),
            Self::RetainedValueChanged { tag } => write!(f, "retained attribute {tag} changed"),
            Self::ActionNotApplied { tag, action } => {
                write!(f, "{action:?} action not applied at {tag}")
            }
            Self::ValueNotReplaced { tag } => write!(f, "attribute {tag} not replaced"),
            Self::UnverifiedCompression => write!(f, "prior loss or unverified compression"),
            Self::TransferSyntaxNotAllowed { uid } => {
                write!(f, "transfer syntax {uid} not allowed")
            }
            Self::UidMappingInconsistent { tag } => {
                write!(f, "inconsistent UID mapping at {tag}")
            }
        }
    }
}
