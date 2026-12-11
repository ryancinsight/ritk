//! Recover a bare dataset only when its native encoding and SOP identity
//! are supported by the wire structure. No file metadata is invented early.

use ritk_dicom::dataset::{Dataset, DicomFile, EncodedDicomBytes, FileMetaBuilder, VR};
use ritk_dicom::{
    scan_native_dataset_attributes, tags, DatasetAttributes, DicomTag, NativeDatasetError,
    ParseBudget, TransferSyntaxKind,
};

use super::value;
use crate::format::dicom::identity::uid_is_valid;

const IDENTITIES: [DicomTag; 2] = [tags::SOP_CLASS_UID, tags::SOP_INSTANCE_UID];
const EVIDENCE_TAGS: [DicomTag; 4] = [
    tags::SOP_CLASS_UID,
    tags::SOP_INSTANCE_UID,
    tags::STUDY_INSTANCE_UID,
    tags::SERIES_INSTANCE_UID,
];
const NATIVE: [TransferSyntaxKind; 3] = [
    TransferSyntaxKind::ImplicitVrLittleEndian,
    TransferSyntaxKind::ExplicitVrLittleEndian,
    TransferSyntaxKind::ExplicitVrBigEndian,
];

/// Why a native dataset could not be recovered without guessing.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum NativeRecoveryError {
    /// No complete native dataset interpretation was found.
    #[error("no supported native DICOM dataset encoding was identified")]
    NoNativeEncoding,
    /// Multiple complete interpretations carried credible SOP identities.
    #[error("ambiguous native DICOM transfer syntax")]
    AmbiguousSyntax,
    /// The input exceeds the encoded byte ceiling.
    #[error("bare DICOM dataset exceeds the encoded byte budget")]
    InputBudget,
    /// A supplied transfer syntax is not an uncompressed native syntax.
    #[error("the supplied transfer syntax is not an uncompressed native syntax")]
    UnsupportedSyntax,
    /// Encapsulated pixels were encountered without an identified codec.
    #[error("encapsulated Pixel Data requires a known compression transfer syntax")]
    MissingCompressionSyntax,
    /// A duplicate element prevents lossless recovery.
    #[error("duplicate element {0} prevents lossless native recovery")]
    DuplicateElement(DicomTag),
    /// A required root SOP identity is missing or empty.
    #[error("missing SOP identity at {0}")]
    MissingIdentity(DicomTag),
    /// A required root SOP identity cannot be validated or losslessly repaired.
    #[error("invalid SOP identity at {0}")]
    InvalidIdentity(DicomTag),
    /// Bounded scanning or materialization failed.
    #[error("bare DICOM dataset could not be parsed")]
    Parse(#[source] anyhow::Error),
    /// A Part 10 file could not be constructed from the repaired dataset.
    #[error("Part 10 file metadata could not be constructed")]
    FileMeta(#[source] anyhow::Error),
}

/// A recovered dataset and its explicitly supplied or uniquely inferred syntax.
///
/// The source dataset may contain recoverable metadata spellings. Call the
/// shared repair pass before constructing the Part 10 file when necessary.
#[derive(Debug)]
pub struct NativeDatasetRecovery {
    dataset: Dataset,
    syntax: TransferSyntaxKind,
}

impl NativeDatasetRecovery {
    /// Recovered native transfer syntax, including retired Big Endian.
    #[must_use]
    pub const fn transfer_syntax(&self) -> &TransferSyntaxKind {
        &self.syntax
    }

    /// Access the recovered dataset without making a second pixel buffer.
    #[must_use]
    pub const fn dataset(&self) -> &Dataset {
        &self.dataset
    }

    /// Mutably access the dataset for the existing metadata repair pass.
    pub fn dataset_mut(&mut self) -> &mut Dataset {
        &mut self.dataset
    }

    /// Construct a Part 10 instance with the recovered encoding and existing
    /// conformant SOP identities. Retired Big Endian is retained rather than
    /// risking a silent byte-order change in opaque/private values.
    ///
    /// # Errors
    /// Returns missing or invalid SOP identity or file-meta construction
    /// errors. Run the shared value repair before wrapping malformed UIDs.
    pub fn into_part10(self) -> Result<DicomFile, NativeRecoveryError> {
        for tag in IDENTITIES {
            let element = self
                .dataset
                .get(tag)
                .ok_or(NativeRecoveryError::MissingIdentity(tag))?;
            if element.vr() != VR::UI {
                return Err(NativeRecoveryError::InvalidIdentity(tag));
            }
            let uid = element
                .to_str()
                .map_err(|_| NativeRecoveryError::InvalidIdentity(tag))?;
            if uid.is_empty() {
                return Err(NativeRecoveryError::MissingIdentity(tag));
            }
            if !uid_is_valid(&uid) {
                return Err(NativeRecoveryError::InvalidIdentity(tag));
            }
        }
        self.dataset
            .with_meta(FileMetaBuilder::new().transfer_syntax(self.syntax.uid()))
            .map_err(NativeRecoveryError::FileMeta)
    }
}

fn map_parse(error: anyhow::Error) -> NativeRecoveryError {
    match error.downcast_ref::<NativeDatasetError>() {
        Some(NativeDatasetError::UnsupportedTransferSyntax) => {
            NativeRecoveryError::UnsupportedSyntax
        }
        Some(NativeDatasetError::EncapsulatedPixelData) => {
            NativeRecoveryError::MissingCompressionSyntax
        }
        Some(NativeDatasetError::DuplicateElement(tag)) => {
            NativeRecoveryError::DuplicateElement(*tag)
        }
        _ => NativeRecoveryError::Parse(error),
    }
}

fn check_identities(selected: &DatasetAttributes<'_, 4>) -> Result<(), NativeRecoveryError> {
    for tag in IDENTITIES {
        let raw = selected
            .primitive(tag)
            .map_err(|_| NativeRecoveryError::InvalidIdentity(tag))?
            .ok_or(NativeRecoveryError::MissingIdentity(tag))?;
        if selected.primitive_vr(tag) != Some(VR::UI) {
            return Err(NativeRecoveryError::InvalidIdentity(tag));
        }
        let uid = std::str::from_utf8(raw)
            .map_err(|_| NativeRecoveryError::InvalidIdentity(tag))?
            .trim_end_matches([' ', '\0']);
        if uid.is_empty() {
            return Err(NativeRecoveryError::MissingIdentity(tag));
        }
        if !uid_is_valid(uid) && value::uid(uid).is_none() {
            return Err(NativeRecoveryError::InvalidIdentity(tag));
        }
    }
    Ok(())
}

fn probe(
    data: &[u8],
    syntax: &TransferSyntaxKind,
    budget: &ParseBudget,
    require_evidence: bool,
) -> Result<(), NativeRecoveryError> {
    let selected =
        scan_native_dataset_attributes(data, syntax, budget, EVIDENCE_TAGS).map_err(map_parse)?;
    // An empty or accidentally parseable sidecar is not a DICOM instance.
    // A declared syntax, in contrast, must diagnose absent SOP identities.
    if require_evidence
        && EVIDENCE_TAGS
            .iter()
            .all(|&tag| matches!(selected.primitive(tag), Ok(None)))
    {
        return Err(NativeRecoveryError::NoNativeEncoding);
    }
    check_identities(&selected)
}

pub(crate) fn detect_native_syntax(
    data: &[u8],
    budget: &ParseBudget,
) -> Result<TransferSyntaxKind, NativeRecoveryError> {
    let mut found = None;
    let mut identity_failure = None;
    let mut duplicate = None;
    let mut encapsulated = false;
    for syntax in NATIVE {
        match probe(data, &syntax, budget, true) {
            Ok(()) => {
                if found.is_some() {
                    return Err(NativeRecoveryError::AmbiguousSyntax);
                }
                found = Some(syntax);
            }
            Err(
                error @ (NativeRecoveryError::MissingIdentity(_)
                | NativeRecoveryError::InvalidIdentity(_)),
            ) => {
                identity_failure.get_or_insert(error);
            }
            Err(error @ NativeRecoveryError::DuplicateElement(_)) => {
                duplicate.get_or_insert(error);
            }
            Err(NativeRecoveryError::MissingCompressionSyntax) => encapsulated = true,
            Err(_) => {}
        }
    }
    if let Some(syntax) = found {
        return Ok(syntax);
    }
    if encapsulated {
        return Err(NativeRecoveryError::MissingCompressionSyntax);
    }
    Err(duplicate
        .or(identity_failure)
        .unwrap_or(NativeRecoveryError::NoNativeEncoding))
}

/// Recover a bare dataset under a known or uniquely supported native syntax.
///
/// Without a hint, at most three bounded structural scans inspect the two
/// root identity attributes without decoding/copying pixels. Only a
/// unique complete interpretation with credible identities is materialized.
/// A hint still requires a complete scan and credible SOP identities.
/// No missing UID or compressed codec is guessed. The input allocation
/// becomes the little-endian binary value backing store.
///
/// # Errors
/// Returns a distinct recovery error when encoding, identity, resource limits
/// or materialization prevent safe recovery.
pub fn recover_native_dataset(
    input: Vec<u8>,
    syntax_hint: Option<&TransferSyntaxKind>,
    budget: &ParseBudget,
) -> Result<NativeDatasetRecovery, NativeRecoveryError> {
    recover_native_dataset_bytes(input.into(), syntax_hint, budget)
}

/// Share the encoded allocation with a caller retaining source bytes.
pub(super) fn recover_native_dataset_bytes(
    input: EncodedDicomBytes,
    syntax_hint: Option<&TransferSyntaxKind>,
    budget: &ParseBudget,
) -> Result<NativeDatasetRecovery, NativeRecoveryError> {
    if input.len() > budget.max_alloc_bytes {
        return Err(NativeRecoveryError::InputBudget);
    }
    let syntax = if let Some(syntax) = syntax_hint {
        probe(&input, syntax, budget, false)?;
        syntax.clone()
    } else {
        detect_native_syntax(&input, budget)?
    };
    let dataset = Dataset::parse_native(input, &syntax, budget).map_err(map_parse)?;
    Ok(NativeDatasetRecovery { dataset, syntax })
}

#[cfg(test)]
mod tests;
