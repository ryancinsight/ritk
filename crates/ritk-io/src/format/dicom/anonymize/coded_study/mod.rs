//! Coded classic CT (SUNRISE-II v1.0 §§4–6) and MR planning copies.
//!
//! A subject code is the only editable input. Basic keeps too much free text.
//! Enhanced alone clears mandatory study timestamps. Reuse the Enhanced walk,
//! preserve known top-level study fields, mark missing-field substitutions, and audit serialized copies
//! before delivery. A separate type prevents callers from switching off UID or
//! private-tag protection, supplying an identifying name, or zeroing the image.
//! Both destinations share the same checks. Neither asserts full de-identification.
//! An institution must authorize date retention and review the pixels.
mod clock;
pub use clock::StudyClock;
mod confidentiality;
mod retention;
pub(super) mod review;
mod transcode;

use super::{
    buffers, study, AnonymizeOptions, StudyAnonymizeError, StudyAnonymizeReport, SubjectId,
    SunriseIiProfile, TextMaskReport,
};
pub(super) use retention::{rewrite, Audit};
use ritk_dicom::dataset::{DicomFile, DicomTag as Tag};
use std::ops::ControlFlow;
use std::path::Path;

/// Verified output with the provenance of its study clock. Debug
/// deliberately omits all file contents.
#[must_use]
pub struct CodedStudyExport<T> {
    /// A disk report or the complete set of verified Part 10 files.
    pub output: T,
    /// Substitutions are local compatibility values, never recovered study times.
    pub clock: StudyClock,
}

/// Output and conversion count from one completed, verified transaction.
#[derive(Debug)]
#[must_use]
#[non_exhaustive]
pub struct CodedStudyReport<T> {
    /// Coded files or disk results with clock provenance.
    pub export: CodedStudyExport<T>,
    /// Instances decoded, checked sample by sample and written as Explicit VR Little Endian.
    pub converted: usize,
    /// Images with prior loss or uncertain compression. Any such image restricts the entire copy to review.
    pub review_only: usize,
}

impl Audit {
    fn finish<T>(self, output: T) -> CodedStudyReport<T> {
        CodedStudyReport {
            export: CodedStudyExport {
                output,
                clock: self.clock,
            },
            converted: self.converted,
            review_only: self.review_only,
        }
    }
}

impl<T> std::fmt::Debug for CodedStudyExport<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CodedStudyExport")
            .field("clock", &self.clock)
            .finish_non_exhaustive()
    }
}

/// Numbered, verified DICOM files held in memory until delivery.
pub type CodedStudyFiles = Vec<(String, Vec<u8>)>;

/// A diagnostic safe for the export UI. No source paths, values or identifiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum CodedExportError {
    #[error(
        "Enter the assigned subject code in {format} format.",
        format = SunriseIiProfile::SUBJECT_ID_FORMAT
    )]
    Code,
    #[error("Check required attribute {0}. Obtain a complete source export.")]
    Attribute(Tag),
    #[error("Cannot verify lossless encoding. Check source compression.")]
    Syntax,
    #[error("Select one consistent study of classic CT or MRI images.")]
    Study,
    #[error("Study dates or times disagree. Check the original series.")]
    Clock,
    #[error("Burned-in annotation flag. Check pixels at the source.")]
    Annotation,
    #[error("Text masking cancelled. Copy removed.")]
    Cancelled,
    #[error("Text masking requires native uncompressed pixel data. Check the source.")]
    TextMasking,
    #[error("Metadata verification failed. Check the source with engineering.")]
    Verification,
    #[error("Check the source selection and use a separate empty output folder.")]
    Files,
    #[error("Cleanup failed. Quarantine the destination and contact engineering.")]
    Cleanup,
    #[error("Could not generate fresh identifiers.")]
    Randomness,
}

/// Reduce a transaction error to a diagnostic that cannot expose source data.
impl From<StudyAnonymizeError> for CodedExportError {
    fn from(error: StudyAnonymizeError) -> Self {
        match error {
            StudyAnonymizeError::MaskingCancelled => CodedExportError::Cancelled,
            StudyAnonymizeError::TextMasking => CodedExportError::TextMasking,
            StudyAnonymizeError::Retained { .. } => CodedExportError::Cleanup,
            StudyAnonymizeError::BurnedAnnotation => CodedExportError::Annotation,
            StudyAnonymizeError::Verification(_) => CodedExportError::Verification,
            StudyAnonymizeError::Instance { source, .. } => source
                .downcast_ref::<CodedExportError>()
                .copied()
                .unwrap_or(CodedExportError::Verification),
            StudyAnonymizeError::Unreadable { source, .. } => safe_error(&source),
            _ => CodedExportError::Files,
        }
    }
}

/// A validated, operator-supplied subject code for a single CT or MRI study,
/// exported under [`SunriseIiProfile`]. The code is absent from debug logs.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct CodedStudyProfile {
    id: SubjectId,
    local_review: bool,
}

impl std::fmt::Debug for CodedStudyProfile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("CodedStudyProfile")
    }
}

impl From<SubjectId> for CodedStudyProfile {
    /// Use a code validated by a configured [`SunriseIiProfile`] pattern.
    fn from(id: SubjectId) -> Self {
        Self {
            id,
            local_review: false,
        }
    }
}

impl CodedStudyProfile {
    /// Validate syntax only, against
    /// [`SunriseIiProfile::DEFAULT_SUBJECT_ID_PATTERN`]. The operator verifies
    /// the assignment independently. For another format, validate with
    /// [`SunriseIiProfile::with_subject_id_pattern`] and convert the
    /// [`SubjectId`].
    ///
    /// # Errors
    /// Rejects any input outside the ASCII pattern `S2-[0-9]{2}-[0-9]{3}`.
    pub fn new(code: &str) -> Result<Self, CodedExportError> {
        SunriseIiProfile::default()
            .subject_id(code)
            .map(Self::from)
            .map_err(|_| CodedExportError::Code)
    }

    /// Allow verified local review copies for lossy and mixed-mode sources.
    /// Review-only images carry a generated Derivation Description. Check
    /// [CodedStudyReport::review_only] before any use. Do not deliver such
    /// copies for treatment planning. The default profile still rejects them.
    #[must_use]
    pub const fn for_local_review(self) -> Self {
        Self {
            local_review: true,
            ..self
        }
    }

    fn options(self) -> Result<AnonymizeOptions, CodedExportError> {
        SunriseIiProfile::options(self.id).map_err(|_| CodedExportError::Randomness)
    }

    /// Export the selected instances into a separate empty folder. Check pixels
    /// and the right to retain dates before using this operation.
    ///
    /// # Errors
    /// Rejects mixed studies, incomplete or unverified copies and, by default, lossy sources. A cleanup error
    /// means a partial folder may remain and must be quarantined.
    pub fn export_selection(
        self,
        root: &Path,
        paths: &[&Path],
        output: &Path,
    ) -> Result<CodedStudyExport<StudyAnonymizeReport>, CodedExportError> {
        self.export_selection_report(root, paths, output)
            .map(|report| report.export)
    }

    /// Export to disk and count conversions in the verified copy.
    ///
    /// # Errors
    /// As for [Self::export_selection]. A failed export yields no report.
    pub fn export_selection_report(
        self,
        root: &Path,
        paths: &[&Path],
        output: &Path,
    ) -> Result<CodedStudyReport<StudyAnonymizeReport>, CodedExportError> {
        self.write_selection(
            root,
            paths,
            output,
            None::<super::text_masking::ProgressFn>,
            &mut super::text_masking::AllLines,
        )
        .map(|(copy, _)| copy)
    }

    /// Produce a coded review copy with detected text lines overwritten.
    /// This changes image values. Do not use where original pixels are required.
    /// Review every image for missed text and obscured anatomy before sharing.
    ///
    /// # Errors
    /// All [Self::export_selection] checks apply, including rejection of flagged
    /// images. Reject unsupported layouts. Break after any frame or after
    /// verification to cancel and roll back the entire selection.
    pub fn export_selection_with_text_masking(
        self,
        root: &Path,
        paths: &[&Path],
        output: &Path,
        progress: impl FnMut(TextMaskReport) -> ControlFlow<()>,
    ) -> Result<(CodedStudyExport<StudyAnonymizeReport>, TextMaskReport), CodedExportError> {
        self.export_selection_with_editor(
            root,
            paths,
            output,
            progress,
            &mut super::text_masking::AllLines,
        )
    }

    /// Apply the supplied local editor to each admitted frame before writing.
    /// # Errors
    /// As for [Self::export_selection_with_text_masking]. Invalid edits roll back the export.
    pub fn export_selection_with_editor(
        self,
        root: &Path,
        paths: &[&Path],
        output: &Path,
        progress: impl FnMut(TextMaskReport) -> ControlFlow<()>,
        editor: &mut impl super::TextMaskEditor,
    ) -> Result<(CodedStudyExport<StudyAnonymizeReport>, TextMaskReport), CodedExportError> {
        self.export_selection_report_with_editor(root, paths, output, progress, editor)
            .map(|(report, counts)| (report.export, counts))
    }

    /// Export to disk and count conversions in the verified copy.
    ///
    /// # Errors
    /// As for [Self::export_selection_with_editor]. A failed export yields no report.
    pub fn export_selection_report_with_editor(
        self,
        root: &Path,
        paths: &[&Path],
        output: &Path,
        progress: impl FnMut(TextMaskReport) -> ControlFlow<()>,
        editor: &mut impl super::TextMaskEditor,
    ) -> Result<(CodedStudyReport<StudyAnonymizeReport>, TextMaskReport), CodedExportError> {
        self.write_selection(root, paths, output, Some(progress), editor)
    }

    fn write_selection(
        self,
        root: &Path,
        paths: &[&Path],
        output: &Path,
        progress: Option<impl FnMut(TextMaskReport) -> ControlFlow<()>>,
        editor: &mut impl super::TextMaskEditor,
    ) -> Result<(CodedStudyReport<StudyAnonymizeReport>, TextMaskReport), CodedExportError> {
        let mut audit = Audit::new(self.id, self.local_review);
        let (output, counts) = study::export(
            root,
            output,
            &self.options()?,
            Some(paths),
            Some(&mut audit),
            progress,
            editor,
        )?;
        Ok((audit.finish(output), counts))
    }

    /// Export verified, neutral Part 10 files in source path order in memory.
    ///
    /// # Errors
    /// Same image and privacy checks as [Self::export_selection]. Failure returns no files.
    pub fn export_buffers(
        self,
        files: Vec<(&Path, &[u8])>,
    ) -> Result<CodedStudyExport<CodedStudyFiles>, CodedExportError> {
        self.export_buffers_report(files)
            .map(|report| report.export)
    }

    /// Export to memory and count conversions in the verified copy.
    ///
    /// # Errors
    /// As for [Self::export_buffers]. A failed export yields no report.
    pub fn export_buffers_report(
        self,
        files: Vec<(&Path, &[u8])>,
    ) -> Result<CodedStudyReport<CodedStudyFiles>, CodedExportError> {
        self.write_buffers(files, None, &mut super::text_masking::AllLines)
    }

    /// In-memory equivalent of [Self::export_selection_with_text_masking].
    /// The output contains modified image values and requires visual review.
    ///
    /// # Errors
    /// Reject the whole study if any source cannot be scanned or verified.
    pub fn export_buffers_with_text_masking(
        self,
        files: Vec<(&Path, &[u8])>,
    ) -> Result<(CodedStudyExport<CodedStudyFiles>, TextMaskReport), CodedExportError> {
        self.export_buffers_with_editor(files, &mut super::text_masking::AllLines)
    }

    /// Return verified coded copies with masks selected on the source pixels.
    /// # Errors
    /// Reject the entire selection on a failed edit, admission or readback.
    pub fn export_buffers_with_editor(
        self,
        files: Vec<(&Path, &[u8])>,
        editor: &mut impl super::TextMaskEditor,
    ) -> Result<(CodedStudyExport<CodedStudyFiles>, TextMaskReport), CodedExportError> {
        self.export_buffers_report_with_editor(files, editor)
            .map(|(report, counts)| (report.export, counts))
    }

    /// Export to memory and count conversions in the verified copy.
    ///
    /// # Errors
    /// As for [Self::export_buffers_with_editor]. A failed export yields no report.
    pub fn export_buffers_report_with_editor(
        self,
        files: Vec<(&Path, &[u8])>,
        editor: &mut impl super::TextMaskEditor,
    ) -> Result<(CodedStudyReport<CodedStudyFiles>, TextMaskReport), CodedExportError> {
        let mut counts = TextMaskReport::default();
        let copy = self.write_buffers(files, Some(&mut counts), editor)?;
        Ok((copy, counts))
    }

    fn write_buffers(
        self,
        files: Vec<(&Path, &[u8])>,
        report: Option<&mut TextMaskReport>,
        editor: &mut impl super::TextMaskEditor,
    ) -> Result<CodedStudyReport<CodedStudyFiles>, CodedExportError> {
        let mut audit = Audit::new(self.id, self.local_review);
        let output = buffers::export(files, &self.options()?, Some(&mut audit), report, editor)
            .map_err(|e| safe_error(&e))?;
        Ok(audit.finish(output))
    }
}

fn safe_error(error: &anyhow::Error) -> CodedExportError {
    if matches!(
        error.downcast_ref::<StudyAnonymizeError>(),
        Some(StudyAnonymizeError::TextMasking)
    ) {
        return CodedExportError::TextMasking;
    }
    if matches!(
        error.downcast_ref::<StudyAnonymizeError>(),
        Some(StudyAnonymizeError::BurnedAnnotation)
    ) {
        return CodedExportError::Annotation;
    }
    error
        .downcast_ref::<CodedExportError>()
        .copied()
        .unwrap_or(CodedExportError::Verification)
}

/// The general reader supplies a default when (0002,0001) is missing.
/// Check the original ordered Explicit VR LE meta bytes before parsing.
/// After the preamble, prefix and 12-byte group length element, the first
/// required element is version (OB, two bytes), PS3.10 §7.1. The writer emits
/// [0,1]. Require an exact match here for Table B preservation, even when a
/// general reader could ignore the other version bits.
fn verify_version(bytes: &[u8]) -> anyhow::Result<()> {
    const VERSION: &[u8] = b"\x02\x00\x01\x00OB\x00\x00\x02\x00\x00\x00\x00\x01";
    let start = 128 + 4 + 12;
    if bytes.get(128..132) != Some(b"DICM")
        || bytes.get(start..start + VERSION.len()) != Some(VERSION)
    {
        return Err(CodedExportError::Attribute(Tag::new(0x0002, 0x0001)).into());
    }
    Ok(())
}

pub(super) fn parse_source(bytes: &[u8]) -> anyhow::Result<DicomFile> {
    verify_version(bytes)?;
    crate::format::dicom::classic::parse_source(bytes, &ritk_dicom::ParseBudget::DEFAULT)
}

pub(super) fn read_source(path: &Path) -> anyhow::Result<DicomFile> {
    let budget = &ritk_dicom::ParseBudget::DEFAULT;
    let bytes = ritk_dicom::read_file_with_budget(path, budget)?;
    verify_version(&bytes)?;
    crate::format::dicom::classic::parse_owned(bytes, budget)
}

pub(super) fn parse(bytes: Vec<u8>) -> anyhow::Result<DicomFile> {
    verify_version(&bytes)?;
    DicomFile::parse(bytes.into(), &ritk_dicom::ParseBudget::DEFAULT)
}

pub(super) fn read(path: &Path) -> anyhow::Result<DicomFile> {
    parse(ritk_dicom::read_file_with_budget(
        path,
        &ritk_dicom::ParseBudget::DEFAULT,
    )?)
}
