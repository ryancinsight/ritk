//! User-guided masking, using the same transactional writer as general masking.
use super::super::{buffers, study, AnonymizeOptions, StudyAnonymizeError, StudyAnonymizeReport};
use super::{TextMaskEditor, TextMaskReport};
use std::{ops::ControlFlow, path::Path};

/// Mask only the regions selected by the editor in verified in-memory copies.
/// # Errors
/// Fail the entire selection on rejected source data, a failed edit or readback.
pub fn anonymize_dicom_buffers_with_editor(
    files: Vec<(&Path, &[u8])>,
    options: &AnonymizeOptions,
    editor: &mut impl TextMaskEditor,
) -> anyhow::Result<(super::super::CodedStudyFiles, TextMaskReport)> {
    let mut counts = TextMaskReport::default();
    let copies = buffers::export(files, options, None, Some(&mut counts), editor)?;
    Ok((copies, counts))
}

/// Mask only the regions selected by the editor during a directory export.
/// # Errors
/// Fail and roll back the selection on a failed edit, cancellation or verification error.
pub fn anonymize_dicom_selection_with_editor(
    input_root: &Path,
    instances: &[&Path],
    output: &Path,
    options: &AnonymizeOptions,
    progress: impl FnMut(TextMaskReport) -> ControlFlow<()>,
    editor: &mut impl TextMaskEditor,
) -> Result<(StudyAnonymizeReport, TextMaskReport), StudyAnonymizeError> {
    study::export(
        input_root,
        output,
        options,
        Some(instances),
        None,
        Some(progress),
        editor,
    )
}
