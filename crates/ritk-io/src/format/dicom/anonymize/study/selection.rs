//! Selection entry points.
use super::super::text_masking;
use super::*;
/// De-identify every DICOM instance under `input` into the empty folder `output`.
///
/// `input` is a study folder or a single instance. `output` is created when
/// missing, which requires its parent folder to exist, and receives the instances as `000001.dcm`, `000002.dcm`, ...,
/// numbered in the order their source paths sort; the source's folder and
/// file names are not copied. The export then passes
/// [`verify_dicom_instances`] with the source patient names and patient IDs
/// as prohibited values.
///
/// # Errors
/// Returns [`StudyAnonymizeError`] when a path cannot be resolved or listed,
/// when the output folder overlaps the source or is not empty, when the source
/// holds no instance, when a source file cannot be read at all or carries the
/// `DICM` prefix and does not open,
/// when an instance cannot be de-identified or written, or
/// when verification finds an issue. The run's export targets are removed
/// first; those whose removal failed, each of which may remain on disk, are
/// named by [`StudyAnonymizeError::Retained`].
pub fn anonymize_dicom_study(
    input: impl AsRef<Path>,
    output: impl AsRef<Path>,
    options: &AnonymizeOptions,
) -> Result<StudyAnonymizeReport, StudyAnonymizeError> {
    export(
        input.as_ref(),
        output.as_ref(),
        options,
        None,
        None,
        None::<text_masking::ProgressFn>,
        &mut text_masking::AllLines,
    )
    .map(|(report, _)| report)
}

/// De-identify the selected DICOM instance files into a separate empty folder.
///
/// Each path must resolve to a regular file within `input_root`. Files are
/// deduplicated and numbered in resolved path order. All instances share one
/// UID mapping and pass the same verification as [`anonymize_dicom_study`].
///
/// # Examples
/// ```no_run
/// use ritk_io::format::dicom::anonymize::{anonymize_dicom_selection, AnonymizeOptions};
/// use std::path::Path;
///
/// let instances = [Path::new("study/image.dcm")];
/// let report = anonymize_dicom_selection("study", &instances, "export", &AnonymizeOptions::default())?;
/// assert_eq!(report.instances_written, 1);
/// # Ok::<(), ritk_io::format::dicom::anonymize::StudyAnonymizeError>(())
/// ```
///
/// # Errors
/// Returns an error if the selection is empty or contains an unreadable,
/// out-of-root, or non-instance file, if the destination overlaps the input
/// or is nonempty, or if export or verification fails.
pub fn anonymize_dicom_selection(
    input_root: impl AsRef<Path>,
    instances: &[&Path],
    output: impl AsRef<Path>,
    options: &AnonymizeOptions,
) -> Result<StudyAnonymizeReport, StudyAnonymizeError> {
    export(
        input_root.as_ref(),
        output.as_ref(),
        options,
        Some(instances),
        None,
        None::<text_masking::ProgressFn>,
        &mut text_masking::AllLines,
    )
    .map(|(report, _)| report)
}

/// As [`anonymize_dicom_selection`], with local high-contrast text-line
/// detection on every retained native monochrome or RGB frame. May obscure
/// useful labels or miss text. Review the entire copy before sharing.
/// Progress fires after each frame and once after verification. Return `Break`
/// at either point to cancel and remove written files.
///
/// # Errors
/// Also rejects unsupported pixel layouts, conflicting whole-image clearing,
/// invalid flags and flagged instances with no detections. Enhanced retains
/// its unconditional rejection of flagged images.
pub fn anonymize_dicom_selection_with_text_masking(
    input_root: impl AsRef<Path>,
    instances: &[&Path],
    output: impl AsRef<Path>,
    options: &AnonymizeOptions,
    progress: impl FnMut(TextMaskReport) -> ControlFlow<()>,
) -> Result<(StudyAnonymizeReport, TextMaskReport), StudyAnonymizeError> {
    export(
        input_root.as_ref(),
        output.as_ref(),
        options,
        Some(instances),
        None,
        Some(progress),
        &mut text_masking::AllLines,
    )
}
