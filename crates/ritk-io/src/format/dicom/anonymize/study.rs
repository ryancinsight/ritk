//! Study-level de-identification: every instance under a folder tree.
//!
//! # Invariants
//! - The source is never modified: [`ExportTree`] refuses an output folder
//!   that overlaps the source or holds entries.
//! - A run that fails after its first write removes its export targets before
//!   the error is returned; [`StudyAnonymizeError::Retained`] names those whose
//!   removal failed, each of which may remain on disk. An output folder the run
//!   created stays.
//! - No source folder or file name is copied: exported instances are named
//!   `000001.dcm`, `000002.dcm`, ... in the order their sources sort by path,
//!   directly in the output folder.
//! - Each patient name and patient ID read from the source — together with
//!   the names' components, the other patient IDs and names, and the
//!   accession number — is a prohibited value for the verification of
//!   every exported instance.
//! - A DICOMDIR is not exported: its records name the source files and repeat
//!   patient attributes, so the copy would describe another file set.
//! - A source file that cannot be read at all, or that carries the `DICM`
//!   prefix (at byte 0 or 128) and does not open, ends the run. A file that
//!   is read and carries no prefix is counted and left out of a study
//!   export, and ends a selection export that names it.
//! - Enhanced study and buffer exports omit secondary captures, protocol
//!   images and encapsulated or structured documents. Positive or invalid
//!   burned-in flags on retained images abort the export. Unflagged embedded
//!   text still requires pixel review.

use super::verify::{verify_dicom_instances, VerifyIssue, VerifyOptions};
use super::{coded_study, AnonymizeOptions, TextMaskReport};
use crate::format::dicom::export_source::{
    numbered_instance_path, read_source, remove_written, Source,
};
use crate::format::dicom::export_tree::{io_error, ExportTree, ExportTreeError};
use ritk_dicom::dataset::DicomFile;
use ritk_dicom::dataset::DicomTag;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};

const PATIENT_NAME: DicomTag = DicomTag::new(0x0010, 0x0010);
const PATIENT_ID: DicomTag = DicomTag::new(0x0010, 0x0020);

/// What a completed study export wrote and left out.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StudyAnonymizeReport {
    /// Instances de-identified, written and verified.
    pub instances_written: usize,
    /// Source files read and found without the `DICM` prefix, which were
    /// not copied.
    pub non_dicom_skipped: usize,
    /// DICOMDIR indexes left out of the export.
    pub indexes_omitted: usize,
    /// Presentation captures and protocol documents excluded before rewriting.
    pub presentations_omitted: usize,
    /// Elements removed across all instances.
    pub tags_deleted: usize,
    /// Elements emptied across all instances.
    pub tags_zeroed: usize,
    /// UID values replaced across all instances.
    pub uids_remapped: usize,
    /// Private elements removed across all instances.
    pub private_tags_removed: usize,
}

/// Why a study export produced no output.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum StudyAnonymizeError {
    /// Metadata warns that identifying text may be embedded in the pixels.
    #[error("Burned-in annotation flagged. Review and clean pixels before export.")]
    BurnedAnnotation,
    /// Text masking requires validated native image frames and no whole-image clearing.
    #[error("Cannot mask text. Check native 8/16-bit grayscale or 8-bit RGB pixel data.")]
    TextMasking,
    /// The caller requested cancellation before publication.
    #[error("Text masking cancelled.")]
    MaskingCancelled,
    /// The output folder cannot receive the export.
    #[error(transparent)]
    Tree(#[from] ExportTreeError),
    /// A selected file is a DICOMDIR, or was read and carries no `DICM`
    /// prefix.
    #[error("selected file {0:?} is not a readable DICOM instance")]
    SelectedInstance(PathBuf),
    /// A source file cannot be read at all, or carries the `DICM` prefix
    /// (at byte 0 or 128) and does not open as a DICOM instance.
    #[error("DICOM file {path:?} could not be read")]
    Unreadable {
        /// The source file.
        path: PathBuf,
        /// The underlying failure.
        #[source]
        source: anyhow::Error,
    },
    /// The source holds no DICOM instance to export.
    #[error("no DICOM instance found under {0:?}")]
    NoInstances(PathBuf),
    /// A source instance could not be de-identified or written.
    #[error("instance {path:?} could not be de-identified")]
    Instance {
        /// The source instance.
        path: PathBuf,
        /// The underlying failure.
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },
    /// Exported instances failed the export gate; each issue is paired with
    /// the source instance whose export raised it.
    #[error("{} verification issue(s) in the export", .0.len())]
    Verification(Vec<(PathBuf, VerifyIssue)>),
    /// The run failed and some of the files it wrote could not be removed.
    #[error("{cause}; {} written file(s) could not be removed", .paths.len())]
    Retained {
        /// The failure that ended the run.
        cause: Box<Self>,
        /// Export targets whose removal failed; each may remain on disk. A
        /// target whose write failed before its file was created can be
        /// among them.
        paths: Vec<PathBuf>,
    },
}

fn identifier(object: &DicomFile, tag: DicomTag) -> Option<String> {
    let element = object.element(tag).ok()?;
    let text = element.to_str().ok()?;
    let value = text.trim_matches(|c: char| c.is_whitespace() || c == '\0');
    (!value.is_empty()).then(|| value.to_owned())
}

/// Classify original metadata before removal. Absence of a flag is no
/// guarantee that the pixels are safe to distribute.
pub(super) fn exportable(
    object: &DicomFile,
    options: &AnonymizeOptions,
) -> Result<bool, StudyAnonymizeError> {
    if !matches!(options.profile, super::AnonymizationProfile::Enhanced) {
        return Ok(true);
    }
    let sop = identifier(object, DicomTag::new(8, 0x16)).unwrap_or_default();
    let kind = identifier(object, DicomTag::new(8, 8))
        .unwrap_or_default()
        .to_ascii_uppercase();
    let excluded = |uid: &str| {
        let class = uid
            .trim()
            .strip_prefix("1.2.840.10008.5.1.4.1.1.")
            .unwrap_or("");
        class == "7" || ["7.", "88.", "104."].iter().any(|p| class.starts_with(p))
    };
    if excluded(&sop)
        || excluded(object.meta().media_storage_sop_class_uid())
        || kind.split('\\').map(str::trim).any(|v| {
            matches!(
                v,
                "CT_SOM5 PROT"
                    | "SCREEN SAVE"
                    | "SCREEN_SAVE"
                    | "DOSE_INFO"
                    | "DOSE REPORT"
                    | "PROTOCOL"
            )
        })
    {
        return Ok(false);
    }
    let burned = DicomTag::new(0x28, 0x301);
    if object.element(burned).is_ok()
        && !identifier(object, burned).is_some_and(|v| v.eq_ignore_ascii_case("NO"))
    {
        return Err(StudyAnonymizeError::BurnedAnnotation);
    }
    Ok(true)
}

const OTHER_PATIENT_IDS: DicomTag = DicomTag::new(0x0010, 0x1000);
const OTHER_PATIENT_NAMES: DicomTag = DicomTag::new(0x0010, 0x1001);
const ACCESSION_NUMBER: DicomTag = DicomTag::new(0x0008, 0x0050);

/// Add one identifying value to the prohibited set, together with its
/// components where the value is structured.
///
/// A value equal to either replacement is never added: the anonymized
/// output legitimately carries the replacements, so prohibiting one would
/// report every export as a leak. Person names are also added component
/// by component — split on the PN group delimiters `^` and `=` — because
/// free text quotes a name part ("John follow-up") far more often than
/// the full PN string; components shorter than three characters are too
/// common to scan for. Multi-valued entries are split on `\`.
fn add_identifier(
    prohibited: &mut BTreeSet<String>,
    value: &str,
    options: &AnonymizeOptions,
    name_components: bool,
) {
    let is_replacement =
        |candidate: &str| candidate == options.patient_name || candidate == options.patient_id;
    for part in value.split('\\') {
        let part = part.trim();
        if !part.is_empty() && !is_replacement(part) {
            prohibited.insert(part.to_owned());
        }
        if name_components {
            for component in part.split(['^', '=']) {
                let component = component.trim();
                if component.chars().count() >= 3 && !is_replacement(component) {
                    prohibited.insert(component.to_owned());
                }
            }
        }
    }
}

/// Identifiers read from a source object for the verification gate: the
/// patient name and ID, the components of both names, the other patient
/// IDs and names, and the accession number. Every one of these values is
/// identifying in a kept free-text field even when the element that
/// carried it was itself emptied or replaced.
pub(super) fn source_identifiers(
    object: &DicomFile,
    options: &AnonymizeOptions,
    prohibited: &mut BTreeSet<String>,
) {
    if let Some(name) = identifier(object, PATIENT_NAME) {
        add_identifier(prohibited, &name, options, true);
    }
    if let Some(id) = identifier(object, PATIENT_ID) {
        add_identifier(prohibited, &id, options, false);
    }
    if let Some(other_ids) = identifier(object, OTHER_PATIENT_IDS) {
        add_identifier(prohibited, &other_ids, options, false);
    }
    if let Some(other_names) = identifier(object, OTHER_PATIENT_NAMES) {
        add_identifier(prohibited, &other_names, options, true);
    }
    if let Some(step) = identifier(object, DicomTag::new(0x0040, 0x0009)) {
        add_identifier(prohibited, &step, options, false);
    }
    if let Some(accession) = identifier(object, ACCESSION_NUMBER) {
        add_identifier(prohibited, &accession, options, false);
    }
}

fn failed(cause: StudyAnonymizeError, written: &[PathBuf]) -> StudyAnonymizeError {
    let paths = remove_written(written);
    if paths.is_empty() {
        cause
    } else {
        StudyAnonymizeError::Retained {
            cause: Box::new(cause),
            paths,
        }
    }
}

/// De-identify one parsed instance and write it to `target`.
fn export_instance(
    object: DicomFile,
    source: &Path,
    target: &Path,
    options: &AnonymizeOptions,
    report: &mut StudyAnonymizeReport,
    mut audit: Option<&mut coded_study::Audit>,
    prepare: impl FnOnce(&mut DicomFile) -> Result<(), StudyAnonymizeError>,
) -> Result<(), StudyAnonymizeError> {
    let instance_error =
        |error: Box<dyn std::error::Error + Send + Sync>| StudyAnonymizeError::Instance {
            path: source.to_path_buf(),
            source: error,
        };
    let (anonymized, result, original) =
        coded_study::rewrite(object, options, audit.as_deref_mut(), prepare).map_err(|error| {
            // Preserve both typed cancellation and coded desktop diagnostics.
            match error.downcast::<StudyAnonymizeError>() {
                Ok(error) => error,
                Err(error) => match error.downcast::<coded_study::CodedExportError>() {
                    Ok(coded) => instance_error(Box::new(coded)),
                    Err(source) => instance_error(source.into()),
                },
            }
        })?;
    if let Some(parent) = target.parent() {
        std::fs::create_dir_all(parent).map_err(io_error("create", parent))?;
    }
    anonymized
        .write_to_file(target)
        .map_err(|error| instance_error(error.into()))?;
    if let (Some(audit), Some(original)) = (audit, original) {
        let copy = coded_study::read(target).map_err(|error| instance_error(error.into()))?;
        audit
            .compare(&original, &copy, &options.patient_id)
            .map_err(|error| instance_error(error.into()))?;
    }
    report.tags_deleted += result.tags_deleted;
    report.tags_zeroed += result.tags_zeroed;
    report.uids_remapped += result.uids_remapped;
    report.private_tags_removed += result.private_tags_removed;
    Ok(())
}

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
        None::<super::text_masking::ProgressFn>,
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
        None::<super::text_masking::ProgressFn>,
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
    )
}

pub(super) fn export(
    input: &Path,
    output: &Path,
    options: &AnonymizeOptions,
    selected: Option<&[&Path]>,
    mut audit: Option<&mut coded_study::Audit>,
    mut progress: Option<impl FnMut(TextMaskReport) -> ControlFlow<()>>,
) -> Result<(StudyAnonymizeReport, TextMaskReport), StudyAnonymizeError> {
    let mut masked = TextMaskReport::default();
    let tree = ExportTree::plan(input, output, selected)?;
    let mut report = StudyAnonymizeReport::default();
    let mut written: Vec<PathBuf> = Vec::new();
    let mut sources: BTreeMap<PathBuf, &Path> = BTreeMap::new();
    let mut prohibited: BTreeSet<String> = BTreeSet::new();
    for entry in tree.entries() {
        let path = entry.source.as_path();
        let source = if audit.is_some() {
            coded_study::read_source(path).map_or_else(
                Source::Unreadable,
                crate::format::dicom::export_source::classify_part10,
            )
        } else {
            read_source(path)
        };
        let object = match source {
            Source::Instance(object) => *object,
            Source::Unreadable(source) => {
                let path = path.to_path_buf();
                return Err(failed(
                    StudyAnonymizeError::Unreadable { path, source },
                    &written,
                ));
            }
            Source::Index | Source::NotDicom if selected.is_some() => {
                return Err(failed(
                    StudyAnonymizeError::SelectedInstance(path.to_path_buf()),
                    &written,
                ));
            }
            Source::Index => {
                report.indexes_omitted += 1;
                continue;
            }
            Source::NotDicom => {
                report.non_dicom_skipped += 1;
                continue;
            }
        };
        source_identifiers(&object, options, &mut prohibited);
        if !exportable(&object, options).map_err(|cause| failed(cause, &written))? {
            report.presentations_omitted += 1;
            continue;
        }
        // The target joins the removal list before the write so a truncated
        // file left by a failed write is removed with the rest.
        let target = numbered_instance_path(tree.destination(), written.len() + 1);
        written.push(target.clone());
        sources.insert(target.clone(), path);
        if let Err(cause) = export_instance(
            object,
            path,
            &target,
            options,
            &mut report,
            audit.as_deref_mut(),
            |object| {
                if let Some(notify) = progress.as_mut() {
                    masked.apply(object, options, Some(notify))
                } else {
                    Ok(())
                }
            },
        ) {
            return Err(failed(cause, &written));
        }
    }
    if written.is_empty() {
        return Err(StudyAnonymizeError::NoInstances(
            tree.source().to_path_buf(),
        ));
    }

    let gate = VerifyOptions {
        prohibited_values: prohibited.into_iter().collect(),
        ..VerifyOptions::default()
    };
    let issues = verify_dicom_instances(&written, &gate);
    if !issues.is_empty() {
        let issues = issues
            .into_iter()
            .map(|(target, issue)| {
                let source = sources
                    .get(&target)
                    .map_or(target, |source| source.to_path_buf());
                (source, issue)
            })
            .collect();
        return Err(failed(StudyAnonymizeError::Verification(issues), &written));
    }
    report.instances_written = written.len();
    if progress.is_some_and(|mut notify| notify(masked).is_break()) {
        return Err(failed(StudyAnonymizeError::MaskingCancelled, &written));
    }
    Ok((report, masked))
}
