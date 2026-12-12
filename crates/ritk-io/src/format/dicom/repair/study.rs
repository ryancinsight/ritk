//! Study-level repair: a corrected copy of every instance under a folder tree.

use super::protection::ORIGINAL_ATTRIBUTES;
use super::{
    repair_values_with_locations, NativeRecoveryError, RepairError, RepairLocation, RepairSummary,
    UnresolvedRepairCounts,
};
use crate::format::dicom::anonymize::file_meta::align_media_storage_uid;
use crate::format::dicom::export_source::remove_written;
use crate::format::dicom::export_tree::{io_error, ExportEntry, ExportTree, ExportTreeError};
use crate::format::dicom::identity::uid_is_valid;
use ritk_dicom::dataset::{Dataset, DicomFile, DicomTag, Value};
use std::path::{Path, PathBuf};

mod source;

use source::RepairSource;

const SOP_CLASS_UID: DicomTag = DicomTag::new(0x0008, 0x0016);

/// Input admission for a repaired copy. Ordinary loading and anonymization
/// retain their own strict Part 10 contracts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum StudyRepairInput {
    /// Read framed Part 10 instances only (the existing API default).
    #[default]
    Part10Only,
    /// Also recover bare native datasets with uniquely supported syntax and
    /// existing, valid or losslessly repairable SOP identities.
    RecoverNative,
}

/// What a completed repair export wrote, corrected and left out.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct StudyRepairReport {
    /// Instances written to the output folder.
    pub instances_written: usize,
    /// Written instances with a rewritten value, realigned or recovered file metadata.
    pub instances_repaired: usize,
    /// Date, time and UID values rewritten across all instances.
    pub values: RepairSummary,
    /// Nonconformant DA/TM/UI values or representations retained for review.
    pub unresolved: UnresolvedRepairCounts,
    /// Written instances containing at least one unresolved value or element.
    pub instances_with_unresolved_values: usize,
    /// Instances whose file meta group named another SOP class or SOP
    /// instance than the data set and was set to the data set's.
    pub file_meta_uids_aligned: usize,
    /// Bare native instances for which Part 10 metadata was reconstructed.
    pub native_headers_recovered: usize,
    /// Framed instances whose missing 128-byte file preamble was restored.
    pub preambles_restored: usize,
    /// Retired standard and private Group Length elements removed from datasets.
    pub retired_group_lengths_removed: usize,
    /// Signature/MAC-bearing instances copied byte-for-byte without repair.
    /// The signatures have not been cryptographically verified.
    pub signed_instances_preserved: usize,
    /// Of the protected instances, those still missing Part 10 framing.
    pub signed_native_instances_preserved: usize,
    /// Files not recognized as DICOM under the selected input policy.
    pub non_dicom_skipped: usize,
    /// DICOMDIR indexes left out of the export.
    pub indexes_omitted: usize,
}

/// Why a repair export produced no output.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum StudyRepairError {
    /// The source cannot be resolved or listed, or the output folder
    /// cannot receive the export.
    #[error(transparent)]
    Tree(#[from] ExportTreeError),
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
    /// A likely bare DICOM instance could not be recovered without guessing.
    #[error("could not recover native DICOM instance: {source}")]
    NativeRecovery {
        /// Source name relative to the study root (potentially identifying).
        relative_path: PathBuf,
        /// The typed recovery failure, without original attribute text.
        #[source]
        source: NativeRecoveryError,
    },
    /// The source holds no DICOM instance.
    #[error("no DICOM instance found under {0:?}")]
    NoInstances(PathBuf),
    /// A source instance could not be repaired.
    #[error("instance {path:?} could not be repaired")]
    Instance {
        /// The source instance.
        path: PathBuf,
        /// The underlying failure.
        #[source]
        source: RepairError,
    },
    /// A repaired instance could not be written.
    #[error("repaired instance could not be written to {path:?}")]
    Write {
        /// The output path.
        path: PathBuf,
        /// The underlying failure.
        #[source]
        source: anyhow::Error,
    },
    /// The run failed and some of the files it wrote could not be removed.
    #[error("{} written file(s) could not be removed after a failed run", .paths.len())]
    Retained {
        /// The failure that ended the run.
        #[source]
        cause: Box<Self>,
        /// Export targets whose removal failed; each may remain on disk. A
        /// target whose write failed before its file was created can be
        /// among them.
        paths: Vec<PathBuf>,
    },
}

impl StudyRepairError {
    /// Describe a failed repair without source names, output paths or raw
    /// error chains. The structured error itself can contain identifiers.
    /// A failed rollback must remain visible even in an aggregate report.
    pub fn diagnostic(&self) -> String {
        match self {
            Self::Tree(ExportTreeError::OutputOverlapsInput { .. }) => {
                "DICOM repair output overlaps the source".to_owned()
            }
            Self::Tree(ExportTreeError::OutputNotEmpty(_)) => {
                "DICOM repair requires an empty output folder".to_owned()
            }
            Self::Tree(ExportTreeError::Io { action, .. }) => {
                format!("DICOM repair could not {action} the folder or entry")
            }
            Self::Unreadable { .. } => "DICOM instance could not be read".to_owned(),
            Self::NoInstances(_) => "No DICOM instances found".to_owned(),
            // These bounded diagnostics only display tags, limits and fixed
            // text. Never interpolate their underlying parser error chains.
            Self::NativeRecovery { source, .. } => {
                format!("DICOM recovery failed during repair. {source}")
            }
            Self::Instance { source, .. } => format!("DICOM repair failed. {source}"),
            Self::Write { .. } => "DICOM repair could not write the output".to_owned(),
            Self::Retained { cause, paths } => format!(
                "{}. Rollback could not remove {} output file(s)",
                cause.diagnostic(),
                paths.len()
            ),
        }
    }
}

fn failed(cause: StudyRepairError, written: &[PathBuf]) -> StudyRepairError {
    let paths = remove_written(written);
    if paths.is_empty() {
        cause
    } else {
        StudyRepairError::Retained {
            cause: Box::new(cause),
            paths,
        }
    }
}

/// Set Media Storage SOP Class UID (0002,0002) to the data set's SOPClassUID
/// when that is a single conformant UID naming another class (PS3.10 Table
/// 7.1-1); returns whether the file meta group changed.
fn align_media_storage_class(object: &mut DicomFile) -> bool {
    let class = object
        .element(SOP_CLASS_UID)
        .ok()
        .and_then(|element| element.to_str().ok())
        .map(|text| text.trim_end_matches(['\0', ' ']).to_owned())
        .filter(|uid| uid_is_valid(uid));
    let Some(class) = class else {
        return false;
    };
    if object.meta().media_storage_sop_class_uid() == class {
        return false;
    }
    object.update_meta(|meta| meta.media_storage_sop_class_uid = class);
    true
}

// PS3.5 Section 7.2 recommends discarding retired dataset group lengths
// rather than keeping stale values after rewriting metadata. Group 0002
// belongs to the file-meta writer; command and other reserved groups are
// not modified here. The value-repair preflight has already bounded depth.
fn remove_retired_group_lengths(dataset: &mut Dataset) -> usize {
    let tags: Vec<_> = dataset
        .iter()
        .map(|element| element.tag())
        .filter(|tag| tag.element == 0 && (8..0xfffe).contains(&tag.group))
        .collect();
    let mut removed = tags.len();
    for tag in tags {
        dataset.remove_element(tag);
    }
    for element in dataset.iter_mut() {
        if element.tag() == ORIGINAL_ATTRIBUTES {
            continue;
        }
        if let Value::Sequence(sequence) = element.value_mut() {
            for item in sequence.items_mut() {
                removed += remove_retired_group_lengths(item);
            }
        }
    }
    removed
}

// Register the target before writing so every failure follows the existing
// transactional removal policy, including partial writes of protected bytes.
fn write_target(
    entry: &ExportEntry,
    written: &mut Vec<PathBuf>,
    write: impl FnOnce() -> anyhow::Result<()>,
) -> Result<(), StudyRepairError> {
    written.push(entry.target.clone());
    if let Some(parent) = entry.target.parent() {
        std::fs::create_dir_all(parent)
            .map_err(io_error("create", parent))
            .map_err(StudyRepairError::Tree)
            .map_err(|cause| failed(cause, written))?;
    }
    write()
        .map_err(|source| StudyRepairError::Write {
            path: entry.target.clone(),
            source,
        })
        .map_err(|cause| failed(cause, written))
}

/// Write a repaired copy of every DICOM instance under `input` into the empty
/// folder `output`.
///
/// `input` is a study folder or a single instance; its layout is mirrored
/// below `output`, which is created when missing, and the source is never
/// modified. Each instance gets the value rewrites of [`repair_values_with_locations`],
/// a zero-filled preamble if absent and removal of retired dataset group lengths.
/// Existing Original Attributes Sequence history is not rewritten. Instances
/// containing digital-signature/MAC information are copied exactly, counted
/// separately and not claimed conformant or signature-verified;
/// then its file meta Media Storage SOP Class UID and SOP Instance UID are set
/// to the data set's SOPClassUID and SOPInstanceUID (PS3.10 Table 7.1-1), each
/// only when the data set value is a single conformant UID. Files read and
/// found without the `DICM` prefix (at byte 0 or 128), a data set stored
/// without the Part 10 header among them, are counted and not copied; a
/// DICOMDIR is counted and left out, because its records name the source
/// files.
///
/// # Errors
/// Returns [`StudyRepairError`] when the source cannot be resolved or listed,
/// when the output folder overlaps the source or is not empty, when the source
/// holds no instance, when a source file cannot be read at all or carries the
/// `DICM` prefix and does not open,
/// or when an instance cannot be repaired or written. Every
/// export target of the run is removed first; those whose removal failed, each
/// of which may remain on disk, are named by [`StudyRepairError::Retained`].
pub fn repair_dicom_study(
    input: impl AsRef<std::path::Path>,
    output: impl AsRef<std::path::Path>,
) -> Result<StudyRepairReport, StudyRepairError> {
    repair_dicom_study_with_locations(input, output, |_, _| {})
}

/// Write a repaired study and visit each retained unresolved metadata location.
///
/// The callback receives the mirrored path relative to the output folder
/// and the borrowed tag/sequence address. It never receives original value
/// text. Notifications are provisional until the export returns Ok: a later
/// file may fail and trigger rollback. No locations are retained or logged
/// by the library. Treat relative filenames as potentially identifying.
///
/// # Errors
/// Returns the same errors and rollback behavior as [`repair_dicom_study`].
pub fn repair_dicom_study_with_locations(
    input: impl AsRef<Path>,
    output: impl AsRef<Path>,
    emit: impl FnMut(&Path, RepairLocation<'_>),
) -> Result<StudyRepairReport, StudyRepairError> {
    repair_dicom_study_with_input(input, output, StudyRepairInput::Part10Only, emit)
}

/// Write a repaired copy with an explicit input admission policy.
///
/// Native recovery scans a single bounded input buffer for each source and
/// materializes only a uniquely identified, uncompressed dataset. Repair
/// happens before constructing new file metadata. Unrecognized sidecars
/// are counted; a selected file, DICOM-suffixed file, or structurally
/// recognized but unrecoverable instance fails the transactional export.
/// The original files are not altered. Callbacks have the same provisional
/// semantics as [`repair_dicom_study_with_locations`].
///
/// # Errors
/// Returns the existing transactional study repair errors, or a typed
/// native recovery error if an intended instance cannot be recovered.
pub fn repair_dicom_study_with_input(
    input: impl AsRef<Path>,
    output: impl AsRef<Path>,
    policy: StudyRepairInput,
    mut emit: impl FnMut(&Path, RepairLocation<'_>),
) -> Result<StudyRepairReport, StudyRepairError> {
    let tree = ExportTree::plan(input.as_ref(), output.as_ref(), None)?;
    let mut report = StudyRepairReport::default();
    let mut written: Vec<PathBuf> = Vec::new();
    for entry in tree.entries() {
        let relative = entry
            .target
            .strip_prefix(tree.destination())
            .expect("planned target is below export destination");
        let selected = tree.source() == entry.source;
        let source = source::read(&entry.source, relative, policy, selected)
            .map_err(|cause| failed(cause, &written))?;
        let mut instance = match source {
            RepairSource::Instance(instance) => instance,
            RepairSource::Protected { bytes, native } => {
                write_target(entry, &mut written, || {
                    std::fs::write(&entry.target, &bytes)?;
                    Ok(())
                })?;
                report.signed_instances_preserved += 1;
                report.signed_native_instances_preserved += usize::from(native);
                continue;
            }
            RepairSource::Index => {
                report.indexes_omitted += 1;
                continue;
            }
            RepairSource::NotDicom => {
                report.non_dicom_skipped += 1;
                continue;
            }
        };
        let recovered = instance.is_native();
        let values = match repair_values_with_locations(instance.dataset_mut(), |location| {
            emit(relative, location);
        }) {
            Ok(values) => values,
            Err(source) => {
                let path = entry.source.clone();
                return Err(failed(
                    StudyRepairError::Instance { path, source },
                    &written,
                ));
            }
        };
        let mut object = instance.into_file().map_err(|source| {
            failed(
                StudyRepairError::NativeRecovery {
                    relative_path: relative.to_path_buf(),
                    source,
                },
                &written,
            )
        })?;
        let restored = object.restore_part10_preamble();
        let retired = remove_retired_group_lengths(&mut object);
        let class_aligned = align_media_storage_class(&mut object);
        let aligned = align_media_storage_uid(&mut object) || class_aligned;
        write_target(entry, &mut written, || object.write_to_file(&entry.target))?;
        report.values.dates += values.rewritten.dates;
        report.values.times += values.rewritten.times;
        report.values.uids += values.rewritten.uids;
        report.unresolved.dates += values.unresolved.dates;
        report.unresolved.times += values.unresolved.times;
        report.unresolved.uids += values.unresolved.uids;
        report.unresolved.nontext_elements += values.unresolved.nontext_elements;
        report.instances_with_unresolved_values += usize::from(values.unresolved.has_unresolved());
        report.file_meta_uids_aligned += usize::from(aligned);
        report.native_headers_recovered += usize::from(recovered);
        report.preambles_restored += usize::from(restored);
        report.retired_group_lengths_removed += retired;
        report.instances_repaired += usize::from(
            recovered
                || aligned
                || restored
                || retired != 0
                || values.rewritten != RepairSummary::default(),
        );
    }
    if written.is_empty() {
        return Err(StudyRepairError::NoInstances(tree.source().to_path_buf()));
    }
    report.instances_written = written.len();
    Ok(report)
}

#[cfg(test)]
mod tests;
