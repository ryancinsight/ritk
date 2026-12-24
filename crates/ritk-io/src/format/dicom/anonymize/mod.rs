//! DICOM de-identification and anonymization — PS 3.15 Annex E.
//!
//! # Design
//! - `anonymize_object` is the canonical entry point for single-object mutation.
//! - `anonymize_dicom_file` wraps open + anonymize + write.
//! - `anonymize_dicom_directory` batches over the files directly in a directory.
//! - UID replacement uses a deterministic SHA-256-derived UUIDv8 mapping.
//!   Use a secret salt where linkage to known source UIDs must be discouraged.
//!
//! # Invariants
//! - Non-DICOM files in directory mode are skipped silently.
//! - Tag actions and private-tag removal apply to existing attributes at every
//!   sequence nesting level.
//! - A new Part 10 envelope keeps only transfer syntax, storage class and
//!   storage instance UID, aligned to a valid data-set UID when present.
//!   The output uses RITK implementation identifiers and a neutral preamble.
//! - Remove inherited de-identification assertions without adding new ones.
//!   Scoped exports do not attest to identity removal or Annex E conformance.
//! - Group 0002 elements are removed from data sets at every sequence depth.
//! - Outside the opt-in text masking exports, the default keeps every stored
//!   pixel value; only bits outside Bits Stored / High Bit are rewritten.
//! - Every element of overlay groups 6000–601E (even) is removed.
//! - Same `(original_uid, salt)` always produces the same replacement UID.
//! - Every count in [`AnonymizeResult`] is taken from the mutation that produced
//!   it, never from a prior survey of candidates, so the report can only
//!   under-state what happened, never over-state it.
//! - An incomplete header or requested pixel-clearing step returns an error;
//!   the object it would have described is never returned as a success.

mod action;
mod buffers;
pub use buffers::{anonymize_dicom_buffers, anonymize_dicom_buffers_with_text_masking};
mod text_masking;
pub use text_masking::exports::{
    anonymize_dicom_buffers_with_editor, anonymize_dicom_selection_with_editor,
};
pub use text_masking::{MaskFrame, MaskRect, TextMaskEditor, TextMaskReport};
mod coded_study;
mod directory;
pub(in crate::format::dicom) mod file_meta;
mod pixel;
mod profile;
mod salt;
mod study;
mod subject_id;
mod sunrise;
pub use coded_study::{
    CodedExportError, CodedStudyExport, CodedStudyFiles, CodedStudyProfile, CodedStudyReport,
    StudyClock,
};
pub use subject_id::{SubjectId, SubjectIdError, SubjectIdPattern, PATIENT_NAME_AND_ID};
pub use sunrise::{SunriseIiProfile, SunriseIiSession};
#[cfg(test)]
mod tests_anonymize;
#[cfg(test)]
#[path = "tests_anonymize_extended.rs"]
mod tests_anonymize_extended;
#[cfg(test)]
#[path = "tests_anonymize_stats.rs"]
mod tests_anonymize_stats;
#[cfg(test)]
mod tests_export_method;
#[cfg(test)]
mod tests_file_meta;
#[cfg(test)]
mod tests_full_dates;
#[cfg(test)]
mod tests_overlay;
#[cfg(test)]
#[path = "tests_recursion.rs"]
mod tests_recursion;
#[cfg(test)]
mod tests_study;
#[cfg(test)]
mod tests_table_e1_1;
#[cfg(test)]
mod tests_verify;
#[cfg(test)]
mod tests_verify_geometry;
mod uid;
pub mod verify;

pub use directory::{
    anonymize_dicom_directory, anonymize_dicom_directory_verified,
    anonymize_dicom_directory_with_source_paths, AnonymizeStats,
};
pub use pixel::PixelCleaningError;
pub use profile::{AnonymizationProfile, TagAction};
pub use salt::SaltError;
pub use study::{
    anonymize_dicom_selection, anonymize_dicom_selection_with_text_masking, anonymize_dicom_study,
    StudyAnonymizeError, StudyAnonymizeReport,
};

/// Controls whether an anonymization step is applied.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CleaningPolicy {
    /// Do not clean this category.
    #[default]
    Skip,
    /// Remove or zero-fill this category.
    Clean,
}

use self::action::apply_action;
#[cfg(test)]
use self::uid::generate_uid_from_hash;
use anyhow::{Context, Result};
use ritk_dicom::dataset::{Dataset, DicomFile, DicomTag, Value};
use std::collections::HashMap;
use std::path::Path;

/// Options controlling how a DICOM object is anonymized.
#[derive(Debug, Clone)]
pub struct AnonymizeOptions {
    /// Which tags to act on and how.
    pub profile: AnonymizationProfile,
    /// Replacement value for PatientName (0010,0010).
    /// Default: `"ANONYMOUS"`.
    pub patient_name: String,
    /// Replacement value for PatientID (0010,0020).
    /// Default: `"ANON001"`.
    pub patient_id: String,
    /// Salt for deterministic UID remapping (SHA-256).
    /// Default: `"ritk-anon-salt"`.
    pub uid_salt: String,
    /// When `CleaningPolicy::Clean`, zero-fill readable native top-level
    /// Pixel Data (7FE0,0010), destroying its image samples. If present but
    /// encapsulated, empty or non-primitive, clearing fails before writing.
    /// Float and Double Float Pixel Data are unsupported and also fail
    /// before writing. An object without these pixel elements needs no
    /// clearing. This is not burned-in detection.
    /// Defaults to `CleaningPolicy::Skip`, which keeps stored values but
    /// still clears bits outside Bits Stored and High Bit.
    pub clean_pixel_data: CleaningPolicy,
    /// When `CleaningPolicy::Clean`, remove all private DICOM elements (those
    /// with an odd group number, excluding the file meta-header group 0x0002).
    /// This removes institution-specific private attributes that may carry PHI.
    /// Defaults to `CleaningPolicy::Skip`; every profile also mandates
    /// private-tag removal on its own (PS 3.15 Table E.1-1 action X), so
    /// private elements are removed regardless of this setting.
    pub clean_private_tags: CleaningPolicy,
}

impl Default for AnonymizeOptions {
    fn default() -> Self {
        Self {
            profile: AnonymizationProfile::Basic,
            patient_name: String::from("ANONYMOUS"),
            patient_id: String::from("ANON001"),
            uid_salt: String::from("ritk-anon-salt"),
            clean_pixel_data: CleaningPolicy::Skip,
            clean_private_tags: CleaningPolicy::Skip,
        }
    }
}

/// Per-object statistics returned by `anonymize_object`.
///
/// Each count is incremented by the mutation that performed the work, not by a
/// preceding survey of candidates, so a figure here is a record of what the
/// object actually lost.
#[derive(Debug, Clone, Default)]
pub struct AnonymizeResult {
    /// Number of tags deleted (Remove action applied to a present element).
    pub tags_deleted: usize,
    /// Number of present tags emptied or replaced with a dummy value.
    pub tags_zeroed: usize,
    /// Number of attributes with at least one UID remapped.
    pub uids_remapped: usize,
    /// Number of private elements actually removed from the object.
    pub private_tags_removed: usize,
    /// Map of original UID → replacement UID for cross-reference tracking.
    pub uid_map: HashMap<String, String>,
}

/// A de-identification step that could not be completed.
///
/// An incomplete traversal or failed private-tag removal prevents the object
/// from being returned as a successful result.
///
/// The variants are surfaced through the `anyhow::Error` returned by
/// [`anonymize_object`] and its single-file wrappers; recover the structured
/// form with `anyhow::Error::downcast_ref::<AnonymizeError>`.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AnonymizeError {
    /// A private element present in the data set was not removed by the
    /// removal pass, so it survives in the output.
    #[error("private element {tag} at sequence depth {depth} survived removal")]
    PrivateTagRetained {
        /// Address of the element that survived.
        tag: DicomTag,
        /// Nesting level it was found at; `0` is the top-level data set.
        depth: u32,
    },
    /// A sequence element could not be read back as a sequence for traversal,
    /// so the data sets nested inside it were never visited.
    #[error(
        "sequence {tag} at sequence depth {depth} could not be traversed; \
         the data sets nested inside it were not anonymized"
    )]
    SequenceNotTraversed {
        /// Address of the sequence that could not be traversed.
        tag: DicomTag,
        /// Nesting level it was found at; `0` is the top-level data set.
        depth: u32,
    },
    /// Nesting reached the traversal bound while sequences remained below it,
    /// so those data sets were left untouched.
    #[error(
        "sequence nesting reached the traversal bound at depth {depth}; \
         the data sets below it were not anonymized"
    )]
    SequenceTooDeep {
        /// Depth at which traversal stopped.
        depth: u32,
    },
}

/// Maximum sequence nesting depth traversed by [`anonymize_dataset`].
///
/// A DICOM data set is a tree, so traversal terminates without a depth limit;
/// this bound exists only to keep a pathologically or maliciously nested object
/// from exhausting the stack. Conformant objects nest far below it — structured
/// reports, the deepest common case, are typically under ten levels.
const MAX_SEQUENCE_DEPTH: u32 = 64;

/// Tag lists of one nesting level, kept so that the items of a sequence share
/// one allocation per level instead of making three each.
#[derive(Default)]
struct LevelScratch {
    acted: Vec<(DicomTag, TagAction)>,
    private_tags: Vec<DicomTag>,
    sequence_tags: Vec<DicomTag>,
}

/// Apply `tag_actions` to `dataset` and to every data set nested within it.
///
/// # Why recursion is required
///
/// Sequence attributes (`VR::SQ`) contain complete nested data sets, which
/// contain their own sequences. Identifying attributes occur at every level:
/// `RequestAttributesSequence (0040,0275)` nests accession numbers,
/// `ReferencedImageSequence (0008,1140)` nests `ReferencedSOPInstanceUID`
/// values that must be remapped consistently with the top-level UIDs or the
/// references dangle, `ContentSequence (0040,A730)` nests operator-authored
/// text and person names at arbitrary depth, and
/// `OriginalAttributesSequence (0400,0561)` nests the original values that a
/// previous de-identification replaced.
///
/// Applying the profile only to top-level elements leaves all of that in place
/// while reporting success.
///
/// # Invariants
///
/// - `tag_actions` holds one entry per tag in ascending tag order
///   ([`AnonymizationProfile::tag_actions`]); each element is looked up by
///   binary search.
/// - The same `uid_map` is threaded through every level, so one source UID maps
///   to one replacement UID across the whole object regardless of the depth at
///   which it appears.
/// - Private-tag removal, when enabled, applies at every level.
/// - Statistics in `result` accumulate across all levels, each increment taken
///   from the mutation that performed the work.
///
/// # Errors
///
/// Returns [`AnonymizeError`] when a step leaves identifying data in the object:
/// a private element that survives its own removal, a sequence that cannot be
/// read back for traversal, or nesting that reaches [`MAX_SEQUENCE_DEPTH`] with
/// sequences still below it. `result` then describes a partial pass and the
/// caller must discard the object.
fn anonymize_dataset(
    dataset: &mut Dataset,
    tag_actions: &[(DicomTag, TagAction)],
    options: &AnonymizeOptions,
    result: &mut AnonymizeResult,
    uid_map: &mut HashMap<String, String>,
    depth: u32,
    scratch: &mut Vec<LevelScratch>,
) -> Result<(), AnonymizeError> {
    let level_idx = depth as usize;
    if scratch.len() <= level_idx {
        scratch.resize_with(level_idx + 1, LevelScratch::default);
    }

    // Take this level's lists out so that `scratch` can go to the recursive
    // calls. An error ends the whole walk, and its scratch is dropped with it.
    let mut level = std::mem::take(&mut scratch[level_idx]);
    level.acted.clear();
    level.private_tags.clear();
    level.sequence_tags.clear();

    // `tag_actions` holds one entry per tag in ascending order, so each
    // element present is looked up once instead of probing the data set for
    // every listed tag.
    level.acted.extend(dataset.iter().filter_map(|element| {
        let index = tag_actions
            .binary_search_by_key(&element.tag(), |(tag, _)| *tag)
            .ok()?;
        tag_actions.get(index).copied()
    }));
    for &(tag, action) in &level.acted {
        apply_action(dataset, tag, action, options, result, uid_map);
    }
    action::remove_repeating_groups(dataset, result);
    file_meta::remove_misplaced(dataset);

    // Remove private tags at this level before descending, mirroring the
    // top-level ordering relative to pixel-data handling.
    if options.clean_private_tags == CleaningPolicy::Clean || options.profile.removes_private_tags()
    {
        // Collect private tag addresses first to avoid borrow conflicts.
        // DICOM private elements have odd group numbers.
        // Group 0x0002 (file meta-header) is always excluded.
        level.private_tags.extend(
            dataset
                .iter()
                .map(|e| e.tag())
                .filter(|t| t.group & 1 == 1 && t.group != 0x0002),
        );
        for &tag in &level.private_tags {
            // The address was just read from this data set, so a removal that
            // reports nothing removed means the element is still there. Counting
            // the survey instead would credit the report with a removal that did
            // not happen, which is the one direction this report must not err in.
            if dataset.remove_element(tag).is_none() {
                return Err(AnonymizeError::PrivateTagRetained { tag, depth });
            }
            result.private_tags_removed += 1;
        }
    }

    // Sequence addresses are collected before mutation so the data set is not
    // iterated while it is being modified.
    level.sequence_tags.extend(
        dataset
            .iter()
            .filter(|e| matches!(e.value(), Value::Sequence(_)))
            .map(|e| e.tag()),
    );

    // The bound is checked only when there is something below it to visit, so an
    // object that merely reaches the bound still completes; one that would need
    // to descend past it fails closed rather than reporting a walk it truncated.
    if !level.sequence_tags.is_empty() && depth >= MAX_SEQUENCE_DEPTH {
        tracing::warn!(
            depth,
            "sequence nesting reached {MAX_SEQUENCE_DEPTH} levels; deeper data sets \
             were not anonymized"
        );
        return Err(AnonymizeError::SequenceTooDeep { depth });
    }

    for &tag in &level.sequence_tags {
        // The address and its sequence-ness were just read from this data set;
        // failing either check means the element moved under the walk, leaving
        // the data sets it holds unvisited.
        let element = dataset
            .get_mut(tag)
            .ok_or(AnonymizeError::SequenceNotTraversed { tag, depth })?;
        let Value::Sequence(sequence) = element.value_mut() else {
            return Err(AnonymizeError::SequenceNotTraversed { tag, depth });
        };
        for item in sequence.items_mut() {
            anonymize_dataset(
                item,
                tag_actions,
                options,
                result,
                uid_map,
                depth + 1,
                scratch,
            )?;
        }
    }

    scratch[level_idx] = level;
    Ok(())
}

// ─── Public API ───────────────────────────────────────────────────────────────

/// Apply anonymization to a single in-memory DICOM object.
///
/// Iterates the `options.profile` tag-action list, mutating `obj` in place
/// (via `DerefMut`), and descends into every nested sequence so that
/// identifying attributes below the top level are acted on as well. In the file
/// meta group Media Storage SOP Instance UID is set to the data set's
/// SOPInstanceUID when that is a single conformant UID. A fresh Part 10
/// envelope identifies the RITK writer and omits source meta information
/// other than the storage SOP identifiers and the transfer syntax.
/// Group 0002 elements and inherited de-identification assertions are
/// removed at every nesting level.
/// Returns
/// `AnonymizeResult` with per-operation statistics and the UID
/// cross-reference map.
///
/// Every export rewrites the bits of native top-level Pixel Data outside
/// Bits Stored and High Bit, where retired objects can keep an overlay, and
/// refuses encapsulated Pixel Data that an overlay group says holds overlay
/// bits ([`PixelCleaningError::EncapsulatedOverlayBits`]).
///
/// When `options.clean_pixel_data` is `CleaningPolicy::Clean`, the
/// top-level Pixel Data `(7FE0,0010)` is overwritten with an equal-length
/// zero buffer if present and readable as nonempty native bytes. Objects
/// with Float or Double Float Pixel Data are rejected, and objects without
/// any of these elements are unchanged by this step.
///
/// # Errors
///
/// Returns [`AnonymizeError`] (as `anyhow::Error`; recover it with
/// `downcast_ref`) when a step would leave identifying data in the object — a
/// private element surviving removal, an untraversable sequence, or nesting
/// past the configured maximum sequence depth. The object is not returned in
/// that case, so partially processed data cannot be mistaken for a clean
/// result. Also returns [`PixelCleaningError`] through the same error channel
/// when present Pixel Data cannot be cleared as requested.
pub fn anonymize_object(
    obj: DicomFile,
    options: &AnonymizeOptions,
) -> Result<(DicomFile, AnonymizeResult)> {
    anonymize_with_actions(obj, options, &options.profile.tag_actions())
}

fn anonymize_with_actions(
    mut obj: DicomFile,
    options: &AnonymizeOptions,
    tag_actions: &[(DicomTag, TagAction)],
) -> Result<(DicomFile, AnonymizeResult)> {
    let mut result = AnonymizeResult::default();
    let mut uid_map: HashMap<String, String> = HashMap::with_capacity(tag_actions.len());

    // Before the walk removes the overlay groups that say where embedded
    // overlay bits are: native samples lose them, encapsulated ones refuse.
    pixel::mask_unused_pixel_bits(&mut obj)?;

    // DicomTag actions and private-tag removal are applied to the top-level data set
    // and to every data set nested inside a sequence. Private tags are removed
    // before pixel data handling below, so a private pixel data block is not
    // removed after it has already been zeroed.
    let mut scratch = Vec::new();
    anonymize_dataset(
        &mut obj,
        tag_actions,
        options,
        &mut result,
        &mut uid_map,
        0,
        &mut scratch,
    )?;

    if options.clean_pixel_data == CleaningPolicy::Clean {
        pixel::clear_top_level_pixel_data(&mut obj)?;
    }

    file_meta::align_media_storage_uid(&mut obj);
    result.uid_map = uid_map;
    Ok((file_meta::rewrap(obj), result))
}

/// Read a DICOM file from `input_path`, anonymize it, and write to `output_path`.
///
/// Returns `AnonymizeResult` with per-operation statistics.
///
/// # Errors
///
/// Fails if `input_path` cannot be parsed as a DICOM Part 10 file, if
/// anonymization cannot complete ([`AnonymizeError`] or [`PixelCleaningError`]),
/// or if the output cannot be written. Propagates I/O and DICOM errors with
/// context. An incomplete anonymization aborts before opening `output_path`
/// for writing, leaving any existing destination unchanged. An output path
/// that already exists and is the same file as the input is refused:
/// anonymizing in place would destroy the source.
pub fn anonymize_dicom_file(
    input_path: impl AsRef<Path>,
    output_path: impl AsRef<Path>,
    options: &AnonymizeOptions,
) -> Result<AnonymizeResult> {
    let output_path = output_path.as_ref();
    let (anon, result) = prepare_file(input_path.as_ref(), output_path, options)?;
    anon.write_to_file(output_path)
        .with_context(|| format!("Failed to write anonymized DICOM to {output_path:?}"))?;
    Ok(result)
}

fn prepare_file(
    input_path: &Path,
    output_path: &Path,
    options: &AnonymizeOptions,
) -> Result<(DicomFile, AnonymizeResult)> {
    if output_path.try_exists()? {
        anyhow::ensure!(
            !same_file::is_same_file(input_path, output_path)?,
            "Input and output refer to the same file"
        );
    }
    let obj = ritk_dicom::dataset::DicomFile::open(input_path)
        .with_context(|| format!("Failed to open DICOM file {input_path:?}"))?;
    anonymize_object(obj, options)
}

/// Encode into a temporary sibling, then reparse it and run all metadata,
/// UID, geometry and prohibited-value checks. Only a successful gate may
/// replace the destination. A source alias is rejected before writing.
///
/// # Errors
/// Reports preparation, encoding, verification and publication errors.
/// A failed removal of a rejected temporary file identifies output 1.
pub fn anonymize_dicom_file_verified(
    input_path: impl AsRef<Path>,
    output_path: impl AsRef<Path>,
    options: &AnonymizeOptions,
    verify_options: &verify::VerifyOptions,
) -> Result<AnonymizeResult> {
    let output = output_path.as_ref();
    let (anon, result) = prepare_file(input_path.as_ref(), output, options)?;
    let parent = output.parent().context("Missing output file name")?;
    let temporary = directory::stage_instance(&anon, parent).map_err(anyhow::Error::msg)?;
    if let Err(error) = verify::ensure_dicom_file_clean(temporary.path(), verify_options) {
        return Err(reject_file(temporary, error));
    }
    temporary
        .persist(output)
        .map_err(|error| reject_file(error.file, error.error.into()))?;
    Ok(result)
}

fn reject_file(temporary: tempfile::NamedTempFile, error: anyhow::Error) -> anyhow::Error {
    match temporary.close() {
        Ok(()) => error,
        Err(cause) => error.context(format!("Could not remove rejected output 1: {cause}")),
    }
}
