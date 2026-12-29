//! The recursive walk that applies a profile to every nested data set.

use super::action::{self, apply_action};
use super::{
    file_meta, AnonymizeError, AnonymizeOptions, AnonymizeResult, CleaningPolicy, TagAction,
};
use ritk_dicom::dataset::{Dataset, DicomTag, Value};
use std::collections::HashMap;

/// Maximum sequence nesting depth traversed by [`anonymize_tree`].
///
/// A DICOM data set is a tree, so traversal terminates without a depth limit;
/// this bound exists only to keep a pathologically or maliciously nested object
/// from exhausting the stack. Conformant objects nest far below it — structured
/// reports, the deepest common case, are typically under ten levels.
pub(super) const MAX_SEQUENCE_DEPTH: u32 = 64;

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
///   ([`AnonymizationProfile::tag_actions`](super::AnonymizationProfile::tag_actions)); each element is looked up by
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
pub(super) fn anonymize_tree(
    dataset: &mut Dataset,
    tag_actions: &[(DicomTag, TagAction)],
    options: &AnonymizeOptions,
    result: &mut AnonymizeResult,
    uid_map: &mut HashMap<String, String>,
) -> Result<(), AnonymizeError> {
    anonymize_dataset(
        dataset,
        tag_actions,
        options,
        result,
        uid_map,
        0,
        &mut Vec::new(),
    )
}

/// The data sets of [`anonymize_tree`] from nesting level `depth` down.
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
