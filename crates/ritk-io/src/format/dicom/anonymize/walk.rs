//! Recursive sequence traversal with per-depth scratch buffer reuse.

use std::collections::HashMap;

use ritk_dicom::dataset::{Dataset, DicomTag, Value};

use super::action::apply_action;
use super::{
    action, file_meta, AnonymizeError, AnonymizeOptions, AnonymizeResult, CleaningPolicy,
    TagAction, MAX_SEQUENCE_DEPTH,
};

#[derive(Default)]
pub(super) struct LevelScratch {
    acted: Vec<(DicomTag, TagAction)>,
    private_tags: Vec<DicomTag>,
    sequence_tags: Vec<DicomTag>,
}

/// Apply `tag_actions` to `dataset` and to every data set nested within it.
pub(super) fn anonymize_dataset(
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

    // Take ownership of this depth's scratch buffers temporarily so we can pass
    // `scratch` mutably into recursive calls without extra allocations.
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
            if dataset.remove_element(tag).is_none() {
                scratch[level_idx] = level;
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

    if !level.sequence_tags.is_empty() && depth >= MAX_SEQUENCE_DEPTH {
        tracing::warn!(
            depth,
            "sequence nesting reached {MAX_SEQUENCE_DEPTH} levels; deeper data sets \
             were not anonymized"
        );
        scratch[level_idx] = level;
        return Err(AnonymizeError::SequenceTooDeep { depth });
    }

    for &tag in &level.sequence_tags {
        let Some(element) = dataset.get_mut(tag) else {
            scratch[level_idx] = level;
            return Err(AnonymizeError::SequenceNotTraversed { tag, depth });
        };
        let Value::Sequence(sequence) = element.value_mut() else {
            scratch[level_idx] = level;
            return Err(AnonymizeError::SequenceNotTraversed { tag, depth });
        };
        for item in sequence.items_mut() {
            if let Err(err) = anonymize_dataset(
                item,
                tag_actions,
                options,
                result,
                uid_map,
                depth + 1,
                scratch,
            ) {
                scratch[level_idx] = level;
                return Err(err);
            }
        }
    }

    scratch[level_idx] = level;
    Ok(())
}
