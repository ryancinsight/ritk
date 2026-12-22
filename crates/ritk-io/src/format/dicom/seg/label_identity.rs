//! Label ID ↔ Segment Number mapping shared by the DICOM-SEG writer and reader.
//!
//! PS3.3 C.8.20.2 requires Segment Number (0062,0004) to be unique within the
//! instance, starting at 1 and increasing by 1, so a sparse set of ritk label
//! IDs such as {1, 3, 7} cannot be written as segment numbers directly. The
//! writer numbers segments consecutively and records each segment's ritk label
//! ID in a private block of its Segment Sequence item (PS3.5 7.8.1); the reader
//! restores that ID, and falls back to the segment number for SEGs from other
//! producers, which carry no such block.

use anyhow::{bail, Result};
use ritk_annotation::LabelId;
use ritk_dicom::dataset::{Dataset, DicomTag, VR};

/// Private group holding ritk's DICOM-SEG elements.
const PRIVATE_GROUP: u16 = 0x0077;
/// Private Creator value that reserves ritk's block (PS3.5 7.8.1).
const PRIVATE_CREATOR: &str = "RITK SEG";
/// Block the writer reserves: creator at (0077,0010), data at (0077,10xx).
const WRITTEN_BLOCK: u16 = 0x10;
/// Element offset of the label ID (UL) within ritk's block.
const LABEL_ID_OFFSET: u16 = 0x01;

/// Assign consecutive Segment Numbers 1, 2, … to `labels` in order.
///
/// # Errors
/// More than 65 535 labels, which Segment Number (US) cannot number.
pub(super) fn number_segments(labels: &[LabelId]) -> Result<Vec<(u16, LabelId)>> {
    labels
        .iter()
        .enumerate()
        .map(|(index, &label)| {
            let Some(number) = u16::try_from(index + 1).ok() else {
                bail!(
                    "{} segments exceed the 65535 that Segment Number (0062,0004) can number",
                    labels.len()
                );
            };
            Ok((number, label))
        })
        .collect()
}

/// The ritk label ID a segment restores to: the recorded ID, else its number.
pub(super) fn restored_label(segment_number: u16, recorded: Option<LabelId>) -> LabelId {
    recorded.unwrap_or_else(|| LabelId::from(u32::from(segment_number)))
}

/// Record `label` in ritk's private block of a Segment Sequence item.
pub(super) fn write_label_id(item: &mut Dataset, label: LabelId) {
    item.put_value(
        DicomTag::new(PRIVATE_GROUP, WRITTEN_BLOCK),
        VR::LO,
        PRIVATE_CREATOR,
    );
    item.put_value(
        DicomTag::new(PRIVATE_GROUP, (WRITTEN_BLOCK << 8) | LABEL_ID_OFFSET),
        VR::UL,
        u32::from(label),
    );
}

/// Read the label ID recorded in ritk's private block of a Segment Sequence item.
///
/// The block is found by its Private Creator value, not by a fixed element
/// number, as PS3.5 7.8.1 requires of readers.
pub(super) fn read_label_id(item: &Dataset) -> Option<LabelId> {
    let block = (0x10..=0xFF).find(|&block| {
        item.element(DicomTag::new(PRIVATE_GROUP, block))
            .ok()
            .and_then(|e| e.to_str().ok())
            .is_some_and(|creator| creator.trim_end_matches('\0').trim() == PRIVATE_CREATOR)
    })?;
    item.element(DicomTag::new(PRIVATE_GROUP, (block << 8) | LABEL_ID_OFFSET))
        .ok()
        .and_then(|e| e.to_num::<u32>().ok())
        .map(LabelId::from)
}
