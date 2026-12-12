//! Borrowed metadata-only addresses for unresolved repairs.

use ritk_dicom::dataset::{DicomTag, VR};
use std::fmt;

/// One sequence item on the path from the root data set to an element.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RepairSequenceItem {
    /// Tag of the containing sequence.
    pub sequence_tag: DicomTag,
    /// Zero-based item index within that sequence.
    pub item_index: usize,
}

/// Address of an unresolved value, without its original metadata text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RepairLocation<'a> {
    /// Sequence items from the root, empty for a root-level element.
    pub sequence_items: &'a [RepairSequenceItem],
    /// Tag of the unresolved element.
    pub tag: DicomTag,
    /// Value representation of the unresolved element.
    pub vr: VR,
    /// Zero-based text component; None denotes a nontext representation.
    pub component_index: Option<usize>,
}

impl fmt::Display for RepairLocation<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for item in self.sequence_items {
            write!(f, "{}/item[{}]/", item.sequence_tag, item.item_index)?;
        }
        write!(f, "{} {}", self.tag, self.vr)?;
        match self.component_index {
            Some(index) => write!(f, " value[{index}]"),
            None => f.write_str(" nontext"),
        }
    }
}
