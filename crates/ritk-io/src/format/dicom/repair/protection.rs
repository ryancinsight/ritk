//! Immutable correction history and signature-bearing data.

use ritk_dicom::dataset::{Dataset, Value};
use ritk_dicom::DicomTag;

/// Existing history must remain intact (PS3.3 C.12.1.1.9).
pub(super) const ORIGINAL_ATTRIBUTES: DicomTag = DicomTag::new(0x0400, 0x0561);

/// PS3.3 C.12.1.1.3 permits signatures at every dataset level. Detect
/// the MAC Parameters and Digital Signatures sequences, even if malformed.
pub(super) const fn is_integrity_tag(tag: DicomTag) -> bool {
    matches!((tag.group, tag.element), (0x4ffe, 0x0001) | (0xfffa, 0xfffa))
}

/// Called on parsed data whose nesting is bounded by the parser.
pub(super) fn contains_integrity_information(dataset: &Dataset) -> bool {
    dataset.iter().any(|element| {
        is_integrity_tag(element.tag())
            || match element.value() {
                Value::Sequence(sequence) => sequence
                    .items()
                    .iter()
                    .any(contains_integrity_information),
                _ => false,
            }
    })
}
