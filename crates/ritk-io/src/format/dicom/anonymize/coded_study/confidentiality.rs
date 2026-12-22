//! Table A. Enhanced removes the remaining listed identifiers recursively.
//! Verify the full list again on the serialized data, including nested items.
use super::{CodedExportError, Tag};
use ritk_dicom::dataset::{DataElement, Dataset, PrimitiveValue, VR};

const NAME: Tag = Tag::new(0x0010, 0x0010);
const ID: Tag = Tag::new(0x0010, 0x0020);
const EMPTY: [(Tag, VR); 5] = [
    (Tag::new(0x0010, 0x0030), VR::DA),
    (Tag::new(0x0010, 0x0040), VR::CS),
    (Tag::new(0x0008, 0x0090), VR::PN),
    (Tag::new(0x0008, 0x0050), VR::SH),
    (Tag::new(0x0020, 0x0010), VR::SH),
];
pub(super) const REMOVE: &[Tag] = &[
    // Optional procedure and scheduling codes can repeat the removed
    // description or institution in Code Meaning (0008,0104). Drop the
    // complete sequence, preserving unrelated technical code sequences.
    Tag::new(0x0008, 0x1032),
    Tag::new(0x0032, 0x1064),
    Tag::new(0x0040, 0x0008),
    Tag::new(0x0010, 0x1010),
    Tag::new(0x0010, 0x1040),
    Tag::new(0x0008, 0x1048),
    Tag::new(0x0008, 0x1050),
    Tag::new(0x0008, 0x1070),
    Tag::new(0x0010, 0x0021),
    Tag::new(0x0010, 0x2150),
    Tag::new(0x0010, 0x2154),
    Tag::new(0x0010, 0x2160),
    Tag::new(0x0010, 0x21f0),
    Tag::new(0x0032, 0x1032),
    Tag::new(0x0010, 0x1000),
    Tag::new(0x0010, 0x1001),
    Tag::new(0x0010, 0x1002),
    Tag::new(0x0010, 0x1005),
    Tag::new(0x0010, 0x1060),
    Tag::new(0x0010, 0x0032),
    Tag::new(0x0010, 0x1090),
    Tag::new(0x0010, 0x21b0),
    Tag::new(0x0010, 0x4000),
    Tag::new(0x0008, 0x0080),
    Tag::new(0x0008, 0x0081),
    Tag::new(0x0008, 0x1010),
    Tag::new(0x0008, 0x1030),
    Tag::new(0x0008, 0x103e),
    Tag::new(0x0020, 0x4000),
];

pub(super) fn populate(data: &mut Dataset, code: &str) {
    data.put_value(NAME, VR::PN, code);
    data.put_value(ID, VR::LO, code);
    for (tag, vr) in EMPTY {
        data.put(DataElement::new(tag, vr, PrimitiveValue::Empty));
    }
}

pub(super) fn verify(data: &Dataset, code: &str, root: bool) -> Result<(), CodedExportError> {
    for (tag, vr) in [(NAME, VR::PN), (ID, VR::LO)] {
        if (root || data.get(tag).is_some())
            && !data.get(tag).is_some_and(|e| {
                e.vr() == vr && e.to_str().is_ok_and(|value| value.as_ref() == code)
            })
        {
            return Err(CodedExportError::Attribute(tag));
        }
    }
    for (tag, vr) in EMPTY {
        if (root || data.get(tag).is_some())
            && !data
                .get(tag)
                .is_some_and(|e| e.vr() == vr && e.to_bytes().is_ok_and(|value| value.is_empty()))
        {
            return Err(CodedExportError::Attribute(tag));
        }
    }
    for e in data {
        if e.tag().group & 1 != 0 || REMOVE.contains(&e.tag()) {
            return Err(CodedExportError::Attribute(e.tag()));
        }
        if let Some(items) = e.value().items() {
            for item in items {
                verify(item, code, false)?;
            }
        }
    }
    Ok(())
}
