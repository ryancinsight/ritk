//! Reference the acquired instances contributing to each derived plane.
//! A spatially sorted frame index is not a DICOM frame number. For a
//! multiframe object or mosaic, reference the containing SOP instance.
use super::uid_is_valid;
use crate::{DicomReadMetadata, SliceSource};
use ritk_dicom::dataset::{DataElement, Dataset, DicomTag as Tag, Length, Sequence, Value, VR};

pub(super) fn emit(obj: &mut Dataset, m: &DicomReadMetadata, z: usize) {
    let (first, other) = if m.slices.len() == 1 {
        (0, None)
    } else {
        match m.slice_sources.as_ref().and_then(|s| s.get(z)) {
            Some(SliceSource::Interpolated { lower, upper }) => (*lower, Some(*upper)),
            Some(SliceSource::Rectified(i) | SliceSource::Acquired(i) | SliceSource::Copied(i)) => {
                (*i, None)
            }
            None => (z, None),
        }
    };
    let mut refs = Vec::with_capacity(1 + usize::from(other.is_some()));
    for i in std::iter::once(first).chain(other) {
        let Some(s) = m.slices.get(i) else {
            return;
        };
        let (Some(class), Some(instance)) =
            (s.sop_class_uid.as_deref(), s.sop_instance_uid.as_deref())
        else {
            return;
        };
        if !uid_is_valid(class) || !uid_is_valid(instance) {
            return;
        }
        let mut item = Dataset::new();
        item.put_value(Tag::new(8, 0x1150), VR::UI, class);
        item.put_value(Tag::new(8, 0x1155), VR::UI, instance);
        refs.push(item);
    }
    obj.put(DataElement::new(
        Tag::new(8, 0x2112),
        VR::SQ,
        Value::from(Sequence::new(refs, Length::Undefined)),
    ));
}
