//! Reference the acquired instances contributing to each derived plane.
//! A spatially sorted frame index is not a DICOM frame number. For a
//! multiframe object or mosaic, reference the containing SOP instance.
use super::uid_is_valid;
use crate::{DicomReadMetadata, SliceSource};
use ritk_dicom::dataset::{DataElement, Dataset, DicomTag as Tag, Length, Sequence, Value, VR};

pub(super) fn validate(m: &DicomReadMetadata, depth: usize) -> anyhow::Result<()> {
    let n = m.slices.len();
    if let Some(map) = &m.slice_sources {
        anyhow::ensure!(map.len() == depth, "Incomplete reconstruction map");
        // A multiframe source references the containing object, not the sorted frame.
        if n > 1 {
            for source in map.iter() {
                let valid = match *source {
                    SliceSource::Interpolated { lower, upper } => lower < upper && upper < n,
                    SliceSource::Acquired(i)
                    | SliceSource::Copied(i)
                    | SliceSource::Rectified(i) => i < n,
                };
                anyhow::ensure!(valid, "Invalid reconstruction source index");
            }
        }
    } else {
        anyhow::ensure!(n == 1 || n == depth, "Source depth mismatch");
    }
    Ok(())
}

pub(super) fn emit(obj: &mut Dataset, m: &DicomReadMetadata, z: usize) {
    let source = m.slice_sources.as_ref().and_then(|s| s.get(z));
    let description = match source {
        Some(SliceSource::Interpolated { .. }) => {
            Some("Plane interpolated between two acquired positions")
        }
        Some(SliceSource::Copied(_)) => Some("Plane copied from a different acquired position"),
        Some(SliceSource::Rectified(_)) => {
            Some("Plane rectified to the common patient grid using measured positions")
        }
        _ => None,
    };
    if let Some(text) = description {
        obj.put_value(Tag::new(8, 0x2111), VR::ST, text);
    }
    let (first, other) = if m.slices.len() == 1 {
        (0, None)
    } else {
        match source {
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
