//! Temporal-dimension validation for DICOM multi-frame objects.

use super::super::sop_class::{classify_sop_class, SopClassKind};
use anyhow::{bail, Context, Result};
use ritk_dicom::dataset::{Dataset, DicomFile, DicomTag, PrimitiveValue, Value};
use std::path::Path;

/// Agree on the legacy US SOP before choosing a spatial decoder. This is
/// scoped to legacy US; it does not impose a new policy on other IODs.
pub(in crate::format::dicom) fn legacy_us_spatial_identity(
    path: &Path,
    obj: &DicomFile,
) -> Result<bool> {
    let is_legacy = |uid: &str| {
        classify_sop_class(uid.trim_end_matches('\0'))
            == SopClassKind::UltrasoundMultiFrameImageStorage
    };
    let file_meta = is_legacy(obj.meta().media_storage_sop_class_uid());
    let dataset = obj
        .get(ritk_dicom::tags::SOP_CLASS_UID)
        .and_then(|element| element.to_str().ok())
        .is_some_and(|uid| is_legacy(&uid));
    if file_meta != dataset {
        bail!("DICOM multiframe: inconsistent Legacy US SOP Class UID between file meta and dataset in {path:?}");
    }
    Ok(file_meta)
}

/// A scalar or vector Frame Increment Pointer identifies time, not depth.
pub(in crate::format::dicom) fn reject_cine_frame_axis(
    path: &Path,
    obj: &Dataset,
    frames: usize,
    legacy_us: bool,
) -> Result<()> {
    const FRAME_INCREMENT_POINTER: DicomTag = DicomTag::new(0x0028, 0x0009);
    const FRAME_TIME: DicomTag = DicomTag::new(0x0018, 0x1063);
    const FRAME_TIME_VECTOR: DicomTag = DicomTag::new(0x0018, 0x1065);
    if frames <= 1 {
        return Ok(());
    }
    if let Some(pointer) = obj.get(FRAME_INCREMENT_POINTER) {
        let Value::Primitive(PrimitiveValue::Tags(tags)) = pointer.value() else {
            bail!("DICOM multiframe: invalid Frame Increment Pointer in {path:?}");
        };
        if tags.contains(&FRAME_TIME) || tags.contains(&FRAME_TIME_VECTOR) {
            bail!(
                "DICOM multiframe: Frame Increment Pointer declares temporal cine in {path:?}; this spatial volume reader cannot interpret time as depth"
            );
        }
    }
    // PS3.3 C.8.5.6.1.4 defines temporal sequencing for this legacy SOP.
    // A missing or nonstandard pointer cannot establish a spatial frame axis.
    if legacy_us {
        bail!(
            "DICOM multiframe: legacy ultrasound in {path:?} has no supported spatial frame axis; Frame Increment Pointer must declare cine timing"
        );
    }
    Ok(())
}

/// Reject a multi-frame object whose frame dimension is temporal rather than
/// spatial. The viewer's volume carrier has one spatial frame axis; accepting a
/// temporal organization here would present time points as anatomy slices.
pub(super) fn reject_temporal_organization(path: &Path, obj: &Dataset) -> Result<()> {
    if let Ok(element) = obj.element(DicomTag::new(0x0020, 0x0105)) {
        let temporal_positions = element
            .to_num::<u32>()
            .with_context(|| format!("NumberOfTemporalPositions is invalid in {:?}", path))?;
        if temporal_positions == 0 {
            bail!(
                "DICOM multiframe: NumberOfTemporalPositions must be greater than zero in {:?}",
                path
            );
        }
        if temporal_positions > 1 {
            bail!(
                "DICOM multiframe: temporal organization with {} temporal positions is not supported in {:?}; open one temporal position as a spatial volume",
                temporal_positions,
                path
            );
        }
    }

    if dimension_index_contains_temporal(obj, path)? {
        bail!(
            "DICOM multiframe: DimensionIndexSequence identifies TemporalPositionIndex; temporal frame organization is not supported in {:?}",
            path
        );
    }

    let temporal_indices = temporal_position_indices(obj, path)?;
    if temporal_indices.contains(&0) {
        bail!(
            "DICOM multiframe: TemporalPositionIndex must be greater than zero in {:?}",
            path
        );
    }
    if temporal_indices.iter().any(|index| *index > 1)
        || temporal_indices.windows(2).any(|pair| pair[0] != pair[1])
    {
        bail!(
            "DICOM multiframe: per-frame temporal positions are not supported in {:?}; frames must describe one spatial position axis",
            path
        );
    }
    Ok(())
}

/// Return whether the enhanced dimension index sequence names the temporal
/// position index tag `(0020,9128)`.
fn dimension_index_contains_temporal(obj: &Dataset, path: &Path) -> Result<bool> {
    let Some(element) = obj.element(DicomTag::new(0x0020, 0x9222)).ok() else {
        return Ok(false);
    };
    let Value::Sequence(sequence) = element.value() else {
        bail!(
            "DICOM multiframe: DimensionIndexSequence is not a sequence in {:?}",
            path
        );
    };
    for (item_index, item) in sequence.items().iter().enumerate() {
        let pointer = item.element(DicomTag::new(0x0020, 0x9165)).with_context(|| {
            format!(
                "DICOM multiframe: DimensionIndexPointer is missing from DimensionIndexSequence item {} in {:?}",
                item_index, path
            )
        })?;
        let Value::Primitive(PrimitiveValue::Tags(tags)) = pointer.value() else {
            bail!(
                "DICOM multiframe: DimensionIndexPointer has an invalid value in item {} in {:?}",
                item_index,
                path
            );
        };
        if tags.contains(&DicomTag::new(0x0020, 0x9128)) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Collect temporal position indices from shared and per-frame functional
/// groups. A single value of one is spatially compatible; any variation is not.
fn temporal_position_indices(obj: &Dataset, path: &Path) -> Result<Vec<u32>> {
    const FRAME_CONTENT_SEQUENCE: DicomTag = DicomTag::new(0x0020, 0x9111);
    const TEMPORAL_POSITION_INDEX: DicomTag = DicomTag::new(0x0020, 0x9128);
    let mut indices = Vec::new();
    for sequence_tag in [DicomTag::new(0x5200, 0x9229), DicomTag::new(0x5200, 0x9230)] {
        let Some(sequence_element) = obj.element(sequence_tag).ok() else {
            continue;
        };
        let Value::Sequence(sequence) = sequence_element.value() else {
            bail!(
                "DICOM multiframe: functional group tag {:?} is not a sequence in {:?}",
                sequence_tag,
                path
            );
        };
        for (group_index, group) in sequence.items().iter().enumerate() {
            let Some(frame_content_element) = group.element(FRAME_CONTENT_SEQUENCE).ok() else {
                continue;
            };
            let Value::Sequence(frame_content) = frame_content_element.value() else {
                bail!(
                    "DICOM multiframe: FrameContentSequence is not a sequence in group {} in {:?}",
                    group_index,
                    path
                );
            };
            let Some(frame_content_item) = frame_content.items().first() else {
                continue;
            };
            let Some(index_element) = frame_content_item.element(TEMPORAL_POSITION_INDEX).ok()
            else {
                continue;
            };
            indices.push(index_element.to_num::<u32>().with_context(|| {
                format!(
                    "DICOM multiframe: TemporalPositionIndex is invalid in group {} in {:?}",
                    group_index, path
                )
            })?);
        }
    }
    Ok(indices)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ritk_dicom::dataset::{DataElement, VR};

    #[test]
    fn single_frame_can_reference_frame_time_and_mixed_multi_frame_pointer_cannot() {
        let path = Path::new("synthetic-cine.dcm");
        let mut dataset = Dataset::new();
        let pointer = DicomTag::new(0x0028, 0x0009);
        let frame_time = DicomTag::new(0x0018, 0x1063);
        let other = DicomTag::new(0x0020, 0x0032);
        dataset.put(DataElement::new(
            pointer,
            VR::AT,
            PrimitiveValue::Tags([other, frame_time].into_iter().collect()),
        ));
        dataset.put_value(frame_time, VR::DS, "0");
        assert!(reject_cine_frame_axis(path, &dataset, 1, true).is_ok());
        assert!(reject_cine_frame_axis(path, &dataset, 2, false).is_err());
    }
    #[test]
    fn legacy_guard_does_not_claim_enhanced_ultrasound_axis() {
        let path = Path::new("enhanced-ultrasound-volume.dcm");
        let mut dataset = Dataset::new();
        dataset.put_value(
            ritk_dicom::tags::SOP_CLASS_UID,
            VR::UI,
            "1.2.840.10008.5.1.4.1.1.6.2",
        );
        let file = DicomFile::new(ritk_dicom::dataset::FileMeta::default(), dataset);
        let legacy_us = legacy_us_spatial_identity(path, &file).expect("distinct SOP");
        assert!(!legacy_us);
        assert!(reject_cine_frame_axis(path, &file, 2, legacy_us).is_ok());
    }
}
