//! Temporal-dimension validation for DICOM multi-frame objects.

use super::super::sop_class::{classify_sop_class, SopClassKind};
use anyhow::{bail, Context, Result};
use ritk_dicom::dataset::{Dataset, DicomFile, DicomTag, PrimitiveValue, Value};
use std::path::Path;

const FRAME_INCREMENT_POINTER: DicomTag = DicomTag::new(0x0028, 0x0009);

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

/// Decide whether a multi-frame object's frame axis may be read as depth.
/// The spatial readers call only this; it reads the Frame Increment Pointer
/// once and applies the cine, legacy ultrasound and NM rules in turn.
pub(in crate::format::dicom) fn reject_non_spatial_frame_axes(
    path: &Path,
    obj: &DicomFile,
    frames: usize,
    legacy_us: bool,
) -> Result<()> {
    if frames <= 1 {
        return Ok(());
    }
    let pointer = match obj.get(FRAME_INCREMENT_POINTER) {
        None => None,
        Some(element) => {
            let Value::Primitive(PrimitiveValue::Tags(tags)) = element.value() else {
                bail!("DICOM multiframe: invalid Frame Increment Pointer in {path:?}");
            };
            Some(&tags[..])
        }
    };
    reject_cine_frame_axis(path, pointer, legacy_us)?;
    reject_nm_frame_axes(path, obj, pointer, frames)
}

/// A scalar or vector Frame Increment Pointer identifies time, not depth.
fn reject_cine_frame_axis(
    path: &Path,
    pointer: Option<&[DicomTag]>,
    legacy_us: bool,
) -> Result<()> {
    const FRAME_TIME: DicomTag = DicomTag::new(0x0018, 0x1063);
    const FRAME_TIME_VECTOR: DicomTag = DicomTag::new(0x0018, 0x1065);
    if pointer.is_some_and(|tags| tags.contains(&FRAME_TIME) || tags.contains(&FRAME_TIME_VECTOR)) {
        bail!(
            "DICOM multiframe: Frame Increment Pointer declares temporal cine in {path:?}; this spatial volume reader cannot interpret time as depth"
        );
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

/// PS3.3 C.8.4.8 indexes NM frames by every vector the Frame Increment Pointer
/// names; only Slice Vector (0054,0080) is spatial. Fail closed: the pointer
/// is Type 1 and each vector it names is Type 1C, so a missing pointer or a
/// missing named vector leaves the frame axis unknown. Allow-list: every other
/// named axis must hold one distinct value, so energy windows, detectors,
/// phases, rotations, gates, angles, time slices and any future axis are
/// refused instead of becoming depth. Each named vector holds one value per
/// frame (C.8.4.8), so a vector of any other length leaves some frames
/// with an unknown axis value and is refused too.
fn reject_nm_frame_axes(
    path: &Path,
    obj: &DicomFile,
    pointer: Option<&[DicomTag]>,
    frames: usize,
) -> Result<()> {
    const SLICE_VECTOR: DicomTag = DicomTag::new(0x0054, 0x0080);
    let is_nm = |uid: &str| {
        classify_sop_class(uid.trim_end_matches('\0')) == SopClassKind::NuclearMedicineImageStorage
    };
    let dataset_nm = obj
        .get(ritk_dicom::tags::SOP_CLASS_UID)
        .and_then(|element| element.to_str().ok())
        .is_some_and(|uid| is_nm(&uid));
    if !(dataset_nm || is_nm(obj.meta().media_storage_sop_class_uid())) {
        return Ok(());
    }
    let Some(tags) = pointer.filter(|tags| !tags.is_empty()) else {
        bail!(
            "DICOM multiframe: multi-frame NM in {path:?} has no Frame Increment Pointer (0028,0009); PS3.3 C.8.4.8 requires it, so the frame axis is unknown and cannot be read as depth"
        );
    };
    for &axis in tags {
        let Some(element) = obj.get(axis) else {
            bail!(
                "DICOM multiframe: NM Frame Increment Pointer names {} {axis} but that vector is missing in {path:?}; PS3.3 C.8.4.8 requires it, so the frame axis is unknown",
                nm_axis_name(axis)
            );
        };
        let values = element.to_str().with_context(|| {
            format!("DICOM multiframe: NM frame axis {axis} is not a value vector in {path:?}")
        })?;
        let values: Vec<&str> = if values.trim().is_empty() {
            Vec::new()
        } else {
            values.split('\\').map(str::trim).collect()
        };
        if values.len() != frames {
            bail!(
                "DICOM multiframe: NM {} {axis} holds {} values for {frames} frames in {path:?}; PS3.3 C.8.4.8 requires one value per frame",
                nm_axis_name(axis),
                values.len()
            );
        }
        if axis == SLICE_VECTOR {
            continue;
        }
        if values.iter().any(|value| *value != values[0]) {
            bail!(
                "DICOM multiframe: NM Frame Increment Pointer axis {} {axis} varies across frames in {path:?}; this spatial volume reader opens only Slice Vector (0054,0080) as depth",
                nm_axis_name(axis)
            );
        }
    }
    Ok(())
}

fn nm_axis_name(tag: DicomTag) -> &'static str {
    match (tag.group, tag.element) {
        (0x0054, 0x0010) => "Energy Window Vector",
        (0x0054, 0x0020) => "Detector Vector",
        (0x0054, 0x0030) => "Phase Vector",
        (0x0054, 0x0050) => "Rotation Vector",
        (0x0054, 0x0060) => "R-R Interval Vector",
        (0x0054, 0x0070) => "Time Slot Vector",
        (0x0054, 0x0080) => "Slice Vector",
        (0x0054, 0x0090) => "Angular View Vector",
        (0x0054, 0x0100) => "Time Slice Vector",
        _ => "unrecognized",
    }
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
        // In a classic MR instance this count describes the series. The
        // catalog has already partitioned its planes by temporal identifier.
        if temporal_positions > 1 && !classic_timepoint(obj, temporal_positions) {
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
        let file = DicomFile::new(ritk_dicom::dataset::FileMeta::default(), dataset);
        assert!(reject_non_spatial_frame_axes(path, &file, 1, true).is_ok());
        assert!(reject_non_spatial_frame_axes(path, &file, 2, false).is_err());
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
        assert!(reject_non_spatial_frame_axes(path, &file, 2, legacy_us).is_ok());
    }

    const NM: &str = "1.2.840.10008.5.1.4.1.1.20";
    const ENERGY_WINDOW: DicomTag = DicomTag::new(0x0054, 0x0010);
    const DETECTOR: DicomTag = DicomTag::new(0x0054, 0x0020);
    const ROTATION: DicomTag = DicomTag::new(0x0054, 0x0050);
    const TIME_SLOT: DicomTag = DicomTag::new(0x0054, 0x0070);
    const SLICE: DicomTag = DicomTag::new(0x0054, 0x0080);

    /// Four-frame NM object whose Frame Increment Pointer names `axes` in
    /// order, each carrying its own frame-index vector.
    fn nm_file(sop: &str, axes: &[(DicomTag, &[u16])]) -> DicomFile {
        let mut dataset = Dataset::new();
        dataset.put_value(ritk_dicom::tags::SOP_CLASS_UID, VR::UI, sop);
        dataset.put(DataElement::new(
            FRAME_INCREMENT_POINTER,
            VR::AT,
            PrimitiveValue::Tags(axes.iter().map(|(tag, _)| *tag).collect()),
        ));
        for (tag, values) in axes {
            dataset.put(DataElement::new(
                *tag,
                VR::US,
                PrimitiveValue::U16(values.iter().copied().collect()),
            ));
        }
        let mut meta = ritk_dicom::dataset::FileMeta::default();
        meta.media_storage_sop_class_uid = sop.to_owned();
        DicomFile::new(meta, dataset)
    }

    #[test]
    fn nm_opens_as_depth_only_when_slice_vector_is_the_sole_varying_axis() {
        let path = Path::new("synthetic-nm.dcm");
        let slices: &[u16] = &[1, 2, 3, 4];
        for axes in [
            vec![(SLICE, slices)],
            vec![
                (ENERGY_WINDOW, &[1, 1, 1, 1][..]),
                (DETECTOR, &[1, 1, 1, 1][..]),
                (SLICE, slices),
            ],
        ] {
            let file = nm_file(NM, &axes);
            assert!(
                reject_non_spatial_frame_axes(path, &file, 4, false).is_ok(),
                "{axes:?}"
            );
        }
    }

    /// C.8.4.8: each named vector holds one value per frame, so a short
    /// or long vector leaves some frames with an unknown axis value.
    #[test]
    fn nm_vector_with_a_value_count_other_than_the_frame_count_is_refused() {
        let path = Path::new("synthetic-nm.dcm");
        let slices: &[u16] = &[1, 2, 3, 4];
        for (axes, short) in [
            (
                vec![
                    (ENERGY_WINDOW, &[1][..]),
                    (DETECTOR, &[2][..]),
                    (SLICE, slices),
                ],
                "Energy Window Vector",
            ),
            (vec![(SLICE, &[1, 2, 3][..])], "Slice Vector"),
            (vec![(SLICE, &[1, 2, 3, 4, 5][..])], "Slice Vector"),
        ] {
            let file = nm_file(NM, &axes);
            let diagnostic = format!(
                "{:#}",
                reject_non_spatial_frame_axes(path, &file, 4, false).expect_err("length")
            );
            assert!(diagnostic.contains(short), "{diagnostic}");
            assert!(diagnostic.contains("values for 4 frames"), "{diagnostic}");
        }
    }

    /// PS3.3 C.8.4.8: the pointer is Type 1 and each vector it names is
    /// Type 1C, so a missing one leaves the frame axis unknown.
    #[test]
    fn nm_without_its_frame_axis_attributes_is_refused() {
        let path = Path::new("synthetic-nm.dcm");
        let slices: &[u16] = &[1, 2, 3, 4];
        for (pointer, missing) in [
            (vec![TIME_SLOT, SLICE], "Time Slot Vector (0054,0070)"),
            (
                vec![ENERGY_WINDOW, SLICE],
                "Energy Window Vector (0054,0010)",
            ),
            (vec![SLICE, DETECTOR], "Detector Vector (0054,0020)"),
        ] {
            let mut file = nm_file(NM, &[(SLICE, slices)]);
            file.put(DataElement::new(
                FRAME_INCREMENT_POINTER,
                VR::AT,
                PrimitiveValue::Tags(pointer.into_iter().collect()),
            ));
            let diagnostic = format!(
                "{:#}",
                reject_non_spatial_frame_axes(path, &file, 4, false).expect_err("unknown axis")
            );
            assert!(diagnostic.contains(missing), "{diagnostic}");
            assert!(diagnostic.contains("vector is missing"), "{diagnostic}");
        }
        let mut no_slices = nm_file(NM, &[(SLICE, slices)]);
        no_slices.remove_element(SLICE);
        assert!(reject_non_spatial_frame_axes(path, &no_slices, 4, false).is_err());

        let mut no_pointer = nm_file(NM, &[(SLICE, slices)]);
        no_pointer.remove_element(FRAME_INCREMENT_POINTER);
        let diagnostic = format!(
            "{:#}",
            reject_non_spatial_frame_axes(path, &no_pointer, 4, false).expect_err("Type 1")
        );
        assert!(
            diagnostic.contains("no Frame Increment Pointer"),
            "{diagnostic}"
        );
        // One frame needs no axis, and other IODs keep their own rules.
        assert!(reject_non_spatial_frame_axes(path, &no_pointer, 1, false).is_ok());
        let mut other = nm_file("1.2.840.10008.5.1.4.1.1.7.3", &[(SLICE, slices)]);
        other.remove_element(FRAME_INCREMENT_POINTER);
        assert!(reject_non_spatial_frame_axes(path, &other, 4, false).is_ok());
    }

    #[test]
    fn nm_time_angle_and_energy_axes_are_not_depth() {
        let path = Path::new("synthetic-nm.dcm");
        let unlisted = DicomTag::new(0x0009, 0x1010);
        for (axis, name) in [
            (TIME_SLOT, "Time Slot Vector"),
            (ROTATION, "Rotation Vector"),
            (ENERGY_WINDOW, "Energy Window Vector"),
            (unlisted, "unrecognized"),
        ] {
            let file = nm_file(NM, &[(axis, &[1, 2, 1, 2]), (SLICE, &[1, 1, 2, 2])]);
            let diagnostic = format!(
                "{:#}",
                reject_non_spatial_frame_axes(path, &file, 4, false)
                    .expect_err("non-spatial NM axis")
            );
            assert!(diagnostic.contains(name), "{diagnostic}");
            assert!(diagnostic.contains(&axis.to_string()), "{diagnostic}");
            // A single frame, or a non-NM object, is outside this decision.
            assert!(reject_non_spatial_frame_axes(path, &file, 1, false).is_ok());
            let other = nm_file("1.2.840.10008.5.1.4.1.1.7.3", &[(axis, &[1, 2, 1, 2])]);
            assert!(reject_non_spatial_frame_axes(path, &other, 4, false).is_ok());
        }
    }
}

fn classic_timepoint(obj: &Dataset, count: u32) -> bool {
    obj.get(DicomTag::new(8, 0x16))
        .and_then(|e| e.to_str().ok())
        .is_some_and(|s| s.trim_end_matches(['\0', ' ']) == "1.2.840.10008.5.1.4.1.1.4")
        && obj
            .get(DicomTag::new(0x28, 8))
            .is_none_or(|e| e.to_num::<u32>().ok() == Some(1))
        && obj
            .get(DicomTag::new(0x20, 0x100))
            .and_then(|e| e.to_num::<u32>().ok())
            .is_some_and(|i| (1..=count).contains(&i))
}
