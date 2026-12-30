//! Assemble reader metadata for the selected DICOM series.

use aequitas::systems::si::units::Millimeter;
use ritk_dicom::dataset::DicomTag;
use std::collections::HashMap;
use std::path::Path;

use super::super::types::{DicomReadMetadata, DicomSliceMetadata, SeriesFirstSeen, SeriesGeometry};
use crate::format::dicom::object_model::{DicomObjectModel, DicomObjectNode, DicomPreservationSet};

/// Assemble a [`DicomReadMetadata`] from a [`SeriesFirstSeen`] accumulator, sorted slices,
/// and computed geometry fields.
pub(super) fn assemble_metadata(
    first: SeriesFirstSeen,
    slices: Vec<DicomSliceMetadata>,
    geometry: SeriesGeometry,
    series_object: DicomObjectModel,
) -> DicomReadMetadata {
    let SeriesGeometry {
        rows,
        cols,
        spacing,
        origin,
        direction,
    } = geometry;
    DicomReadMetadata {
        series_instance_uid: first.series_instance_uid,
        study_instance_uid: first.study_instance_uid,
        frame_of_reference_uid: first.frame_of_reference_uid,
        series_description: first.series_description,
        modality: first.modality,
        patient_id: first.patient_id,
        patient_name: first.patient_name,
        study_date: first.study_date,
        series_date: first.series_date,
        series_time: first.series_time,
        dimensions: [rows, cols, slices.len()],
        spacing,
        origin,
        direction,
        bits_allocated: first.bits_allocated,
        bits_stored: first.bits_stored,
        high_bit: first.high_bit,
        photometric_interpretation: first.photometric_interpretation,
        slices,
        private_tags: HashMap::new(),
        preservation: DicomPreservationSet {
            object: series_object,
            preserved: Vec::new(),
            // Per-slice retention losses stay on their own slice so each one
            // keeps an exact frame scope; see `inventory::dicom_metadata_losses`.
            losses: Vec::new(),
            source_framing: Default::default(),
        },
        enhanced_pet_suv: None,
        slice_sources: None,
        classic_mr_group: None,
        enhanced_pet_selection: None,
        classic_pet_calibration: first.classic_pet_calibration.common(),
        patient_weight_kg: first.patient_weight_kg,
        decay_correction: first.decay_correction,
        pet_pixels_in_bq_per_ml: first.pet_pixels_in_bq_per_ml.unwrap_or(false),
        radionuclide_total_dose_bq: first.radionuclide_total_dose_bq,
        radiopharmaceutical_start_time: first.radiopharmaceutical_start_time,
        radionuclide_half_life_s: first.radionuclide_half_life_s,
    }
}

/// Build a `DicomObjectModel` from the slice metadata for a series.
///
/// This constructs a lightweight object model populated with the key
/// per-instance tags (SOP Instance UID, Instance Number, Slice Location,
/// Image Position/Orientation, Pixel Spacing, Slice Thickness, SOP Class UID)
/// so downstream consumers can inspect series-level DICOM attributes without
/// re-parsing the original files.
pub(super) fn build_series_object(path: &Path, slices: &[DicomSliceMetadata]) -> DicomObjectModel {
    let mut series_object = DicomObjectModel::with_source(path.to_path_buf());
    for slice in slices {
        if let Some(uid) = slice.sop_instance_uid.as_ref() {
            series_object.insert(DicomObjectNode::text(
                DicomTag::new(0x0008, 0x0018),
                "UI",
                uid.as_str().to_string(),
            ));
        }
        if let Some(instance_number) = slice.instance_number {
            series_object.insert(DicomObjectNode::with_value(
                DicomTag::new(0x0020, 0x0013),
                "IS",
                instance_number,
            ));
        }
        if let Some(slice_location) = slice.slice_location {
            series_object.insert(DicomObjectNode::with_value(
                DicomTag::new(0x0020, 0x1041),
                "DS",
                slice_location.in_unit::<Millimeter>(),
            ));
        }
        if let Some(position) = slice.image_position_mm() {
            series_object.insert(DicomObjectNode::text(
                DicomTag::new(0x0020, 0x0032),
                "DS",
                format!("{:.6}\\{:.6}\\{:.6}", position[0], position[1], position[2]),
            ));
        }
        if let Some(orientation) = slice.image_orientation_patient {
            series_object.insert(DicomObjectNode::text(
                DicomTag::new(0x0020, 0x0037),
                "DS",
                format!(
                    "{:.6}\\{:.6}\\{:.6}\\{:.6}\\{:.6}\\{:.6}",
                    orientation[0],
                    orientation[1],
                    orientation[2],
                    orientation[3],
                    orientation[4],
                    orientation[5]
                ),
            ));
        }
        if let Some(pixel_spacing) = slice.pixel_spacing_mm() {
            series_object.insert(DicomObjectNode::text(
                DicomTag::new(0x0028, 0x0030),
                "DS",
                format!("{:.6}\\{:.6}", pixel_spacing[0], pixel_spacing[1]),
            ));
        }
        if let Some(slice_thickness) = slice.slice_thickness {
            series_object.insert(DicomObjectNode::with_value(
                DicomTag::new(0x0018, 0x0050),
                "DS",
                slice_thickness.in_unit::<Millimeter>(),
            ));
        }
        if let Some(sop_class_uid) = slice.sop_class_uid.as_ref() {
            series_object.insert(DicomObjectNode::text(
                DicomTag::new(0x0008, 0x0016),
                "UI",
                sop_class_uid.as_str().to_string(),
            ));
        }
    }
    series_object
}
