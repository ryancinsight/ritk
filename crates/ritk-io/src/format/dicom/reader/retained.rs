//! Descriptive metadata retained by a decoded volume, separate from source bytes.

use super::types::{DicomReadMetadata, DicomSliceMetadata};

impl DicomReadMetadata {
    /// Clone descriptive metadata and exact scalar samples, but not encoded Part-10 buffers.
    ///
    /// The original scan still owns its encoded data for operations such as reloading or export.
    #[must_use]
    pub fn clone_without_part10_bytes(&self) -> Self {
        Self {
            series_instance_uid: self.series_instance_uid,
            study_instance_uid: self.study_instance_uid,
            frame_of_reference_uid: self.frame_of_reference_uid,
            series_description: self.series_description.clone(),
            modality: self.modality,
            patient_id: self.patient_id.clone(),
            patient_name: self.patient_name.clone(),
            study_date: self.study_date,
            series_date: self.series_date,
            series_time: self.series_time,
            dimensions: self.dimensions,
            spacing: self.spacing,
            origin: self.origin,
            direction: self.direction,
            bits_allocated: self.bits_allocated,
            bits_stored: self.bits_stored,
            high_bit: self.high_bit,
            photometric_interpretation: self.photometric_interpretation,
            slice_sources: self.slice_sources.clone(),
            classic_mr_group: self.classic_mr_group.clone(),
            slices: self
                .slices
                .iter()
                .map(DicomSliceMetadata::clone_without_part10_bytes)
                .collect(),
            private_tags: self.private_tags.clone(),
            enhanced_pet_suv: self.enhanced_pet_suv.clone(),
            enhanced_pet_selection: self.enhanced_pet_selection.clone(),
            classic_pet_calibration: self.classic_pet_calibration,
            preservation: self.preservation.clone(),
            patient_weight_kg: self.patient_weight_kg,
            decay_correction: self.decay_correction,
            pet_pixels_in_bq_per_ml: self.pet_pixels_in_bq_per_ml,
            radionuclide_total_dose_bq: self.radionuclide_total_dose_bq,
            radiopharmaceutical_start_time: self.radiopharmaceutical_start_time,
            radionuclide_half_life_s: self.radionuclide_half_life_s,
        }
    }
}

impl DicomSliceMetadata {
    fn clone_without_part10_bytes(&self) -> Self {
        Self {
            path: self.path.clone(),
            preservation: self.preservation.clone(),
            sop_instance_uid: self.sop_instance_uid,
            instance_number: self.instance_number,
            slice_location: self.slice_location,
            image_position_patient: self.image_position_patient,
            image_orientation_patient: self.image_orientation_patient,
            pixel_spacing: self.pixel_spacing,
            slice_thickness: self.slice_thickness,
            rescale_slope: self.rescale_slope,
            rescale_intercept: self.rescale_intercept,
            sop_class_uid: self.sop_class_uid,
            transfer_syntax_uid: self.transfer_syntax_uid,
            private_tags: self.private_tags.clone(),
            pixel_representation: self.pixel_representation,
            bits_allocated: self.bits_allocated,
            bits_stored: self.bits_stored,
            value_unit: self.value_unit.clone(),
            window_center: self.window_center.clone(),
            window_width: self.window_width.clone(),
            gantry_tilt: self.gantry_tilt,
            patient_position: self.patient_position.clone(),
            part10_bytes: None,
            stored_padding: self.stored_padding,
            exact_pixels: self.exact_pixels.clone(),
            jpeg2000_sign_conflict: self.jpeg2000_sign_conflict,
            mr_stack: self.mr_stack.clone(),
            overlay_planes: self.overlay_planes.clone(),
        }
    }
}
