//! Compatibility messages for loaded DICOM images.
use super::{AcquiredPlanes, LoadedVolume};

impl LoadedVolume {
    pub(crate) fn jpeg2000_sign_conflict(&self) -> bool {
        self.metadata
            .as_ref()
            .is_some_and(|meta| meta.slices.iter().any(|s| s.jpeg2000_sign_conflict))
    }

    pub(crate) fn load_status(&self, mut message: String) -> String {
        match self.acquired_planes {
            AcquiredPlanes::Mosaic => message.push_str(" — MR mosaic reconstructed from spatial tiles."),
            AcquiredPlanes::MosaicPreview => message.push_str(" — MR mosaic sheet only. Tile geometry unverified. Measurements and linking disabled."),
            _ => {}
        }
        if let Some(group) = self.selected_mr_stack() {
            message.push_str(" — Enhanced MR. Showing one spatial group: ");
            message.push_str(&group.label);
            if !group.spacing_valid || !group.depth_valid {
                message.push_str(". Incomplete or irregular geometry. Measurements limited.");
            }
        }
        if self.modality.as_deref() == Some("PT")
            && crate::dicom::pet::ClassicPetDisplay::for_volume(self).is_none()
            && !self
                .metadata
                .as_ref()
                .is_some_and(|m| m.enhanced_pet_suv.is_some())
        {
            message.push_str(" — PET displayed in modality units. SUVbw calibration unavailable.");
        }
        if self.jpeg2000_sign_conflict() {
            message.push_str(" — JPEG 2000 signedness conflicts with DICOM Pixel Representation. Using codestream signedness. Review quantitative measurements.");
        }
        if let Some(meta) = &self.metadata {
            if let Some(label) = &meta.classic_mr_group {
                message.push_str(" — Split MR series. Showing ");
                message.push_str(label);
                message.push('.');
            }
            if meta.series_instance_uid.is_none()
                && meta.modality.as_deref() == Some("CT")
                && meta.slices.len() == 1
            {
                if meta.slices[0].sop_class_uid.is_none() {
                    message.push_str(" — Standalone ACR-NEMA 2.0 CT. No DICOM identity. Grayscale display assumed.");
                } else {
                    message.push_str(" — Invalid series UID. Opened as standalone CT.");
                }
            }
            if meta.modality.as_deref() == Some("MR")
                && self.acquired_planes == AcquiredPlanes::SourceInstances
            {
                let missing = meta
                    .slices
                    .iter()
                    .filter(|s| s.image_position_patient.is_none())
                    .count();
                if missing > 0 && missing < meta.slices.len() {
                    message.push_str(" — MR position missing. Display order inferred from available geometry and slice identifiers. Depth measurements and linking unavailable.");
                } else if missing > 0
                    || meta
                        .slices
                        .iter()
                        .any(|s| s.image_orientation_patient.is_none())
                {
                    message.push_str(" — Incomplete MR geometry. Check order and orientation. Depth measurements and linking unavailable.");
                }
                if self.measurement_pixel_spacing().is_none() {
                    message.push_str(
                        " — Missing or inconsistent MR pixel spacing. Measurements unavailable.",
                    );
                }
            }
            let corrected = meta.slice_sources.as_ref().is_some_and(|v| {
                v.iter()
                    .any(|s| matches!(s, ritk_io::SliceSource::Rectified(_)))
            });
            if corrected {
                message.push_str(" — CT tilt corrected from image positions.");
            } else if meta
                .slices
                .iter()
                .any(|s| s.gantry_tilt_degrees().is_some_and(|t| t != 0.0))
            {
                message.push_str(" — Gantry tilt reported. No extra rotation applied.");
            }
            if meta.slice_sources.is_some() {
                message.push_str(" — Resampled DICOM stack. Reconstructed planes are labelled.");
            }
            if meta.modality.as_deref() == Some("CT")
                && self.acquired_planes == AcquiredPlanes::SourceInstances
            {
                if meta.slices.iter().any(|s| {
                    s.image_position_patient.is_none() || s.image_orientation_patient.is_none()
                }) {
                    message
                        .push_str(" — Incomplete CT geometry. Check slice order and orientation.");
                }
                if self.measurement_pixel_spacing().is_none() {
                    message.push_str(
                        " — Missing or inconsistent CT pixel spacing. Measurements unavailable.",
                    );
                }
            }
            use ritk_io::format::dicom::DicomSourceFraming;
            let framed = |framing: DicomSourceFraming| {
                meta.slices
                    .iter()
                    .filter(|slice| slice.preservation.source_framing == framing)
                    .count()
            };
            let recovered = framed(DicomSourceFraming::ReconstructedPart10);
            if recovered != 0 {
                use std::fmt::Write;
                let _ = write!(
                    message,
                    " — Reconstructed DICOM file metadata for {recovered} source instance(s); source unchanged."
                );
            }
            let restored = framed(DicomSourceFraming::RestoredPreamble);
            if restored != 0 {
                use std::fmt::Write;
                let _ = write!(
                    message,
                    " — Restored missing DICOM preamble for {restored} source instance(s); source unchanged."
                );
            }
        }
        message
    }
}
