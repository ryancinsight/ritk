//! Derived single-frame output. Only copy identity and units, never the
//! acquisition's geometry, LUTs, pixel description or private transforms.
use super::{
    decimal_string::format_dicom_decimal,
    geometry::SeriesGeometry,
    output::write_file,
    pixel_encoding::{
        emit_pixel_format_tags, generate_instance_uid, generate_series_uid, validate_image_shape,
        DICOM_SOP_CLASS_SECONDARY_CAPTURE,
    },
    pixel_preflight::preflight_native_pixel_data,
};
use crate::format::dicom::{
    identity::uid_is_valid, transfer_syntax::EXPLICIT_VR_LE, DicomValueUnit,
};
use crate::{DicomReadMetadata, StoredPaddingMask};
use aequitas::systems::si::{quantities::Length, units::Millimeter};
use anyhow::{ensure, Context, Result};
use ritk_dicom::dataset::{Dataset, DicomTag as Tag, FileMetaBuilder, VR};
use std::path::{Path, PathBuf};
mod axes;
mod provenance;
mod samples;
mod storage;

/// One spatially qualified scalar reconstruction in patient LPS coordinates.
/// Export uses derived modality instances where supported, otherwise Secondary Capture.
pub struct CorrectedSeries<'a> {
    /// Source identity, photometric interpretation and modality units.
    pub source: &'a DicomReadMetadata,
    /// Contiguous modality samples in depth, row, column order.
    pub pixels: &'a [f32],
    /// Padding on the output grid.
    pub padding: &'a StoredPaddingMask,
    /// Depth, rows, columns.
    pub shape: [usize; 3],
    /// Position of the first pixel centre in mm.
    pub origin: [f64; 3],
    /// Depth, row and column pitches in mm.
    pub spacing: [f64; 3],
    /// Row-major matrix with depth, row and column axes in its columns.
    pub direction: [f64; 9],
    /// Short description of the reconstruction, without patient information.
    pub derivation: &'a str,
}

impl CorrectedSeries<'_> {
    /// Write a new, uniquely named child of an existing directory. Only one
    /// encoded plane is live at a time. Failed writes discard the new folder.
    /// Original patient identifiers are retained. This does not anonymize.
    ///
    /// # Errors
    /// Invalid geometry, samples, identity or unsupported units, or filesystem errors.
    pub fn write_in(&self, parent: &Path) -> Result<PathBuf> {
        let dims = validate_image_shape(self.shape, self.pixels.len())?;
        let geometry = SeriesGeometry::new(
            self.origin.map(Length::from_unit::<Millimeter>),
            self.spacing.map(Length::from_unit::<Millimeter>),
            axes::columns(self.direction)?,
        );
        geometry.validate(dims.depth)?;
        let m = self.source;
        let modality = m.modality.as_deref().context("Missing modality")?;
        ensure!(
            matches!(modality, "CT" | "MR" | "PT"),
            "Expected CT, MR or PET"
        );
        let photo = m
            .photometric_interpretation
            .as_deref()
            .unwrap_or("MONOCHROME2");
        ensure!(
            matches!(photo, "MONOCHROME1" | "MONOCHROME2"),
            "Expected grayscale data"
        );
        let study = m
            .study_instance_uid
            .as_deref()
            .filter(|s| uid_is_valid(s))
            .context("Missing or invalid study UID")?;
        let frame = m
            .frame_of_reference_uid
            .as_deref()
            .filter(|s| uid_is_valid(s))
            .context("Missing or invalid frame UID")?;
        ensure!(
            m.slices.len() == 1 || m.common_spatial_reference() == Some((study, frame)),
            "Source series has inconsistent or incomplete study or frame identity"
        );
        ensure!(
            self.padding.is_empty()
                || (self.padding.is_padding(dims.total_samples - 1).is_some()
                    && self.padding.is_padding(dims.total_samples).is_none()),
            "Padding does not match the export grid"
        );
        ensure!(
            self.derivation.len() <= 1024 && self.derivation.is_ascii(),
            "Invalid derivation description"
        );
        let unit = &m
            .slices
            .first()
            .context("Missing source instances")?
            .value_unit;
        ensure!(
            m.slices.iter().all(|s| &s.value_unit == unit),
            "Conflicting source value units"
        );
        let units = match (modality, unit) {
            ("PT", DicomValueUnit::ActivityConcentration) if m.pet_pixels_in_bq_per_ml => "BQML",
            ("PT", _) if m.pixels_are_body_weight_suv() => "GML",
            ("PT", _) => anyhow::bail!("Cannot establish a common PET unit"),
            (_, DicomValueUnit::Hounsfield) => "HU",
            (_, DicomValueUnit::MassConcentration) => "MGML",
            (_, DicomValueUnit::Unspecified) => "US",
            (_, DicomValueUnit::Declared(code))
                if !code.trim().is_empty()
                    && code.len() <= 64
                    && code.bytes().all(|b| matches!(b, b' '..=b'~') && b != b'\\') =>
            {
                code.as_ref()
            }
            _ => anyhow::bail!("Unsupported source value unit"),
        };
        provenance::validate(m, dims.depth)?;
        let storage = storage::Storage::select(self, modality, photo, units);
        let class = storage.class();
        let series = generate_series_uid();
        let output = tempfile::Builder::new()
            .prefix("Corrected-")
            .tempdir_in(parent)?;
        for (z, data) in self.pixels.chunks_exact(dims.frame_samples).enumerate() {
            let instance = generate_instance_uid(&series, z);
            let mut obj = Dataset::new();
            storage.emit(&mut obj, z);
            for (group, element, vr, value) in [
                (8, 5, VR::CS, "ISO_IR 192"),
                (8, 0x16, VR::UI, class),
                (8, 0x18, VR::UI, instance.as_str()),
                (8, 0x20, VR::DA, m.study_date.as_deref().unwrap_or("")),
                (8, 0x30, VR::TM, ""),
                (8, 0x50, VR::SH, ""),
                (8, 0x60, VR::CS, modality),
                (8, 0x70, VR::LO, "RITK"),
                (8, 0x90, VR::PN, ""),
                (8, 0x103e, VR::LO, "Corrected reconstruction"),
                (8, 0x2111, VR::ST, self.derivation),
                (0x10, 0x10, VR::PN, m.patient_name.as_deref().unwrap_or("")),
                (0x10, 0x20, VR::LO, m.patient_id.as_deref().unwrap_or("")),
                (0x10, 0x30, VR::DA, ""),
                (0x10, 0x40, VR::CS, ""),
                (0x20, 0xd, VR::UI, study),
                (0x20, 0xe, VR::UI, series.as_str()),
                (0x20, 0x10, VR::SH, ""),
                (0x20, 0x11, VR::IS, ""),
                (0x20, 0x20, VR::CS, ""),
                (0x20, 0x60, VR::CS, ""),
                (0x20, 0x52, VR::UI, frame),
                (0x20, 0x1040, VR::LO, ""),
                (0x28, 4, VR::CS, photo),
            ] {
                obj.put_value(Tag::new(group, element), vr, value);
            }
            obj.put_value(Tag::new(0x20, 0x13), VR::IS, (z + 1).to_string());
            obj.put_value(
                Tag::new(0x18, 0x88),
                VR::DS,
                format_dicom_decimal(self.spacing[0])?,
            );
            obj.put_value(Tag::new(0x28, 2), VR::US, 1u16);
            obj.put_value(Tag::new(0x28, 0x10), VR::US, dims.rows_attribute);
            obj.put_value(Tag::new(0x28, 0x11), VR::US, dims.columns_attribute);
            emit_pixel_format_tags::<u16>(&mut obj);
            geometry.emit_plane_tags(&mut obj, z)?;
            provenance::emit(&mut obj, m, z);
            if units == "GML" {
                obj.put_value(Tag::new(0x54, 0x1006), VR::CS, "BW");
            }
            if modality == "PT" {
                obj.put_value(Tag::new(0x54, 0x1001), VR::CS, units);
            }
            if matches!(storage, storage::Storage::Ct | storage::Storage::Capture) {
                obj.put_value(Tag::new(0x28, 0x1054), VR::LO, units);
            }
            crate::format::dicom::repair::repair_values(&mut obj)?;
            samples::encode(
                &mut obj,
                data,
                self.padding,
                z * dims.frame_samples,
                storage,
            )?;
            preflight_native_pixel_data(&obj)?;
            let file = obj.with_meta(
                FileMetaBuilder::new()
                    .media_storage_sop_class_uid(class)
                    .media_storage_sop_instance_uid(instance.as_str())
                    .transfer_syntax(EXPLICIT_VR_LE),
            )?;
            write_file(&output.path().join(format!("slice_{z:05}.dcm")), &file)?;
        }
        Ok(output.keep())
    }
}
