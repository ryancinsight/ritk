//! RT Dose writer — serialize an [`RtDoseGrid`] to a DICOM Part-10 file.

use anyhow::{Context, Result};
use ritk_dicom::dataset::Dataset;
use ritk_dicom::dataset::DicomTag;
use ritk_dicom::dataset::FileMetaBuilder;
use ritk_dicom::dataset::Sequence;
use ritk_dicom::dataset::Value;
use ritk_dicom::dataset::{DataElement, PrimitiveValue, VR};
use std::path::Path;

use super::types::{RtDoseGrid, RtDoseType, RT_DOSE_SOP_CLASS_UID};
use crate::format::dicom::rt_plan::RT_PLAN_SOP_CLASS_UID;
use crate::format::dicom::transfer_syntax::EXPLICIT_VR_LE;
use crate::format::dicom::writer::decimal_string::{
    format_dicom_decimal, format_pair, format_six, format_triplet,
};
use crate::format::dicom::writer::pixel_encoding::{
    emit_pixel_format_tags, generate_series_uid, validate_image_shape, validate_spatial_metadata,
    MONOCHROME2,
};
use crate::format::dicom::writer::DicomWriteError;
use eunomia::convert::IntegerTarget;

/// Write an [`RtDoseGrid`] to a DICOM RT Dose Storage file at `path`.
///
/// # Write/Read Invariant
///
/// For every voxel index `k`:
///   `dose_gy[k] = f64::from(raw[k]) * dose_grid_scaling`
///
/// Encoding rounds `dose_gy[k] / dose_grid_scaling` to a 32-bit sample:
/// unsigned for PHYSICAL/EFFECTIVE dose and two's complement for ERROR dose
/// (PS3.3 C.8.8.3.4). Non-finite and out-of-range values, and negative values
/// of an unsigned type, are rejected. The half-step quantization bound applies
/// in exact arithmetic; floating-point division and decimal-string scaling
/// serialization add their respective rounding errors.
/// BitsAllocated/BitsStored/HighBit are 32/32/31; PixelRepresentation is 1 for
/// ERROR and 0 otherwise. Dose Units (3004,0002) is `GY` and the summation
/// type is written to Dose Summation Type (3004,000A).
///
/// # Errors
/// - `grid.dose_gy.len() != grid.n_frames * grid.rows * grid.cols`
/// - `grid.frame_offsets.len() != grid.n_frames`
/// - `!grid.dose_grid_scaling.is_finite() || grid.dose_grid_scaling <= 0.0`
/// - Invalid dimensions, samples, or spatial metadata return [`DicomWriteError`]
///   before opening the output. The complete file is serialized in memory first.
/// - File cannot be created or written at `path`.
pub fn write_rt_dose<P: AsRef<Path>>(path: P, grid: &RtDoseGrid) -> Result<()> {
    let path = path.as_ref();

    let dimensions =
        validate_image_shape([grid.n_frames, grid.rows, grid.cols], grid.dose_gy.len())?;
    if grid.frame_offsets.len() != grid.n_frames {
        return Err(DicomWriteError::FrameMetadataCountMismatch {
            expected: grid.n_frames,
            actual: grid.frame_offsets.len(),
        }
        .into());
    }
    if !grid.dose_grid_scaling.is_finite() || grid.dose_grid_scaling <= 0.0 {
        return Err(DicomWriteError::PixelRangeOutOfRange.into());
    }

    let sop_instance_uid = generate_series_uid();

    validate_spatial_metadata(
        grid.pixel_spacing.as_ref().map_or(&[], |v| v.as_slice()),
        grid.image_position.as_ref().map_or(&[], |v| v.as_slice()),
        grid.image_orientation
            .as_ref()
            .map_or(&[], |v| v.as_slice()),
    )?;
    if grid.frame_offsets.iter().any(|value| !value.is_finite()) {
        return Err(DicomWriteError::InvalidSpatialMetadata.into());
    }
    let mut pixel_bytes = Vec::new();
    pixel_bytes
        .try_reserve_exact(
            dimensions
                .total_samples
                .checked_mul(4)
                .ok_or(DicomWriteError::PixelCountOverflow)?,
        )
        .map_err(|_| DicomWriteError::PixelAllocationFailed)?;
    // PS3.3 C.8.8.3.4: ERROR dose is two's complement, every other type unsigned.
    let signed = grid.dose_type == RtDoseType::Error;
    let (min, max) = if signed {
        (f64::from(i32::MIN), f64::from(i32::MAX))
    } else {
        (0.0, f64::from(u32::MAX))
    };
    for (index, &v) in grid.dose_gy.iter().enumerate() {
        if !v.is_finite() {
            return Err(DicomWriteError::NonFinitePixel { index }.into());
        }
        let encoded = (v / grid.dose_grid_scaling).round();
        if (!signed && v < 0.0) || !encoded.is_finite() || !(min..=max).contains(&encoded) {
            return Err(DicomWriteError::EncodedPixelOutOfRange { index }.into());
        }
        if signed {
            pixel_bytes.extend_from_slice(&i32::from_truncated(encoded).to_le_bytes());
        } else {
            pixel_bytes.extend_from_slice(&u32::from_truncated(encoded).to_le_bytes());
        }
    }

    let mut obj = Dataset::new();

    obj.put_value(DicomTag::new(0x0008, 0x0016), VR::UI, RT_DOSE_SOP_CLASS_UID);
    obj.put_value(
        DicomTag::new(0x0008, 0x0018),
        VR::UI,
        sop_instance_uid.as_str(),
    );
    obj.put_value(DicomTag::new(0x0008, 0x0060), VR::CS, "RTDOSE");
    obj.put_value(DicomTag::new(0x0028, 0x0002), VR::US, 1u16);
    obj.put_value(DicomTag::new(0x0028, 0x0004), VR::CS, MONOCHROME2);
    obj.put_value(
        DicomTag::new(0x0028, 0x0008),
        VR::IS,
        grid.n_frames.to_string().as_str(),
    );
    obj.put_value(
        DicomTag::new(0x0028, 0x0010),
        VR::US,
        dimensions.rows_attribute,
    );
    obj.put_value(
        DicomTag::new(0x0028, 0x0011),
        VR::US,
        dimensions.columns_attribute,
    );
    emit_pixel_format_tags::<u32>(&mut obj);
    if signed {
        obj.put_value(DicomTag::new(0x0028, 0x0103), VR::US, 1u16);
    }
    // Dose Units (3004,0002); `dose_gy` is absolute dose in Gy.
    obj.put_value(DicomTag::new(0x3004, 0x0002), VR::CS, "GY");
    obj.put_value(
        DicomTag::new(0x3004, 0x000A),
        VR::CS,
        grid.dose_summation_type.as_dicom_str(),
    );
    obj.put_value(
        DicomTag::new(0x3004, 0x0004),
        VR::CS,
        grid.dose_type.as_dicom_str(),
    );
    obj.put_value(
        DicomTag::new(0x3004, 0x000E),
        VR::DS,
        format_dicom_decimal(grid.dose_grid_scaling)?,
    );

    let offset_str = grid
        .frame_offsets
        .iter()
        .map(|v| format_dicom_decimal(*v))
        .collect::<Result<Vec<_>>>()?
        .join("\\");
    obj.put_value(DicomTag::new(0x3004, 0x000C), VR::DS, offset_str.as_str());

    if let Some(pos) = grid.image_position {
        let s = format_triplet(pos)?;
        obj.put_value(DicomTag::new(0x0020, 0x0032), VR::DS, s.as_str());
    }
    if let Some(ori) = grid.image_orientation {
        let s = format_six(ori)?;
        obj.put_value(DicomTag::new(0x0020, 0x0037), VR::DS, s.as_str());
    }
    if let Some(ps) = grid.pixel_spacing {
        let s = format_pair(ps)?;
        obj.put_value(DicomTag::new(0x0028, 0x0030), VR::DS, s.as_str());
    }

    if let Some(plan_uid) = grid
        .referenced_rt_plan_sop_instance_uid
        .as_ref()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
    {
        let mut item = Dataset::new();
        item.put_value(DicomTag::new(0x0008, 0x1150), VR::UI, RT_PLAN_SOP_CLASS_UID);
        item.put_value(DicomTag::new(0x0008, 0x1155), VR::UI, plan_uid);
        obj.put(DataElement::new(
            DicomTag::new(0x300C, 0x0002),
            VR::SQ,
            Value::from(Sequence::new(
                vec![item],
                ritk_dicom::dataset::Length::Undefined,
            )),
        ));
    }

    obj.put_value(
        DicomTag::new(0x7FE0, 0x0010),
        VR::OW,
        PrimitiveValue::from(pixel_bytes),
    );

    let file = obj
        .with_meta(
            FileMetaBuilder::new()
                .media_storage_sop_class_uid(RT_DOSE_SOP_CLASS_UID)
                .media_storage_sop_instance_uid(sop_instance_uid.as_str())
                .transfer_syntax(EXPLICIT_VR_LE),
        )
        .context("build RT Dose file meta")?;
    crate::format::dicom::writer::output::write_file(path, &file)
}
