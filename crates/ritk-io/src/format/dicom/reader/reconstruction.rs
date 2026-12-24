//! Scalar DICOM reconstruction, spatial resampling and decoded-buffer accounting.

mod policy;
mod stack;
#[cfg(test)]
mod stack_tests;
pub(super) mod tilt;

pub use policy::{
    CtStackPolicy, CtTrajectoryPolicy, HounsfieldFillError, OutOfFieldFill, PixelPaddingPolicy,
};
pub use stack::CtStackGeometry;

use aequitas::systems::si::quantities::Length;
use aequitas::systems::si::units::Millimeter;
use anyhow::{anyhow, bail, Context, Result};
use std::borrow::Cow;

use ritk_codecs::pixel_layout::StoredPaddingMask;
use ritk_dicom::{ParseBudget, TransferSyntaxKind};
use ritk_spatial::{Direction, Point, Spacing};

use super::geometry::{
    analyze_slice_spacing, dot, first_orientation_mismatch, resample_frames_and_padding,
    resampled_frame_count, slice_normal_from_iop, SliceCoverage, SpacingUniformity,
};
use super::pixel::read_slice_pixels;
use super::types::{DicomReadMetadata, DicomSeriesInfo, DicomSliceMetadata};
use super::DicomReadBudget;
use crate::format::dicom::value_units::reconcile_interpolation_units;

/// Owned CPU reconstruction of a scalar DICOM series with its resolved LPS grid.
#[derive(Debug)]
#[non_exhaustive]
pub struct DecodedDicomSeries {
    /// Calibrated samples in contiguous depth, row, column order.
    pub volume: Vec<f32>,
    /// Depth, height and width after spatial resampling.
    pub shape: [usize; 3],
    /// LPS millimeter position of the first voxel.
    pub origin: Point<3>,
    /// Millimeter spacing in tensor-axis order.
    pub spacing: Spacing<3>,
    /// LPS direction columns in tensor-axis order.
    pub direction: Direction<3>,
    /// Validated descriptive metadata after releasing encoded slice bytes.
    pub metadata: DicomReadMetadata,
    /// Whether voxel planes were mapped onto a new uniform grid rather than
    /// retaining a direct one-to-one index into the source instances.
    pub resampled_slice_grid: bool,
    /// Stored-integer padding samples and voxels outside every acquired CT
    /// plane. Padding keeps its calibrated value unless the
    /// [`PixelPaddingPolicy`] fills it; out-of-field voxels hold the
    /// [`OutOfFieldFill`] value, by default [`ritk_dicom::modality_air`].
    pub padding: StoredPaddingMask,
    /// Acquired-plane geometry of a CT series, measured before reconstruction.
    pub ct_stack: Option<CtStackGeometry>,
}

/// Reconstruct a scanned scalar series directly into an owned CPU buffer.
///
/// The image API uses this same decoder. A caller that consumes the buffer
/// can transfer ownership without copying an entire study to and from a tensor.
///
/// # Errors
///
/// Reports parser or decoded-volume budget violations, invalid series grids,
/// unsupported transfer syntaxes, and pixel decoding or resampling errors.
pub fn decode_dicom_series(
    series: DicomSeriesInfo,
    budget: &DicomReadBudget,
) -> Result<DecodedDicomSeries> {
    reconstruct(
        Cow::Owned(series.metadata),
        budget,
        &CtStackPolicy::default(),
    )
}

/// Reconstruct a scanned scalar series under a caller-chosen policy.
///
/// [`decode_dicom_series`] uses [`CtStackPolicy::default`]: every trajectory
/// is admitted, voxels outside the acquired planes hold the modality's air
/// value and stored padding keeps its calibrated value.
///
/// # Errors
///
/// Returns the errors of [`decode_dicom_series`], rejects a CT stack the
/// policy's [`CtTrajectoryPolicy`] does not admit, and returns
/// [`HounsfieldFillError`] for a Hounsfield fill on a series that is not CT.
pub fn decode_dicom_series_with_policy(
    series: DicomSeriesInfo,
    budget: &DicomReadBudget,
    policy: &CtStackPolicy,
) -> Result<DecodedDicomSeries> {
    reconstruct(Cow::Owned(series.metadata), budget, policy)
}

/// Reconstruct from the exact Part-10 bytes retained by a reusable scan.
///
/// Reconstruction shares the owned decoder and does not copy or modify the
/// scan's encoded buffers. The returned metadata omits the encoded payloads,
/// just as it does in the owned decoder.
///
/// # Errors
///
/// Returns the same decode, budget and geometry errors as the owned decoder.
pub fn decode_dicom_series_borrowed(
    series: &DicomSeriesInfo,
    budget: &DicomReadBudget,
) -> Result<DecodedDicomSeries> {
    decode_dicom_series_borrowed_with_policy(series, budget, &CtStackPolicy::default())
}

/// [`decode_dicom_series_borrowed`] under a caller-chosen policy, as
/// [`decode_dicom_series_with_policy`] applies it to an owned scan.
///
/// # Errors
///
/// Returns the errors of [`decode_dicom_series_with_policy`].
pub fn decode_dicom_series_borrowed_with_policy(
    series: &DicomSeriesInfo,
    budget: &DicomReadBudget,
    policy: &CtStackPolicy,
) -> Result<DecodedDicomSeries> {
    reconstruct(Cow::Borrowed(&series.metadata), budget, policy)
}

fn reconstruct(
    source: Cow<'_, DicomReadMetadata>,
    budget: &DicomReadBudget,
    policy: &CtStackPolicy,
) -> Result<DecodedDicomSeries> {
    let metadata = source.as_ref();
    let slices = &metadata.slices[..];
    let parser_budget = budget.parser();

    slices
        .first()
        .ok_or_else(|| anyhow!("DICOM series is empty"))?;

    if let Some((index, _)) = first_orientation_mismatch(slices) {
        bail!(
            "DICOM series cannot form one volume: inconsistent ImageOrientationPatient \
             at slice index {index}. Select a single orientation stack"
        );
    }

    // Guard against unsupported compressed transfer syntaxes before pixel decode.
    for slice in slices.iter() {
        if let Some(ref ts_uid) = slice.transfer_syntax_uid {
            let ts = TransferSyntaxKind::from_uid(ts_uid);
            if ts.is_compressed() && !ts.is_codec_supported() {
                bail!(
                    "DICOM series: compressed transfer syntax '{}' in slice {:?} is not \
                     supported (not natively decoded and no codec registered); \
                     decompress the series or use a supported transfer syntax",
                    ts_uid,
                    slice.path
                );
            }
        }
    }

    let rows = metadata.dimensions[0];
    let cols = metadata.dimensions[1];
    let depth = metadata.dimensions[2];

    if rows == 0 || cols == 0 || depth == 0 {
        bail!("DICOM series has invalid zero dimensions");
    }

    // Geometry analysis: detect nonuniform or missing slices and resample when required.
    let iop = slices.iter().find_map(|s| s.image_orientation_patient);
    let maybe_normal = iop.and_then(slice_normal_from_iop);

    let mut spacing_report = None;
    let (needs_resample, final_spacing_z, resample_positions) = if let Some(normal) = maybe_normal {
        let proj: Vec<Option<f64>> = slices
            .iter()
            .map(|s| s.image_position_mm().map(|ipp| dot(ipp, normal)))
            .collect();
        let missing_ipp = proj.iter().filter(|p| p.is_none()).count();
        if missing_ipp > 0 {
            tracing::warn!(
                missing_ipp_count = missing_ipp,
                total_slices = slices.len(),
                "DICOM series: {} of {} slices lack ImagePositionPatient; \
                 slice ordering may be incorrect",
                missing_ipp,
                slices.len()
            );
        }
        // Inter-slice spacing requires a pair of positions. A single-frame
        // image keeps its declared spacing; it has no interval to estimate.
        if proj.len() >= 2 && proj.iter().all(|p| p.is_some()) {
            let positions: Vec<f64> = proj
                .into_iter()
                .map(|p| p.expect("all slice positions verified non-None above"))
                .collect();
            let report = analyze_slice_spacing(&positions)?;
            if report.spacing_uniformity == SpacingUniformity::Nonuniform {
                tracing::warn!(
                    max_relative_deviation = report.max_relative_deviation,
                    nominal_spacing_mm = report.nominal_spacing,
                    n_slices = slices.len(),
                    "DICOM series: nonuniform slice spacing detected \
                     (max deviation {:.2}%); resampling to uniform grid \
                     with nominal spacing {:.4} mm",
                    report.max_relative_deviation * 100.0,
                    report.nominal_spacing,
                );
            }
            if report.slice_coverage == SliceCoverage::HasMissingSlices {
                tracing::warn!(
                    missing_between = ?report.missing_between,
                    nominal_spacing_mm = report.nominal_spacing,
                    "DICOM multiframe: {} gap(s) exceed 1.5x nominal spacing \
                     ({:.4} mm), indicating missing frames; \
                     resampling to fill gaps via linear interpolation",
                    report.missing_between.len(),
                    report.nominal_spacing,
                );
            }
            let resample = (
                report.spacing_uniformity == SpacingUniformity::Nonuniform
                    || report.slice_coverage == SliceCoverage::HasMissingSlices,
                report.nominal_spacing,
                Some(positions),
            );
            spacing_report = Some(report);
            resample
        } else {
            (false, metadata.spacing[0].in_unit::<Millimeter>(), None)
        }
    } else {
        (false, metadata.spacing[0].in_unit::<Millimeter>(), None)
    };
    // The CT measurement reuses this spacing analysis of the same planes.
    let ct_stack = CtStackGeometry::measure_with(metadata, spacing_report.as_ref());
    policy.admit(metadata, ct_stack.as_ref())?;
    let modality = metadata.modality.as_deref();
    let fill = policy.fill.value_for(modality)?;
    let padding_fill = policy.padding.value_for(modality)?;

    let plan = tilt::Rectification::plan(metadata);
    let input_frame = dicom_frame_pixel_count(rows, cols)?;
    let [height, width] = plan.as_ref().map_or([rows, cols], |p| p.size);
    let frame_len = dicom_frame_pixel_count(height, width)?;
    let target_depth = if needs_resample {
        reconcile_interpolation_units(
            slices
                .iter()
                .enumerate()
                .map(|(index, slice)| (&slice.value_unit, slice.path.as_path(), index)),
        )?;
        let positions = resample_positions.as_ref().ok_or_else(|| {
            anyhow!("resample positions missing despite resample-required series")
        })?;
        resampled_frame_count(positions, final_spacing_z)
    } else {
        depth
    };
    let volume_len = dicom_volume_pixel_count(frame_len, target_depth)?;
    if slices.len() != depth {
        bail!(
            "DICOM series slice count {} does not match metadata depth {}",
            slices.len(),
            depth
        );
    }
    let source_workspace = decoded_source_workspace_bytes(input_frame, depth)?;
    let resampled_workspace = if needs_resample {
        decoded_frame_set_workspace_bytes(frame_len, target_depth)?
    } else {
        0
    };
    // A direct stack moves the decoded Vec into the result. Counting it
    // again would reject every unpadded series larger than half the budget.
    // Transform paths retain their separate output allocation bound.
    let volume_bytes = if plan.is_some() || needs_resample {
        decoded_buffer_bytes(volume_len)?
    } else {
        0
    };
    let padding_bytes =
        if plan.is_some() || slices.iter().any(|slice| slice.stored_padding.is_some()) {
            // Each decoded frame rounds independently to a whole mask
            // word. The merged mask is live alongside all frame masks.
            StoredPaddingMask::new(frame_len)
                .capacity_bytes()
                .checked_mul(slices.len())
                .context("DICOM padding mask sample count overflow")?
                .checked_add(StoredPaddingMask::new(volume_len).capacity_bytes())
                .context("DICOM padding mask byte count overflow")?
        } else {
            0
        };
    let alignment_bytes = if plan.is_some() {
        let source_len = dicom_volume_pixel_count(input_frame, depth)?;
        let aligned = if needs_resample {
            decoded_frame_set_workspace_bytes(frame_len, depth)?
        } else {
            0
        };
        aligned
            .checked_add(StoredPaddingMask::new(source_len).capacity_bytes())
            .context("CT alignment workspace overflow")?
    } else {
        0
    };
    let peak_workspace = source_workspace
        .checked_add(alignment_bytes)
        .context("CT decoded workspace overflow")?
        .checked_add(resampled_workspace)
        .and_then(|bytes| bytes.checked_add(volume_bytes))
        .and_then(|bytes| bytes.checked_add(padding_bytes))
        .context("DICOM decoded workspace byte count overflow")?;
    budget
        .checked_decoded_bytes(peak_workspace)
        .context("DICOM peak decoded workspace exceeds budget")?;
    let mut decoded = allocate_decoded_buffer(
        dicom_volume_pixel_count(input_frame, depth)?,
        budget,
        "DICOM decoded volume",
    )?;
    let mut source_padding = decode_slices_into(&mut decoded, slices, &parser_budget, input_frame)?;
    // Fill stored padding before rectification and resampling, which copy a
    // real padding sample rather than blend it, so the fill reaches every
    // voxel derived from padding and never an out-of-field voxel.
    if let Some(value) = padding_fill {
        source_padding.fill_marked(&mut decoded, value);
    }
    if let Some(plan) = &plan {
        tracing::warn!(
            height,
            width,
            "Rectifying CT in-plane displacement from image positions"
        );
        (decoded, source_padding) =
            plan.apply(&decoded, &source_padding, [rows, cols], fill, budget)?;
    }
    let mut slice_sources = None;
    let (volume, final_depth, padding) = if needs_resample {
        let positions = resample_positions.as_ref().ok_or_else(|| {
            anyhow!("resample positions missing despite resample-required series")
        })?;
        let mut sources = Vec::with_capacity(target_depth);
        let (volume, padding) = resample_frames_and_padding(
            &decoded,
            frame_len,
            positions,
            final_spacing_z,
            &source_padding,
            |source| sources.push(source),
        )?;
        slice_sources = Some(sources);
        debug_assert_eq!(volume.len(), volume_len);
        (volume, target_depth, padding)
    } else {
        (decoded, depth, source_padding)
    };

    let mut metadata = match source {
        Cow::Borrowed(metadata) => metadata.clone_without_part10_bytes(),
        Cow::Owned(mut metadata) => {
            for slice in &mut metadata.slices {
                slice.part10_bytes = None;
            }
            metadata
        }
    };
    if let Some(plan) = plan {
        metadata.origin = plan.origin.map(Length::from_unit::<Millimeter>);
        if let Some(sources) = &mut slice_sources {
            for source in sources {
                if let crate::SliceSource::Acquired(i) = *source {
                    *source = crate::SliceSource::Rectified(i);
                }
            }
        } else {
            slice_sources = Some((0..depth).map(crate::SliceSource::Rectified).collect());
        }
    }
    metadata.slice_sources = slice_sources;
    metadata.dimensions = [height, width, final_depth];
    metadata.spacing[0] = Length::from_unit::<Millimeter>(final_spacing_z.abs().max(1e-6));

    let shape = [final_depth, height, width];
    let origin = Point::new(metadata.origin_mm());
    let spacing = Spacing::new(metadata.spacing_mm());
    let direction = Direction::from_column_major(metadata.direction);
    Ok(DecodedDicomSeries {
        volume,
        shape,
        origin,
        spacing,
        direction,
        resampled_slice_grid: metadata.slice_sources.is_some(),
        metadata,
        padding,
        ct_stack,
    })
}

/// Each native integer frame decodes directly into its disjoint output
/// interval [z * frame_len, (z + 1) * frame_len). Codecs returning owned
/// pixels validate the length before copying into that same interval.
fn decode_slices_into(
    destination: &mut [f32],
    slices: &[DicomSliceMetadata],
    parser_budget: &ParseBudget,
    frame_len: usize,
) -> Result<StoredPaddingMask> {
    let decode = |z: usize, dest: &mut [f32]| {
        let slice = &slices[z];
        read_slice_pixels(slice, parser_budget, dest)
            .with_context(|| format!("failed to decode DICOM slice {:?}", slice.path))
    };
    let frame_masks = crate::format::dicom::series::decode_planes(destination, frame_len, decode);
    let mut padding = StoredPaddingMask::new(destination.len());
    for (z, mask) in frame_masks.into_iter().enumerate() {
        let offset = z
            .checked_mul(frame_len)
            .context("DICOM padding mask frame offset overflow")?;
        padding
            .or_from(&mask?, offset)
            .context("DICOM padding mask merge failed")?;
    }
    Ok(padding)
}

fn dicom_frame_pixel_count(rows: usize, cols: usize) -> Result<usize> {
    rows.checked_mul(cols)
        .ok_or_else(|| anyhow!("DICOM frame pixel count overflow: rows={rows}, cols={cols}"))
}

fn dicom_volume_pixel_count(frame_len: usize, depth: usize) -> Result<usize> {
    frame_len.checked_mul(depth).ok_or_else(|| {
        anyhow!("DICOM volume pixel count overflow: frame_len={frame_len}, depth={depth}")
    })
}

fn decoded_source_workspace_bytes(frame_len: usize, frame_count: usize) -> Result<usize> {
    let pixel_bytes = decoded_buffer_bytes(
        frame_len
            .checked_mul(frame_count)
            .context("DICOM decoded frame count overflow")?,
    )?;
    let frame_handles = frame_count
        .checked_mul(std::mem::size_of::<&mut [f32]>())
        .context("DICOM decoded frame handle count overflow")?;
    let result_handles = frame_count
        .checked_mul(std::mem::size_of::<Result<StoredPaddingMask>>())
        .context("DICOM decoded result handle count overflow")?;
    pixel_bytes
        .checked_add(frame_handles)
        .and_then(|bytes| bytes.checked_add(result_handles))
        .context("DICOM decoded source workspace byte count overflow")
}

fn decoded_frame_set_workspace_bytes(frame_len: usize, frame_count: usize) -> Result<usize> {
    let pixel_bytes = decoded_buffer_bytes(
        frame_len
            .checked_mul(frame_count)
            .context("DICOM resampled frame count overflow")?,
    )?;
    let provenance_bytes = frame_count
        .checked_mul(std::mem::size_of::<crate::SliceSource>())
        .context("DICOM resampled provenance size overflow")?;
    pixel_bytes
        .checked_add(provenance_bytes)
        .context("DICOM resampled workspace byte count overflow")
}

fn decoded_buffer_bytes(elements: usize) -> Result<usize> {
    elements
        .checked_mul(std::mem::size_of::<f32>())
        .context("DICOM decoded buffer byte count overflow")
}

pub(super) fn allocate_decoded_buffer(
    elements: usize,
    budget: &DicomReadBudget,
    what: &'static str,
) -> Result<Vec<f32>> {
    let bytes = decoded_buffer_bytes(elements)?;
    budget.checked_decoded_bytes(bytes)?;
    let mut buffer = Vec::new();
    buffer.try_reserve_exact(elements).map_err(|_| {
        anyhow!("DICOM decoded buffer allocation for {what} requires {bytes} bytes")
    })?;
    buffer.resize(elements, 0.0);
    Ok(buffer)
}
