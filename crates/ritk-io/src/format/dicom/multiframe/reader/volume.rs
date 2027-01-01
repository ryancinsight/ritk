//! Multi-frame pixel reconstruction, spatial qualification and output budgeting.

use crate::format::dicom::reader::Plane;
use crate::CtStackPolicy;
use aequitas::systems::si::{quantities::Length, units::Millimeter};
use anyhow::{bail, Context, Result};
use ritk_codecs::pixel_layout::StoredPaddingMask;
use ritk_dicom::dataset::DicomFile;

use ritk_spatial::{Direction, Point, Spacing};
use std::path::Path;

use super::super::enhanced_pet::BodyWeightSuvVolume;
use super::super::temporal::{
    legacy_us_spatial_identity, reject_non_spatial_frame_axes, reject_temporal_organization,
};
pub use super::carriers::MultiFrameVolume;
use super::frame_source::{FrameAddress, FrameSource};
use crate::format::dicom::reader::geometry::{
    resample_frames_and_padding, SliceCoverage, SliceProvenance, SpacingUniformity,
};
use crate::format::dicom::reader::DicomReadBudget;
use crate::format::dicom::value_units::reconcile_interpolation_units;

pub(crate) fn load_multiframe_flat_from_object(
    path: &Path,
    obj: &DicomFile,
    budget: &DicomReadBudget,
    policy: &CtStackPolicy,
) -> Result<MultiFrameVolume> {
    Ok(load_with_source_info(path, obj, budget, policy)?.0)
}

pub(crate) fn load_with_source_info(
    path: &Path,
    obj: &DicomFile,
    budget: &DicomReadBudget,
    policy: &CtStackPolicy,
) -> Result<(MultiFrameVolume, Option<super::super::MultiFrameInfo>)> {
    let legacy_us = legacy_us_spatial_identity(path, obj)?;
    if super::super::pet_dimensions::is_enhanced_pet(&obj.meta().media_storage_sop_class_uid) {
        return super::pet::decode_single_spatial_pet(path, obj, budget, policy).map(|v| (v, None));
    }
    reject_temporal_organization(path, obj)?;
    let instance = FrameSource::read(path, obj, budget)?;
    reject_non_spatial_frame_axes(path, obj, instance.info.n_frames, legacy_us)?;
    let order = ascending_frame_order(&instance);
    let sources = std::slice::from_ref(&instance);
    let volume = decode_spatial_frames(sources, budget, order.as_deref(), policy)?;
    let mut info = instance.info;
    info.per_frame = instance.geometry;
    Ok((volume, Some(info)))
}

/// Frame addresses sorted by position along the slice normal, or `None` when
/// the frames are already in non-decreasing order or lack the geometry to
/// order them.
///
/// The spacing analysis requires ascending positions (as the classic series
/// reader guarantees by sorting); Enhanced objects are often stored
/// head→feet, which otherwise produced a silent 1 mm spacing and a mirrored
/// stack (#1200). The sort is stable, so equal positions keep file order.
pub(in super::super) fn ascending_frame_order(
    instance: &FrameSource<'_>,
) -> Option<Vec<FrameAddress>> {
    use super::super::geometry::project_position;

    let frames = instance.info.n_frames;
    if frames < 2 || instance.geometry.len() < frames {
        return None;
    }
    let normal = instance.geometry[..frames]
        .iter()
        .find_map(|frame| frame.image_orientation)
        .or(instance.info.image_orientation)
        .and_then(crate::format::dicom::reader::slice_normal_from_iop)?;
    let positions = instance.geometry[..frames]
        .iter()
        .map(|frame| {
            let position = project_position(frame.image_position?, normal).in_unit::<Millimeter>();
            position.is_finite().then_some(position)
        })
        .collect::<Option<Vec<f64>>>()?;
    if positions.windows(2).all(|pair| pair[0] <= pair[1]) {
        return None;
    }
    let mut order: Vec<usize> = (0..frames).collect();
    order.sort_by(|&a, &b| positions[a].total_cmp(&positions[b]));
    Some(
        order
            .into_iter()
            .map(|local| FrameAddress { source: 0, local })
            .collect(),
    )
}

pub(super) fn decode_spatial_frames(
    sources: &[FrameSource<'_>],
    budget: &DicomReadBudget,
    selected: Option<&[FrameAddress]>,
    policy: &CtStackPolicy,
) -> Result<MultiFrameVolume> {
    let actual_n = selected.map_or(sources[0].info.n_frames, <[FrameAddress]>::len);
    if actual_n == 0 {
        bail!("DICOM multiframe: selection has no pixel frames");
    }
    let address = |position| {
        selected.map_or(
            FrameAddress {
                source: 0,
                local: position,
            },
            |frames| frames[position],
        )
    };
    let first = address(0);
    let first_source = &sources[first.source];
    let path = first_source.path;
    let mut info = first_source.info.clone();
    if let Some(first) = first_source.geometry.get(first.local) {
        info.image_position = first.image_position.or(info.image_position);
        info.image_orientation = first.image_orientation.or(info.image_orientation);
        info.pixel_spacing = first.pixel_spacing.or(info.pixel_spacing);
        info.frame_thickness = first.slice_thickness.or(info.frame_thickness);
    }

    let frame_pixels = info
        .rows
        .checked_mul(info.cols)
        .context("DICOM multiframe frame pixel count overflows usize")?;
    let decoded_elements = actual_n
        .checked_mul(frame_pixels)
        .context("DICOM multiframe decoded element count overflows usize")?;
    let quantitative = info.bits_allocated == 16
        && super::super::pet_dimensions::is_enhanced_pet(
            &first_source.obj.meta().media_storage_sop_class_uid,
        );
    // Preflight all coexisting output carriers before reserving samples.
    budget
        .checked_decoded_bytes(output_bytes(decoded_elements, quantitative)?)
        .context("DICOM multiframe decoded volume exceeds budget")?;
    let mut padding = StoredPaddingMask::new(decoded_elements);
    let mut floats = FrameSource::display_buffer(sources, decoded_elements)?;
    let mut suv = quantitative.then(Vec::new);
    let selected_frames = || (0..actual_n).map(address);
    for frame in selected_frames() {
        anyhow::ensure!(
            !ritk_dicom::FileReadCancel::is_cancelled(),
            "DICOM decode cancelled"
        );
        sources[frame.source].append_frame(
            frame.local,
            frame_pixels,
            decoded_elements,
            &mut floats,
            &mut padding,
            suv.as_mut(),
        )?;
    }
    let mut suv = suv.filter(|values| !values.is_empty());
    let fill =
        super::rectify::fill_padding(policy, info.modality.as_deref(), &padding, &mut floats)?;

    // Per-frame geometry analysis: derive z-spacing from actual frame positions
    // rather than the global SliceThickness tag, which may be absent or inaccurate
    // for Enhanced CT/MR/PET with varying slice distances.
    //
    // When per_frame is populated (Enhanced MF), each PerFrameInfo may carry
    // image_position. Compute per-adjacent-pair distances projected onto the
    // shared slice normal NÌ‚ = normalize(row × col). Use the median as nominal
    // spacing; warn and resample when nonuniform or missing frames are detected.
    use super::super::geometry::{millimetres, project_position, DEFAULT_SPACING};

    let fallback_depth = info.frame_thickness.unwrap_or(DEFAULT_SPACING);
    let mut slice_provenance = None;
    let mut rectified_sources = None;
    let (final_floats, final_n, spacing_z) = 'geometry: {
        if actual_n < 2 || sources.iter().all(|source| source.geometry.is_empty()) {
            // Fewer than 2 per-frame positions: cannot derive inter-frame spacing.
            break 'geometry (floats, actual_n, fallback_depth);
        }

        // Resolve IOP: per-frame override first, then global.
        let iop = selected_frames()
            .filter_map(|frame| sources[frame.source].geometry.get(frame.local))
            .find_map(|pf| pf.image_orientation)
            .or(info.image_orientation);

        let Some(normal) = iop.and_then(crate::format::dicom::reader::slice_normal_from_iop) else {
            break 'geometry (floats, actual_n, fallback_depth);
        };

        let proj: Vec<Option<f64>> = selected_frames()
            .map(|frame| {
                sources[frame.source]
                    .geometry
                    .get(frame.local)
                    .and_then(|pf| pf.image_position)
                    .map(|p| project_position(p, normal).in_unit::<Millimeter>())
            })
            .collect();

        if proj.iter().any(|p| p.is_none()) {
            // Not all frames have positions; fall back to global thickness.
            break 'geometry (floats, actual_n, fallback_depth);
        }

        let src_positions: Vec<f64> = proj
            .into_iter()
            .map(|p| p.expect("all frame positions verified non-None above"))
            .collect();
        let report = crate::format::dicom::reader::analyze_slice_spacing(&src_positions)?;

        if info.modality.as_deref() == Some("CT")
            && super::rectify::rectify_enhanced_ct(
                selected_frames().map(|frame| {
                    let source = &sources[frame.source];
                    let pf = source.geometry.get(frame.local)?;
                    Some(Plane {
                        position: millimetres(pf.image_position?),
                        orientation: pf.image_orientation.or(source.info.image_orientation)?,
                        spacing: millimetres(pf.pixel_spacing.or(source.info.pixel_spacing)?),
                    })
                }),
                &mut info,
                actual_n,
                &mut floats,
                &mut padding,
                fill,
                budget,
            )?
        {
            rectified_sources = Some(
                (0..actual_n)
                    .map(crate::SliceSource::Rectified)
                    .collect::<Vec<_>>(),
            );
            slice_provenance = Some(vec![SliceProvenance::Rectified; actual_n]);
        }

        if report.spacing_uniformity == SpacingUniformity::Nonuniform {
            tracing::warn!(
                max_relative_deviation = report.max_relative_deviation,
                nominal_spacing_mm = report.nominal_spacing,
                n_frames = actual_n,
                path = ?path,
                "DICOM multiframe: nonuniform inter-frame spacing detected \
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
                path = ?path,
                "DICOM multiframe: {} gap(s) exceed 1.5× nominal spacing \
                 ({:.4} mm), indicating missing frames; \
                 resampling to fill gaps via linear interpolation",
                report.missing_between.len(),
                report.nominal_spacing,
            );
        }

        if report.spacing_uniformity == SpacingUniformity::Nonuniform
            || report.slice_coverage == SliceCoverage::HasMissingSlices
        {
            reconcile_interpolation_units(selected_frames().map(|frame| {
                let source = &sources[frame.source];
                let unit = source
                    .geometry
                    .get(frame.local)
                    .and_then(|info| info.value_unit.as_ref())
                    .unwrap_or(&source.info.value_unit);
                (unit, source.path, frame.local)
            }))?;
            let frame_pixels = info.rows * info.cols;
            // `floats` is already exactly `actual_n` contiguous frames (each
            // extend validated to `frame_pixels` above), so it is the flat
            // source buffer directly -- no jagged intermediate.
            let new_n = crate::format::dicom::reader::resampled_frame_count(
                &src_positions,
                report.nominal_spacing,
            );
            let samples = new_n
                .checked_mul(frame_pixels)
                .context("DICOM multiframe resampled count overflows usize")?;
            let payload = output_bytes(samples, quantitative)?;
            let resampled_bytes = new_n
                .checked_mul(size_of::<SliceProvenance>())
                .and_then(|records| records.checked_add(payload))
                .context("DICOM multiframe resampling byte count overflows usize")?;
            budget
                .checked_decoded_bytes(resampled_bytes)
                .context("DICOM multiframe resampled volume exceeds budget")?;
            let mut provenance = Vec::with_capacity(new_n);
            if let Some(records) = rectified_sources.as_mut() {
                let peak = resampled_bytes
                    .checked_add(size_of_val(floats.as_slice()))
                    .and_then(|n| n.checked_add(padding.capacity_bytes()))
                    .and_then(|n| {
                        n.checked_add(new_n.checked_mul(size_of::<crate::SliceSource>())?)
                    })
                    .context("CT resampled workspace overflow")?;
                budget.checked_decoded_bytes(peak)?;
                records.clear();
            }
            let (new_floats, new_padding) = resample_frames_and_padding(
                &floats,
                frame_pixels,
                &src_positions,
                report.nominal_spacing,
                &padding,
                |mut source| {
                    if let Some(records) = rectified_sources.as_mut() {
                        if let crate::SliceSource::Acquired(i) = source {
                            source = crate::SliceSource::Rectified(i);
                        }
                        records.push(source);
                    }
                    provenance.push(source.provenance());
                },
            )?;
            padding = new_padding;
            slice_provenance = Some(provenance);
            if let Some(samples) = suv.take() {
                suv = Some(crate::format::dicom::reader::resample_frames_linear(
                    &samples,
                    frame_pixels,
                    &src_positions,
                    report.nominal_spacing,
                ));
            }
            (
                new_floats,
                new_n,
                Length::from_unit::<Millimeter>(report.nominal_spacing),
            )
        } else {
            (
                floats,
                actual_n,
                Length::from_unit::<Millimeter>(report.nominal_spacing),
            )
        }
    };

    let [row, column] = info.pixel_spacing.unwrap_or([DEFAULT_SPACING; 2]);
    let spacing = Spacing::try_new(millimetres([spacing_z, row, column]))?;
    let origin = millimetres(info.image_position.unwrap_or([Length::from_base(0.0); 3]));

    let direction = if let Some(iop) = info.image_orientation {
        let (rx, ry, rz) = (iop[0], iop[1], iop[2]);
        let (cx, cy, cz) = (iop[3], iop[4], iop[5]);
        let nx = ry * cz - rz * cy;
        let ny = rz * cx - rx * cz;
        let nz = rx * cy - ry * cx;
        let n = crate::format::dicom::reader::normalize([nx, ny, nz]).unwrap_or([0.0, 0.0, 1.0]);
        let col_data: [f64; 9] = [n[0], n[1], n[2], cx, cy, cz, rx, ry, rz];
        Direction::from_column_major(col_data)
    } else {
        Direction::identity()
    };

    Ok(MultiFrameVolume {
        data: final_floats,
        padding,
        rectified_sources,
        suv_bw: suv.and_then(BodyWeightSuvVolume::new),
        slice_provenance,
        shape: [final_n, info.rows, info.cols],
        origin: Point::new(origin),
        spacing,
        direction,
    })
}

/// Each spatial output stores a modality value, an optional quantitative
/// value and at most one packed padding bit per sample, rounded to words.
fn output_bytes(samples: usize, quantitative: bool) -> Result<usize> {
    samples
        .checked_mul(size_of::<f32>() * (1 + usize::from(quantitative)))
        .and_then(|bytes| bytes.checked_add(StoredPaddingMask::new(samples).capacity_bytes()))
        .context("DICOM multiframe decoded byte count overflows usize")
}
