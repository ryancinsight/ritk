//! Preserve spatial provenance and exact source transforms in viewer volumes.

use super::{
    admission, loaded_volume_from_color_flat, loaded_volume_from_scalar_data, volume_metadata,
};
use crate::{AcquiredPlanes, LoadedVolume};
use anyhow::{Context, Result};
use ritk_io::{load_color_multiframe_flat_from_bytes_with_budget, DicomReadBudget};
use std::borrow::Cow;
use std::sync::Arc;

/// Present one admitted scalar or RGB multi-frame object.
///
/// This path is deliberately selected before the ordinary series loader, whose
/// per-slice decoder requests frame zero by contract. It preserves every
/// spatial frame and adopts the multi-frame reader's geometry and rescale
/// decisions into the viewer's format-erased volume carrier.
pub(super) fn present(
    series: Cow<'_, ritk_io::ScannedDicomSeries>,
    member: admission::MultiFrame,
    budget: &DicomReadBudget,
) -> Result<LoadedVolume> {
    let [slice] = series.metadata.slices.as_slice() else {
        anyhow::bail!("DICOM multi-frame loading requires exactly one object");
    };
    let (flat, info_samples) = match member {
        admission::MultiFrame::Scalar(volume) => *volume,
        admission::MultiFrame::Color(owned) => {
            let bytes = slice
                .part10_bytes
                .as_deref()
                .or(owned.as_deref())
                .context("missing validated multi-frame source")?;
            let color =
                load_color_multiframe_flat_from_bytes_with_budget(&slice.path, bytes, budget)
                    .context("failed to load DICOM RGB multi-frame object")?;
            let mut metadata = volume_metadata(series);
            metadata.dimensions = [color.shape[1], color.shape[2], color.shape[0]];
            metadata.spacing = color.spacing.to_array().map(
                aequitas::systems::si::quantities::Length::from_unit::<
                    aequitas::systems::si::units::Millimeter,
                >,
            );
            metadata.origin = color.origin.to_array().map(
                aequitas::systems::si::quantities::Length::from_unit::<
                    aequitas::systems::si::units::Millimeter,
                >,
            );
            metadata.direction = color.direction.to_column_major();
            return Ok(loaded_volume_from_color_flat(
                color.data,
                color.shape,
                metadata,
                None,
            ));
        }
    };

    let mut metadata = volume_metadata(series);
    // Resampled frames have no one-to-one source frame; acquired frames
    // share the object's top-level attributes (PS3.3 C.11.2 for VOI).
    let acquired_planes = if flat.slice_provenance.is_some() {
        AcquiredPlanes::Unqualified
    } else {
        AcquiredPlanes::ObjectFrames
    };
    if flat.slice_provenance.is_some() {
        for slice in &mut metadata.slices {
            slice.exact_pixels = None;
        }
    } else if let Some(raw) = metadata
        .slices
        .first_mut()
        .and_then(|s| s.exact_pixels.as_mut())
    {
        raw.set_frame_rescale(
            info_samples
                .per_frame
                .iter()
                .map(|frame| {
                    [
                        frame.rescale_slope.unwrap_or(info_samples.rescale_slope),
                        frame
                            .rescale_intercept
                            .unwrap_or(info_samples.rescale_intercept),
                    ]
                })
                .collect(),
        );
    }
    metadata.slice_sources = flat.rectified_sources;
    metadata.enhanced_pet_suv = flat.suv_bw;
    metadata.dimensions = [flat.shape[1], flat.shape[2], flat.shape[0]];
    metadata.spacing = flat.spacing.to_array().map(
        aequitas::systems::si::quantities::Length::from_unit::<
            aequitas::systems::si::units::Millimeter,
        >,
    );
    metadata.origin = flat.origin.to_array().map(
        aequitas::systems::si::quantities::Length::from_unit::<
            aequitas::systems::si::units::Millimeter,
        >,
    );
    let direction = flat.direction.to_row_major();
    metadata.direction = flat.direction.to_column_major();
    let mut volume = loaded_volume_from_scalar_data(
        Arc::new(flat.data),
        flat.shape,
        metadata.spacing_mm(),
        metadata.origin_mm(),
        direction,
        metadata,
        acquired_planes,
    )?;
    volume.padding = flat.padding.into_shared();
    Ok(volume)
}
