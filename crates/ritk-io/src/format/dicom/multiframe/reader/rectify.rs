//! Enhanced CT in-plane rectification, split from [`super::volume`] (#1570).

use super::super::types::MultiFrameInfo;
use crate::format::dicom::reader::{DicomReadBudget, Plane, Rectification};
use aequitas::systems::si::{quantities::Length, units::Millimeter};
use anyhow::{Context, Result};
use ritk_codecs::pixel_layout::StoredPaddingMask;

/// Resample every frame of an Enhanced CT stack whose per-frame origins leave
/// the slice normal (gantry tilt or shear) onto one orthogonal grid, exactly
/// as the classic CT path does.
///
/// Voxels outside every acquired frame and voxels blended from stored padding
/// are marked in `padding` and take `fill`. Returns whether the stack was
/// rectified; `info` then describes the rectified grid.
pub(super) fn rectify_enhanced_ct(
    planes: impl Iterator<Item = Option<Plane>> + Clone,
    info: &mut MultiFrameInfo,
    frames: usize,
    floats: &mut Vec<f32>,
    padding: &mut StoredPaddingMask,
    fill: f32,
    budget: &DicomReadBudget,
) -> Result<bool> {
    let Some(plan) = Rectification::from_planes([info.rows, info.cols], planes) else {
        return Ok(false);
    };
    let [h, w] = plan.size;
    let count = h
        .checked_mul(w)
        .and_then(|n| n.checked_mul(frames))
        .context("Enhanced CT alignment overflow")?;
    let bytes = count
        .checked_mul(size_of::<f32>())
        .and_then(|n| n.checked_add(size_of_val(floats.as_slice())))
        .and_then(|n| n.checked_add(StoredPaddingMask::new(count).capacity_bytes()))
        .context("Enhanced CT workspace overflow")?;
    budget.checked_decoded_bytes(bytes)?;
    (*floats, *padding) = plan.apply(floats, padding, [info.rows, info.cols], fill, budget)?;
    info.rows = h;
    info.cols = w;
    info.image_position = Some(plan.origin.map(Length::from_unit::<Millimeter>));
    tracing::warn!("Rectified Enhanced CT using per-frame image positions");
    Ok(true)
}
