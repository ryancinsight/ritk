//! Native axial comparisons on grids with measured frame positions.
//! Scanner rounding can move an individual origin relative to a stack's
//! median pitch. Never relax the plane coincidence threshold to absorb it.

use super::{FusionError, LoadedVolume};
use crate::geometry::{affine::AffineTransform, length_mm};
use crate::AcquiredPlanes;

fn enhanced(v: &LoadedVolume) -> bool {
    v.metadata
        .as_deref()
        .is_some_and(|m| m.enhanced_pet_selection.is_some())
}

pub(super) fn measured(a: &LoadedVolume, b: &LoadedVolume) -> bool {
    enhanced(a) || enhanced(b)
}

fn position(
    volume: &LoadedVolume,
    grid: &AffineTransform,
    depth: usize,
) -> Result<[f64; 3], FusionError> {
    let meta = volume
        .metadata
        .as_deref()
        .ok_or(FusionError::MissingPatientGeometry)?;
    if let Some(pet) = &meta.enhanced_pet_selection {
        return pet
            .selected_frame_origin(depth)
            .ok_or(FusionError::MissingPatientGeometry);
    }
    if volume.acquired_planes == AcquiredPlanes::SourceInstances {
        return meta
            .slices
            .get(depth)
            .and_then(|s| s.image_position_patient)
            .map(|point| point.map(length_mm))
            .ok_or(FusionError::MissingPatientGeometry);
    }
    // Corrected CT, mosaics and resampled planes use the reconstructed
    // affine. Their original instance positions are not this image's grid.
    Ok(grid.voxel_to_patient([depth as f64, 0., 0.]))
}

/// Evaluate the selected plane at local depth zero. Patient coordinates
/// retain the exact source IPP without subtracting and re-adding k * pitch.
pub(super) fn local(
    volume: &LoadedVolume,
    grid: &AffineTransform,
    depth: usize,
    name: &'static str,
) -> Result<AffineTransform, FusionError> {
    AffineTransform::from_parts(
        position(volume, grid, depth)?,
        volume.direction,
        volume.spacing,
    )
    .map_err(|source| FusionError::InvalidGeometry {
        volume: name,
        source,
    })
}

#[cfg(not(target_arch = "wasm32"))]
/// Reader order is increasing along the depth axis. The nearest plane is
/// one of the two neighbours around the lower bound of the centre depth.
/// A tie selects the upper index as in the uniform-grid lookup. The caller
/// still checks parallelism, identity, centre and corner coincidence.
pub(crate) fn comparison_slice(
    primary: &LoadedVolume,
    axis: usize,
    slice: usize,
    secondary: &LoadedVolume,
) -> Result<usize, FusionError> {
    use super::{
        secondary_slice_for_primary, slice_center_voxel, validate_selection, validate_volume,
    };
    // An unresampled multiframe partner such as an indexed MR has no
    // retained per-plane origins. Its nominal pitch is insufficient.
    if measured(primary, secondary)
        && [primary, secondary]
            .into_iter()
            .any(|v| v.acquired_planes == AcquiredPlanes::ObjectFrames && !enhanced(v))
    {
        return Err(FusionError::MissingPatientGeometry);
    }
    if axis != 0 || !measured(primary, secondary) {
        return secondary_slice_for_primary(primary, axis, slice, secondary, axis);
    }
    let a = validate_volume(primary, "primary")?;
    let b = validate_volume(secondary, "secondary")?;
    validate_selection(primary, "primary", 0, slice)?;
    let centre = slice_center_voxel(0, 0, primary.shape);
    let patient = local(primary, &a, slice, "primary")?.voxel_to_patient(centre);
    let depth = b.patient_to_voxel(patient)[0];
    let distance = |i| -> Result<f64, FusionError> {
        let value = b.patient_to_voxel(position(secondary, &b, i)?)[0] - depth;
        value
            .is_finite()
            .then_some(value)
            .ok_or(FusionError::PlaneMismatch)
    };
    let len = secondary.shape[0];
    let (mut lo, mut hi) = (0, len);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if distance(mid)? < 0. {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if lo > 0 && (lo == len || distance(lo - 1)?.abs() < distance(lo)?.abs()) {
        lo -= 1;
    }
    Ok(lo)
}
