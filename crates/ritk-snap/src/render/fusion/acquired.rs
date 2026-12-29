//! Native axial comparisons on grids with measured frame positions.
//! Scanner rounding can move an individual origin relative to a stack's
//! median pitch. Never relax the plane coincidence threshold to absorb it.

use super::{FusionError, LoadedVolume};
use crate::geometry::affine::AffineTransform;
use crate::AcquiredPlanes;
use aequitas::systems::si::{quantities::Length, units::Millimeter};
use ritk_io::{DicomSliceMetadata, DicomTag};

fn enhanced(v: &LoadedVolume) -> bool {
    v.metadata
        .as_deref()
        .is_some_and(|m| m.enhanced_pet_selection.is_some())
}

pub(super) fn measured(a: &LoadedVolume, b: &LoadedVolume) -> bool {
    enhanced(a) || enhanced(b)
}

/// Use the validated Decimal String in mm. A round trip through metres
/// can change which side of a half-pixel boundary a sample falls on.
/// The preserved position must reproduce the reader's typed position.
fn classic_origin(slice: &DicomSliceMetadata) -> Option<[f64; 3]> {
    let field = slice.preservation.object.get(DicomTag::new(0x20, 0x32))?;
    let mut fields = field.value.as_text()?.split('\\');
    let mut xyz = [0.; 3];
    for coordinate in &mut xyz {
        *coordinate = fields.next()?.trim().parse().ok()?;
    }
    (fields.next().is_none()
        && xyz.into_iter().all(f64::is_finite)
        && xyz.map(Length::from_unit::<Millimeter>) == slice.image_position_patient?)
        .then_some(xyz)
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
            .and_then(classic_origin)
            .ok_or(FusionError::MissingPatientGeometry);
    }
    // Corrected CT, mosaics and resampled planes use the reconstructed
    // affine. Their original instance positions are not this image's grid.
    Ok(grid.voxel_to_patient([depth as f64, 0., 0.]))
}

/// Evaluate B⁻¹((oₐ − oᵦ) + A v) at local depth zero. Subtract
/// measured positions before adding pixel offsets so a common translation
/// does not perturb a representable half-pixel tie.
pub(super) fn relative(
    (primary, a, i): (&LoadedVolume, &AffineTransform, usize),
    (secondary, b, j): (&LoadedVolume, &AffineTransform, usize),
) -> Result<(AffineTransform, AffineTransform), FusionError> {
    let left = position(primary, a, i)?;
    let right = position(secondary, b, j)?;
    let delta = std::array::from_fn(|k| left[k] - right[k]);
    let local = |grid: &AffineTransform, origin, volume| {
        grid.with_origin(origin)
            .map_err(|source| FusionError::InvalidGeometry { volume, source })
    };
    Ok((local(a, delta, "primary")?, local(b, [0.; 3], "secondary")?))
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
    let distance = |i| -> Result<f64, FusionError> {
        let (left, right) = relative((primary, &a, slice), (secondary, &b, i))?;
        let value = -right.patient_to_voxel(left.voxel_to_patient(centre))[0];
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
