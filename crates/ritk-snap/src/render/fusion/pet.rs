//! PET overlay on native scalar slices, including non-coincident PET planes.

use super::{
    validate_selection, validate_volume, voxel_for_slice, DisplayValueTransform, FusionError,
    GrayscalePresentation, LoadedVolume, NamedColorMap, WindowLevel,
};

mod depth;

fn reference<'a>(
    volume: &'a LoadedVolume,
    secondary: Option<&crate::geometry::affine::AffineTransform>,
) -> Result<(&'a str, &'a str), FusionError> {
    let meta = volume
        .metadata
        .as_deref()
        .ok_or(FusionError::MissingFrameOfReference)?;
    let reference = meta
        .common_spatial_reference()
        .ok_or(FusionError::MissingFrameOfReference)?;
    // Enhanced PET's active volume carries the reconstructed per-frame grid.
    // A classic stack must qualify both in-plane spacing and depth from source.
    if meta.enhanced_pet_selection.is_none()
        && !matches!(volume.measurement_spacing(), Some((_, Some(_))))
        && secondary
            .and_then(|grid| depth::reconstructed(volume, grid))
            .is_none()
    {
        return Err(FusionError::MissingPatientGeometry);
    }
    Ok(reference)
}

/// A matching physical frame does not override contradictory patient keys.
fn check_references(
    primary: &LoadedVolume,
    pet: &LoadedVolume,
    target: &crate::geometry::affine::AffineTransform,
) -> Result<(), FusionError> {
    if reference(primary, None)? != reference(pet, Some(target))? {
        return Err(FusionError::IncompatibleFrameOfReference);
    }
    super::identity::check_patient_pair(primary, pet)
        .map_err(|_| FusionError::IncompatibleFrameOfReference)
}

/// Blend a hot PET map into an opaque, native-size, row-major RGBA primary
/// slice before viewport rotation or scaling. The window is in SUVbw when
/// available, otherwise in modality units. Out-of-field, padded, nonfinite
/// and zero-intensity map samples leave the primary pixel unchanged.
///
/// # Errors
/// Rejects incompatible or unqualified DICOM grids, invalid volume layouts,
/// slice selection, blend weight, presentation or destination length.
pub fn overlay_pet_slice(
    image: &mut [u8],
    primary: &LoadedVolume,
    axis: usize,
    slice: usize,
    pet: &LoadedVolume,
    wl: WindowLevel,
    alpha: f32,
) -> Result<(), FusionError> {
    if !alpha.is_finite() {
        return Err(FusionError::InvalidBlendWeight);
    }
    let source = validate_volume(primary, "primary")?;
    let target = validate_volume(pet, "PET")?;
    validate_selection(primary, "primary", axis, slice)?;
    check_references(primary, pet, &target)?;
    let [d, r, c] = primary.shape;
    let [width, height] = match axis {
        0 => [c, r],
        1 => [c, d],
        _ => [r, d],
    };
    if (width * height).checked_mul(4) != Some(image.len()) {
        return Err(FusionError::InvalidOverlaySize);
    }
    let presentation = GrayscalePresentation::for_volume(pet).map_err(|source| {
        FusionError::InvalidPresentation {
            volume: "PET",
            source,
        }
    })?;
    let alpha = alpha.clamp(0., 1.);
    if alpha == 0. {
        return Ok(());
    }
    let colors = crate::render::palette(NamedColorMap::Hot);
    let transform = DisplayValueTransform::for_volume(pet);
    // Classic activity calibration is linear. Scale the interpolated value
    // once. Enhanced PET can carry distinct calibration per source frame.
    let scale = transform
        .classic
        .and_then(|classic| classic.suvbw(1.))
        .unwrap_or(1.);
    let map = |row, col| {
        target.patient_to_voxel(source.voxel_to_patient(voxel_for_slice(axis, slice, row, col)))
    };
    let origin = map(0, 0);
    let right = map(0, 1);
    let down = map(1, 0);
    let dx: [f64; 3] = std::array::from_fn(|i| right[i] - origin[i]);
    let dy: [f64; 3] = std::array::from_fn(|i| down[i] - origin[i]);
    for (row, line) in image.chunks_exact_mut(width * 4).enumerate() {
        let start: [f64; 3] = std::array::from_fn(|i| origin[i] + row as f64 * dy[i]);
        for (col, pixel) in line.chunks_exact_mut(4).enumerate() {
            let coordinate = std::array::from_fn(|i| start[i] + col as f64 * dx[i]);
            let Some(value) = sample(pet, coordinate, transform.enhanced) else {
                continue;
            };
            let value = if transform.enhanced {
                value
            } else {
                value * scale
            };
            if !value.is_finite() {
                continue;
            }
            let intensity = presentation.apply(wl, value);
            if intensity == 0 {
                continue;
            }
            let color = colors[usize::from(intensity)];
            for channel in 0..3 {
                let old = f32::from(pixel[channel]);
                pixel[channel] = (old + alpha * (f32::from(color[channel]) - old)).round() as u8;
            }
        }
    }
    Ok(())
}

// Never fetch zero-weight neighbours. A padded voxel adjacent to an exact
// sample must not mask it, and singleton axes have no upper neighbour.
#[inline]
fn lerp(t: f64, sample: impl Fn(usize) -> Option<f64>) -> Option<f64> {
    let a = sample(0)?;
    if t == 0. {
        return Some(a);
    }
    Some(a + t * (sample(1)? - a))
}

#[inline]
fn sample(pet: &LoadedVolume, mut point: [f64; 3], enhanced: bool) -> Option<f64> {
    for (x, n) in point.iter_mut().zip(pet.shape) {
        let end = (n - 1) as f64;
        // The field extends half a voxel past the outer centres. Small CT/PET
        // origin offsets otherwise discard an entire plane. Clamp within the
        // footprint only, excluding ties exactly on the outer faces.
        if !x.is_finite() || *x <= -0.5 || *x >= end + 0.5 {
            return None;
        }
        *x = x.clamp(0., end);
    }
    let [z, y, x] = point.map(|v| v as usize);
    let [tz, ty, tx] = point.map(f64::fract);
    let [_, rows, cols] = pet.shape;
    lerp(tz, |dz| {
        lerp(ty, |dy| {
            lerp(tx, |dx| {
                let i = ((z + dz) * rows + y + dy) * cols + x + dx;
                if pet.padding.is_padding(i) == Some(true) {
                    return None;
                }
                if enhanced {
                    return pet.enhanced_pet_suv_at([z + dz, y + dy, x + dx]);
                }
                Some(f64::from(pet.data[i]))
            })
        })
    })
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn validate_pet_pair(
    primary: &LoadedVolume,
    pet: &LoadedVolume,
) -> Result<(), FusionError> {
    let a = validate_volume(primary, "primary")?;
    let b = validate_volume(pet, "PET")?;
    check_references(primary, pet, &b)?;
    // Reject disjoint fields even when the scanner reused its frame UID.
    // Test the primary sample centres against the full PET footprint in
    // both coordinate systems, including singleton and oblique grids.
    for (source, target, shape, bounds, margin, limit) in [
        (&a, &b, primary.shape, pet.shape, 0., 0.5),
        (&b, &a, pet.shape, primary.shape, 0.5, 0.),
    ] {
        let mut low = [f64::INFINITY; 3];
        let mut high = [f64::NEG_INFINITY; 3];
        for bits in 0..8 {
            let corner = std::array::from_fn(|i| {
                if bits & (1 << i) == 0 {
                    -margin
                } else {
                    (shape[i] - 1) as f64 + margin
                }
            });
            let p = target.patient_to_voxel(source.voxel_to_patient(corner));
            for i in 0..3 {
                low[i] = low[i].min(p[i]);
                high[i] = high[i].max(p[i]);
            }
        }
        if (0..3).any(|i| high[i] <= -limit || low[i] >= (bounds[i] - 1) as f64 + limit) {
            return Err(FusionError::NoPhysicalOverlap);
        }
    }
    GrayscalePresentation::for_volume(pet).map_err(|source| FusionError::InvalidPresentation {
        volume: "PET",
        source,
    })?;
    Ok(())
}

#[cfg(test)]
mod tests;
