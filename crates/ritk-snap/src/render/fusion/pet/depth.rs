//! Qualify reconstructed grids for classic PET with small inter-plane jitter.
use super::LoadedVolume;
use crate::geometry::{affine::AffineTransform, length_mm};
use crate::loaded_volume::READER_ORIENTATION_DIRECTION_TOLERANCE as EPS;

// The reader has already interpolated the pixel buffer onto a regular
// grid. Verify that the acquisition describes that grid without gaps.
// Never apply the original positions to the output pixels a second time.
pub(super) fn reconstructed(pet: &LoadedVolume, grid: &AffineTransform) -> Option<()> {
    use ritk_io::SliceSource;
    let metadata = pet.metadata.as_deref()?;
    let sources = metadata.slice_sources.as_deref()?;
    let slices = &metadata.slices;
    if sources.len() != slices.len()
        || !sources
            .iter()
            .any(|s| matches!(s, SliceSource::Interpolated { .. }))
    {
        return None;
    }
    let mut previous: Option<f64> = None;
    if pet.modality.as_deref() != Some("PT") || slices.len() != pet.shape[0] || slices.len() < 3 {
        return None;
    }
    let spacing = pet.measurement_pixel_spacing()?;
    if [length_mm(spacing.row), length_mm(spacing.column)] != pet.spacing[1..] {
        return None;
    }

    for (i, slice) in slices.iter().enumerate() {
        let orientation = slice.image_orientation_patient?;
        for (j, v) in orientation.into_iter().enumerate() {
            let expected = pet.direction[3 * (j % 3) + 2 - j / 3];
            if !v.is_finite() || (v - expected).abs() > EPS {
                return None;
            }
        }
        let [z, y, x] = grid.patient_to_voxel(slice.image_position_patient?.map(length_mm));
        // Keep each centre in its own nominal cell, with no skipped or
        // duplicated steps. Reject lateral drift and missing geometry.
        if !(x.abs() <= EPS && y.abs() <= EPS && (z - i as f64).abs() < 0.5)
            || previous.is_some_and(|prev| (z - prev - 1.).abs() >= 0.5)
        {
            return None;
        }
        previous = Some(z);
    }
    Some(())
}
