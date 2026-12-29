//! Quantitative PET samples, shared by registered and native measurements.
//! Display transforms can also pass raw CT or activity through. Only an
//! explicitly qualified PET transform may enter the SUVbw accumulator.

use super::{DisplayValueTransform, LoadedVolume};

pub(crate) fn is_pet(volume: &LoadedVolume) -> bool {
    volume
        .modality
        .as_deref()
        .is_some_and(|m| m.eq_ignore_ascii_case("PT"))
}

pub(in crate::render) fn qualified_suv(volume: &LoadedVolume) -> Option<DisplayValueTransform> {
    if volume.channels != 1 || !is_pet(volume) {
        return None;
    }
    let transform = DisplayValueTransform::for_volume(volume);
    transform.is_suv().then_some(transform)
}

#[inline]
pub(in crate::render) fn finite_suv(
    transform: DisplayValueTransform,
    volume: &LoadedVolume,
    voxel: [usize; 3],
    value: f32,
) -> Option<f64> {
    transform
        .apply(volume, voxel, value)
        .filter(|v| v.is_finite())
}

#[inline]
pub(in crate::render) fn native_suv_sample(
    transform: DisplayValueTransform,
    volume: &LoadedVolume,
    voxel @ [z, y, x]: [usize; 3],
) -> Option<f64> {
    let value = volume.pixel_at(z, y, x);
    if !value.is_finite() || volume.is_padding_at(voxel) {
        return None;
    }
    finite_suv(transform, volume, voxel, value)
}
