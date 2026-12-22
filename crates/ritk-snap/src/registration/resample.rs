//! Resample the moving image onto the fixed image grid.
use super::estimate::{estimate, Image};
use super::volume::scalar_input;
use crate::render::reslice::sampling::validate_volume;
use crate::LoadedVolume;
use anyhow::Result;
use ritk_registration::physical;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

pub(crate) fn run(
    fixed: &LoadedVolume,
    moving: &LoadedVolume,
    shared_frame: bool,
    cancelled: &AtomicBool,
) -> Result<LoadedVolume> {
    let fixed_grid = validate_volume(fixed)?;
    let moving_grid = validate_volume(moving)?;
    let transform = estimate(
        fixed,
        moving,
        fixed_grid,
        moving_grid,
        shared_frame,
        cancelled,
    )?;
    resample(fixed, moving, &transform, cancelled)
}
pub(crate) fn resample(
    fixed: &LoadedVolume,
    moving: &LoadedVolume,
    transform: &ritk_registration::AffineTransform,
    cancelled: &AtomicBool,
) -> Result<LoadedVolume> {
    let fixed_grid = validate_volume(fixed)?;
    let moving_grid = validate_volume(moving)?;
    let mut padding = ritk_io::StoredPaddingMask::new(fixed.data.len());
    let pixels = physical::resample(
        &Image(fixed, fixed_grid),
        &Image(moving, moving_grid),
        transform,
        cancelled,
        |index| {
            padding.try_mark(index)?;
            Ok(())
        },
    )?;
    let mut result = scalar_input(fixed)?;
    result.padding = padding.into_shared();
    result.data = Arc::new(pixels);
    result.modality = moving.modality;
    result.series_description = Some(LoadedVolume::REGISTRATION_PREVIEW.into());
    Ok(result)
}
