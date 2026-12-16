//! Fixed/moving grid check for the voxel-space deformable methods.
//!
//! The Demons, SyN, B-spline and LDDMM engines pair voxels by index, so the
//! moving image must occupy the same grid (shape, origin, spacing,
//! direction) as the fixed image.

use anyhow::Result;

use super::{Backend, Image, RegisterArgs};

/// ITK's default coordinate tolerance, as a fraction of the fixed spacing
/// (`itk::ImageToImageFilter` global default).
const GRID_COORDINATE_TOLERANCE: f64 = 1e-6;
/// ITK's default direction-cosine tolerance.
const GRID_DIRECTION_TOLERANCE: f64 = 1e-6;

/// Read the fixed and moving images for a voxel-space deformable method and
/// require that both occupy the same grid.
///
/// The deformable engines compare voxel `i` of the moving image with voxel
/// `i` of the fixed image, so a moving image with a different shape, origin,
/// spacing or direction would start from a wrong correspondence. Resample the
/// moving image onto the fixed grid first.
///
/// # Errors
/// Returns an error when either image cannot be read or the grids differ.
pub(super) fn read_same_grid_pair(
    args: &RegisterArgs,
) -> Result<(Image<f32, Backend, 3>, Image<f32, Backend, 3>)> {
    let fixed = crate::commands::read_image(&args.fixed)?;
    let moving = crate::commands::read_image(&args.moving)?;
    ensure_same_grid(&fixed, &moving)?;
    Ok((fixed, moving))
}

pub(super) fn ensure_same_grid(
    fixed: &Image<f32, Backend, 3>,
    moving: &Image<f32, Backend, 3>,
) -> Result<()> {
    if fixed.shape() != moving.shape() {
        anyhow::bail!(
            "moving image shape {:?} differs from fixed image shape {:?}; \
             resample the moving image onto the fixed grid first",
            moving.shape(),
            fixed.shape()
        );
    }
    let fixed_spacing = fixed.spacing().to_array();
    let moving_spacing = moving.spacing().to_array();
    let min_spacing = fixed_spacing.iter().copied().fold(f64::INFINITY, f64::min);
    let coordinate_tolerance = GRID_COORDINATE_TOLERANCE * min_spacing;
    let spacing_matches = fixed_spacing
        .iter()
        .zip(&moving_spacing)
        .all(|(f, m)| (f - m).abs() <= coordinate_tolerance);
    let origin_matches = fixed
        .origin()
        .as_slice()
        .iter()
        .zip(moving.origin().as_slice())
        .all(|(f, m)| (f - m).abs() <= coordinate_tolerance);
    let direction_matches = fixed
        .direction()
        .iter()
        .zip(moving.direction().iter())
        .all(|(f, m)| (f - m).abs() <= GRID_DIRECTION_TOLERANCE);
    if !(spacing_matches
        && origin_matches
        && direction_matches
        && fixed.coordinate_map() == moving.coordinate_map())
    {
        anyhow::bail!(
            "moving image grid (origin {:?}, spacing {:?}) differs from the fixed image grid \
             (origin {:?}, spacing {:?}) or its direction or coordinate map; deformable methods compare voxels \
             index by index, so resample the moving image onto the fixed grid first",
            moving.origin().as_slice(),
            moving_spacing,
            fixed.origin().as_slice(),
            fixed_spacing
        );
    }
    Ok(())
}
