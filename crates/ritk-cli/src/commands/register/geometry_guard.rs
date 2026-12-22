//! Fixed/moving grid check for the voxel-space deformable methods.
//!
//! The Demons, SyN, B-spline and LDDMM engines pair voxels by index, so the
//! moving image must occupy the same grid (shape, origin, spacing,
//! direction) as the fixed image.

use anyhow::Result;

use super::{Backend, Image, RegisterArgs};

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
    fixed.ensure_same_physical_space(moving).map_err(|e| {
        anyhow::anyhow!(
            "moving image grid differs from the fixed image grid ({e}); deformable methods \
             compare voxels index by index, so resample the moving image onto the fixed grid first"
        )
    })?;
    Ok(())
}
