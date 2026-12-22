use anyhow::{ensure, Result};
use eunomia::FloatElement;
use ritk_registration::classical::spatial::transform_point;
use ritk_registration::AffineTransform;
use ritk_spatial::{
    CartesianGridGeometry, ContinuousIndex, CoordinateMap, Direction, Point, Spacing,
};

use crate::LoadedVolume;

pub(super) const SHRINK: usize = 2;

/// Build M_moving^-1 M_fixed as an affine in the resampler's [x, y, z]
/// order. LoadedVolume spacing and direction columns are in [z, y, x] order.
pub(super) fn physical_initialization(
    fixed: &LoadedVolume,
    moving: &LoadedVolume,
) -> Result<AffineTransform> {
    let fixed_grid = grid_basis(fixed)?;
    let moving_grid = grid_basis(moving)?;
    let origin_offset = std::array::from_fn(|axis| fixed.origin[axis] - moving.origin[axis]);
    let translation = moving_grid
        .index(&Point::new(origin_offset))
        .to_innermost_first();
    let mut map = AffineTransform::IDENTITY;
    for col in 0..3 {
        let mut step = [0.0; 3];
        step[col] = 1.0;
        let moving_step =
            moving_grid
                .index(&fixed_grid.point(ContinuousIndex::from_innermost_first(
                    ContinuousIndex::new(step),
                )))
                .to_innermost_first();
        for row in 0..3 {
            map.0[4 * row + col] = moving_step[row];
            map.0[4 * row + 3] = translation[row];
        }
    }
    ensure!(
        map.0.iter().all(|value| value.is_finite()),
        "invalid physical index transform"
    );
    Ok(map)
}

fn grid_basis(volume: &LoadedVolume) -> Result<CartesianGridGeometry<3>> {
    ensure!(
        volume.origin.iter().all(|value| value.is_finite()),
        "image origin must be finite"
    );
    // Keep origin out of the basis calculation to avoid subtracting two
    // positions when deriving a voxel step from images with a large origin.
    Ok(CartesianGridGeometry::new(
        &Point::origin(),
        &Spacing::try_new(volume.spacing)?,
        &Direction::from_row_major(volume.direction),
        &CoordinateMap::Cartesian,
    )?)
}

/// Transfer the residual to full-resolution fixed indices, then apply the
/// initial physical map. For A(c) = 2c + 0.5, the result is M A T A^-1.
pub(super) fn compose_refinement(
    initial: &AffineTransform,
    coarse: &AffineTransform,
) -> AffineTransform {
    let scale = f64::from_count(SHRINK);
    let center = (scale - 1.0) / 2.0;
    let mut full = AffineTransform::IDENTITY;
    let residual_translation =
        transform_point(&[-center / scale; 3], coarse).map(|value| scale * value + center);
    let translation = transform_point(&residual_translation, initial);
    for row in 0..3 {
        for col in 0..3 {
            full.0[4 * row + col] = (0..3).map(|k| initial[(row, k)] * coarse[(k, col)]).sum();
        }
        full.0[4 * row + 3] = translation[row];
    }
    full
}
