//! Voxel-to-world affines over a format's file axes `[x, y, z]`.
//!
//! NIfTI, Analyze/SPM and MRtrix list voxel axes `[x, y, z]` with X varying
//! fastest, while RITK indexes tensors `[z, y, x]`. A [`FileAxesAffine`] is
//! the 3 × 4 matrix whose column `c` (0 = file X, 1 = Y, 2 = Z) is the world
//! step of one voxel along that axis and whose last column is the world point
//! of voxel 0. RITK geometry holds the same columns in reverse order, split
//! into unit directions and spacings, so the two conversions here are a
//! column reorder plus a norm. The rows stay in the caller's world frame:
//! converting it, for example RAS to LPS, is the caller's step.

use anyhow::{anyhow, bail, Result};
use ritk_spatial::{Direction, Point, Spacing, Vector};

use crate::ImageMetadata;

/// Row-major voxel-to-world affine over file axes `[x, y, z]`, without its
/// constant `[0, 0, 0, 1]` row.
pub type FileAxesAffine = [[f64; 4]; 3];

/// The file-axes affine of `metadata`: file column `c` is the tensor axis
/// `2 - c` direction column scaled by its spacing.
#[must_use]
pub fn file_axes_affine(metadata: &ImageMetadata<3>) -> FileAxesAffine {
    let direction = metadata.direction();
    let spacing = metadata.spacing();
    let origin = metadata.origin();
    std::array::from_fn(|row| {
        let step = |tensor_axis: usize| direction[(row, tensor_axis)] * spacing[tensor_axis];
        [step(2), step(1), step(0), origin[row]]
    })
}

/// The RITK geometry of a file-axes affine: tensor axis `t` is file column
/// `2 - t`, its spacing that column's norm and its direction the column
/// divided by the norm.
///
/// # Errors
///
/// Returns an error when an entry is not finite, a voxel column has no
/// positive finite norm, or the columns are linearly dependent (the
/// direction has no finite inverse, the same test the writers apply).
pub fn metadata_from_file_axes_affine(affine: &FileAxesAffine) -> Result<ImageMetadata<3>> {
    for (row, entries) in affine.iter().enumerate() {
        for (column, value) in entries.iter().enumerate() {
            if !value.is_finite() {
                bail!("affine entry [{row}, {column}] is {value}, not finite");
            }
        }
    }
    let column = |file_axis: usize| Vector::new([0, 1, 2].map(|row| affine[row][file_axis]));
    let columns = [column(2), column(1), column(0)];
    let spacing = Spacing::try_new(columns.map(|step| step.norm()))
        .map_err(|error| anyhow!("affine voxel column has no usable length: {error}"))?;
    let direction =
        Direction::from_columns(std::array::from_fn(|axis| columns[axis] / spacing[axis]));
    if direction.try_inverse().is_none() {
        bail!("affine voxel columns are linearly dependent: the direction is singular");
    }
    let origin = Point::new([affine[0][3], affine[1][3], affine[2][3]]);
    Ok(ImageMetadata::new(origin, spacing, direction))
}

#[cfg(test)]
#[path = "tests_file_affine.rs"]
mod tests;
