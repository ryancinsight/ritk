//! Decomposition of the MRtrix3 `transform` into RITK origin, spacing and
//! direction.

use ritk_spatial::{Direction, Point, Spacing, Vector};

/// Decompose a 4×4 voxel→scanner affine `[row][col]` into RITK
/// `origin`, `spacing`, and `direction`.
///
/// The transform maps homogeneous voxel coords `[x, y, z, 1]` to scanner
/// coords `[sx, sy, sz, 1]`.  RITK's internal convention is ZYX, so
/// the first three columns are reordered to `(col_z, col_y, col_x)` before
/// decomposition.
pub(super) fn decompose_transform_affine(
    matrix: &[[f64; 4]; 4],
    vox_sizes: &[f64],
) -> (Point<3>, Spacing<3>, Direction<3>) {
    // Extract the 3×3 linear part and the translation.
    // matrix[row][col]: row 0-2 are the scanner axes, col 0-2 are voxel axes.
    let linear = [
        [matrix[0][0], matrix[0][1], matrix[0][2]], // scanner-x from [vx, vy, vz]
        [matrix[1][0], matrix[1][1], matrix[1][2]], // scanner-y
        [matrix[2][0], matrix[2][1], matrix[2][2]], // scanner-z
    ];

    // Column norms are the spacings.
    let sx = (linear[0][0].powi(2) + linear[1][0].powi(2) + linear[2][0].powi(2)).sqrt();
    let sy = (linear[0][1].powi(2) + linear[1][1].powi(2) + linear[2][1].powi(2)).sqrt();
    let sz = (linear[0][2].powi(2) + linear[1][2].powi(2) + linear[2][2].powi(2)).sqrt();

    // Direction cosines (unit column vectors), reordered ZYX.
    let dz = if sz > 0.0 {
        [linear[0][2] / sz, linear[1][2] / sz, linear[2][2] / sz]
    } else {
        [0.0, 0.0, 1.0]
    };
    let dy = if sy > 0.0 {
        [linear[0][1] / sy, linear[1][1] / sy, linear[2][1] / sy]
    } else {
        [0.0, 1.0, 0.0]
    };
    let dx = if sx > 0.0 {
        [linear[0][0] / sx, linear[1][0] / sx, linear[2][0] / sx]
    } else {
        [1.0, 0.0, 0.0]
    };

    // RITK direction matrix: columns are (dz, dy, dx) in scanner coords.
    let direction = Direction::from_columns([Vector::new(dz), Vector::new(dy), Vector::new(dx)]);

    // Origin: the transform maps voxel [0,0,0,1] to the corner, but
    // RITK origin maps to voxel centre.  The translation column
    // [matrix[0][3], matrix[1][3], matrix[2][3]] maps voxel (0,0,0)
    // directly — this is the corner.  RITK centre origin = corner.
    let origin = Point::new([matrix[0][3], matrix[1][3], matrix[2][3]]);

    let spacing = Spacing::new([
        if sz > 0.0 {
            sz
        } else {
            vox_sizes.get(2).copied().unwrap_or(1.0)
        },
        if sy > 0.0 {
            sy
        } else {
            vox_sizes.get(1).copied().unwrap_or(1.0)
        },
        if sx > 0.0 {
            sx
        } else {
            vox_sizes.first().copied().unwrap_or(1.0)
        },
    ]);

    (origin, spacing, direction)
}
