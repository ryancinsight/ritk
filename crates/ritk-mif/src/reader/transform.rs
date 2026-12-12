//! Decomposition of the MRtrix3 `transform` into RITK origin, spacing and
//! direction.

use ritk_spatial::{Direction, Point, Spacing, Vector};

/// Decompose an MRtrix3 `transform` into RITK `origin`, `spacing` and
/// `direction`.
///
/// The MRtrix3 transform maps image coordinates *in millimetres* to scanner
/// RAS: its 3×3 part holds unit-norm direction columns ("the voxel size is
/// not taken into account, and the image axes are always normalised to unit
/// amplitude") and its translation is the position of voxel `[0,0,0]`. So
/// spacing comes from `vox`, the columns are normalised (as MRtrix's own
/// `sanitise_transform` does, which also keeps files from older ritk-mif
/// releases with spacing folded into the columns readable), and RAS is
/// converted to RITK's LPS by negating the first two rows. Columns are
/// reordered from file `[x, y, z]` to RITK `[depth, row, col]`.
pub(super) fn decompose_transform_affine(
    matrix: &[[f64; 4]; 4],
    vox_sizes: Option<&[f64]>,
) -> (Point<3>, Spacing<3>, Direction<3>) {
    const RAS_TO_LPS: [f64; 3] = [-1.0, -1.0, 1.0];
    let column = |c: usize| -> ([f64; 3], f64) {
        let v = [matrix[0][c], matrix[1][c], matrix[2][c]];
        let norm = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        let fallback = {
            let mut e = [0.0; 3];
            e[c] = 1.0;
            e
        };
        let unit = if norm > 0.0 {
            [v[0] / norm, v[1] / norm, v[2] / norm]
        } else {
            fallback
        };
        let lps = [
            unit[0] * RAS_TO_LPS[0],
            unit[1] * RAS_TO_LPS[1],
            unit[2] * RAS_TO_LPS[2],
        ];
        (lps, norm)
    };
    let (dx, nx) = column(0);
    let (dy, ny) = column(1);
    let (dz, nz) = column(2);

    let direction = Direction::from_columns([Vector::new(dz), Vector::new(dy), Vector::new(dx)]);
    let origin = Point::new([
        matrix[0][3] * RAS_TO_LPS[0],
        matrix[1][3] * RAS_TO_LPS[1],
        matrix[2][3] * RAS_TO_LPS[2],
    ]);
    // `vox` is authoritative; without it, fall back to the column norms
    // (non-unit only in files that folded spacing into the transform).
    let size = |axis: usize, norm: f64| match vox_sizes {
        Some(v) => v[axis],
        None if norm > 0.0 => norm,
        None => 1.0,
    };
    let spacing = Spacing::new([size(2, nz), size(1, ny), size(0, nx)]);
    (origin, spacing, direction)
}
