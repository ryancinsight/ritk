//! Decomposition of the MRtrix3 `transform` into RITK origin, spacing and
//! direction.

use anyhow::anyhow;
use ritk_spatial::{Direction, Point, Spacing, Vector};

use crate::MifError;

/// Build RITK `[Δdepth, Δrow, Δcol]` spacing from the MRtrix3 `vox` sizes,
/// which the header lists as X, Y, Z.
///
/// `vox` is header content, so a zero, negative or non-finite size is an
/// [`MifError::InvalidField`] for `vox`, never a panic (#1664).
pub(super) fn spacing_from_vox(vox_xyz: &[f64]) -> Result<Spacing<3>, MifError> {
    Spacing::try_new([vox_xyz[2], vox_xyz[1], vox_xyz[0]]).map_err(|invalid| {
        MifError::InvalidField {
            field: "vox",
            source: anyhow!(
                "the {} voxel size is {}; it must be finite and positive",
                // `invalid.index` is in RITK order; name the header's axis.
                ["z", "y", "x"][invalid.index],
                invalid.value
            ),
        }
    })
}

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
///
/// # Errors
///
/// Returns [`MifError::InvalidField`] for `transform` when an entry is not
/// finite, a direction column has zero or non-finite length, or the
/// normalised columns are linearly dependent (a singular direction), and
/// for `vox` when a voxel size is zero, negative or non-finite.
pub(super) fn decompose_transform_affine(
    matrix: &[[f64; 4]; 4],
    vox_sizes: Option<&[f64]>,
) -> Result<(Point<3>, Spacing<3>, Direction<3>), MifError> {
    const RAS_TO_LPS: [f64; 3] = [-1.0, -1.0, 1.0];
    let invalid_transform = |source| MifError::InvalidField {
        field: "transform",
        source,
    };
    if let Some((row, col)) = (0..3)
        .flat_map(|r| (0..4).map(move |c| (r, c)))
        .find(|&(r, c)| !matrix[r][c].is_finite())
    {
        return Err(invalid_transform(anyhow!(
            "row {row} entry {col} is {}; every entry must be finite",
            matrix[row][col]
        )));
    }

    // Each file column as its LPS unit vector and its length.
    let column = |c: usize| -> Result<(Vector<3>, f64), MifError> {
        let ras = Vector::new([matrix[0][c], matrix[1][c], matrix[2][c]]);
        let unit = ras.normalized().ok_or_else(|| {
            invalid_transform(anyhow!(
                "column {c} has length {}; a direction column must have finite, \
                 nonzero length",
                ras.norm()
            ))
        })?;
        let lps = Vector::new(std::array::from_fn(|r| unit[r] * RAS_TO_LPS[r]));
        Ok((lps, ras.norm()))
    };
    let (dx, nx) = column(0)?;
    let (dy, ny) = column(1)?;
    let (dz, nz) = column(2)?;

    let direction = Direction::from_columns([dz, dy, dx]);
    let determinant = direction.determinant();
    if !determinant.is_finite() || determinant == 0.0 {
        return Err(invalid_transform(anyhow!(
            "the direction columns are linearly dependent (determinant {determinant})"
        )));
    }
    let origin = Point::new(std::array::from_fn(|r| matrix[r][3] * RAS_TO_LPS[r]));
    // `vox` is authoritative; without it, the column norms are the spacing
    // (non-unit only in files that folded spacing into the transform).
    // `normalized` accepted each column, so each norm is finite and positive.
    let spacing = match vox_sizes {
        Some(vox) => spacing_from_vox(vox)?,
        None => Spacing::try_new([nz, ny, nx]).map_err(|invalid| {
            invalid_transform(anyhow!(
                "column length {} cannot be a voxel size",
                invalid.value
            ))
        })?,
    };
    Ok((origin, spacing, direction))
}
