//! Spatial metadata construction for MINC2 volumes.
//!
//! Provides functions to:
//! - determine the canonical direction cosine for each MINC2 axis,
//! - read dimension groups from HDF5,
//! - order dimensions by the `dimorder` attribute,
//! - build RITK spatial metadata (`origin`, `spacing`, `direction`).

use crate::{
    attrs::{extract_dimorder, parse_dimension_attrs},
    MincDimension, DIMENSIONS_PATH, SPATIAL_DIM_NAMES,
};
use anyhow::{bail, Result};
use ritk_spatial::{Direction, Point, Spacing, Vector};

// ── Canonical direction cosines ───────────────────────────────────────────────

/// Default direction cosines for a named spatial dimension.
///
/// - `xspace` → `[1, 0, 0]`
/// - `yspace` → `[0, 1, 0]`
/// - `zspace` → `[0, 0, 1]`
/// - unknown  → `[1, 0, 0]`
pub fn default_direction_cosines(name: &str) -> [f64; 3] {
    match name {
        "xspace" => [1.0, 0.0, 0.0],
        "yspace" => [0.0, 1.0, 0.0],
        "zspace" => [0.0, 0.0, 1.0],
        _ => [1.0, 0.0, 0.0],
    }
}

// ── Dimension metadata reading ────────────────────────────────────────────────

/// Read spatial dimension metadata from the MINC2 HDF5 dimensions group.
///
/// Navigates to `/minc-2.0/dimensions/` and reads attributes from each
/// recognized spatial dimension group (`xspace`, `yspace`, `zspace`).
///
/// Returns a `Vec<MincDimension>`, one per spatial dimension found.
/// An error is returned if no spatial dimensions are found.
pub fn read_dimension_metadata<R: consus_io::ReadAt + Sync>(
    hdf5: &consus_hdf5::file::Hdf5File<R>,
) -> Result<Vec<MincDimension>> {
    let dims_addr = hdf5
        .open_path(DIMENSIONS_PATH)
        .map_err(|e| anyhow::anyhow!("Cannot locate {}: {}", DIMENSIONS_PATH, e))?;

    let children = hdf5
        .list_group_at(dims_addr)
        .map_err(|e| anyhow::anyhow!("Cannot list dimensions group: {}", e))?;

    let mut dimensions = Vec::with_capacity(3);

    for (name, addr, _link_type) in &children {
        if !SPATIAL_DIM_NAMES.contains(&name.as_str()) {
            continue;
        }

        let attrs = hdf5
            .attributes_at(*addr)
            .map_err(|e| anyhow::anyhow!("Cannot read attributes for dimension {}: {}", name, e))?;

        let dim = parse_dimension_attrs(name, &attrs)?;
        dimensions.push(dim);
    }

    if dimensions.is_empty() {
        bail!(
            "No spatial dimension groups found under {}",
            DIMENSIONS_PATH
        );
    }

    Ok(dimensions)
}

// ── Dimension ordering ────────────────────────────────────────────────────────

/// Order parsed dimensions according to the dimorder specification.
///
/// Returns a 3-element vector where index 0 corresponds to the outermost
/// (slowest-varying) tensor axis and index 2 to the innermost (fastest).
///
/// # Errors
///
/// Returns `Err` if a dimension name referenced by `dimorder` is not present
/// in `dimensions`, or if fewer than 3 entries are produced.
pub fn order_dimensions_by_dimorder(
    dimensions: &[MincDimension],
    dimorder: &[String],
) -> Result<Vec<MincDimension>> {
    let mut ordered = Vec::with_capacity(3);

    for dim_name in dimorder.iter().take(3) {
        let dim = dimensions
            .iter()
            .find(|d| d.name == *dim_name)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "dimorder references '{}' but no matching dimension found",
                    dim_name
                )
            })?;
        ordered.push(dim.clone());
    }

    if ordered.len() != 3 {
        bail!(
            "Expected 3 spatial dimensions from dimorder, found {}",
            ordered.len()
        );
    }

    Ok(ordered)
}

// ── Image attribute helpers ───────────────────────────────────────────────────

/// Extract `dimorder` from image dataset attributes.
pub fn read_dimorder(attrs: &[consus_hdf5::attribute::Hdf5Attribute]) -> Result<Vec<String>> {
    extract_dimorder(attrs)
}

// ── Spatial metadata construction ─────────────────────────────────────────────

/// Map a MINC world (RAS) vector to RITK's LPS frame, or back: the two differ
/// by the sign of x and y, so the map is its own inverse.
pub(crate) fn flip_ras_lps(v: [f64; 3]) -> [f64; 3] {
    [-v[0], -v[1], v[2]]
}

/// Build RITK spatial metadata from ordered dimension metadata.
///
/// # Arguments
///
/// `ordered_dims`: dimensions ordered by dimorder (index 0 = outermost axis).
///
/// # Returns
///
/// `(origin, spacing, direction)` triple for `Image` construction, in RITK's
/// LPS physical frame.
///
/// # Derivation
///
/// MINC2 places voxel `idx` of each dimension `a` at
/// `world_ras = Σₐ (startₐ + idxₐ·stepₐ)·dircosₐ` (libminc
/// `miget_voxel_to_world`), where `start` is a coordinate *along* the axis's
/// own direction cosine. RITK is LPS, `flip = diag(−1, −1, 1)`, so (ITK
/// `MINCImageIO`):
///
/// - `origin = flip · Σₐ startₐ·dircosₐ`, independent of dimorder position
/// - `spacing[i] = |stepᵢ|`
/// - `direction[:, i] = flip · sign(stepᵢ)·dircosᵢ`
///
/// Step sign is absorbed into the direction cosines so spacing is always
/// positive; the origin is unaffected because index 0 sits at `start`.
pub fn build_spatial_metadata(
    ordered_dims: &[MincDimension],
) -> (Point<3>, Spacing<3>, Direction<3>) {
    let mut origin_ras = [0.0f64; 3];
    let mut spacing_arr = [0.0f64; 3];
    let mut dir_columns: [[f64; 3]; 3] = [[0.0; 3]; 3];

    for (i, dim) in ordered_dims.iter().enumerate() {
        for (component, cosine) in origin_ras.iter_mut().zip(dim.direction_cosines) {
            *component += dim.start * cosine;
        }

        let abs_step = dim.step.abs();
        spacing_arr[i] = if abs_step > 0.0 { abs_step } else { 1.0 };

        // Negate direction cosines when step is negative so that spacing
        // is always positive and orientation is preserved.
        let sign = if dim.step < 0.0 { -1.0 } else { 1.0 };
        dir_columns[i] = flip_ras_lps(dim.direction_cosines.map(|c| c * sign));
    }

    let origin = Point::new(flip_ras_lps(origin_ras));
    let spacing = Spacing::new(spacing_arr);

    let direction = Direction::from_columns([
        Vector::new(dir_columns[0]),
        Vector::new(dir_columns[1]),
        Vector::new(dir_columns[2]),
    ]);

    (origin, spacing, direction)
}

#[cfg(test)]
#[path = "tests_spatial.rs"]
mod tests_spatial;
