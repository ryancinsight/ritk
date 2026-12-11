//! Section-level decoders built on [`XmlDocument::decode`]: attribute maps,
//! `<Points>` coordinates and `connectivity`/`offsets` cells.

use super::{data_arrays, named_data_array, XmlDocument};
use crate::domain::vtk_data_object::AttributeArray;
use anyhow::{anyhow, bail, Context, Result};
use std::collections::HashMap;

impl XmlDocument<'_> {
    /// Decode every `<DataArray>` of a PointData/CellData `section` into an
    /// attribute map, requiring each to hold `n_tuples` tuples.
    ///
    /// Component interpretation: 3 components → `Vectors` (or `Normals` when
    /// the name contains "normal"), 2 → `TextureCoords { dim: 2 }`, otherwise
    /// `Scalars` with that component count.
    pub(crate) fn decode_attrs(
        &self,
        section: &str,
        n_tuples: Option<usize>,
    ) -> Result<HashMap<String, AttributeArray>> {
        let mut map = HashMap::new();
        for da in data_arrays(section)? {
            let Some(name) = da.name().filter(|n| !n.is_empty()) else {
                continue;
            };
            let ncomp = da.num_components()?;
            let values: Vec<f32> = self.decode(&da)?.into_iter().map(|v| v as f32).collect();
            if !values.len().is_multiple_of(ncomp) {
                bail!(
                    "DataArray '{name}': {} values is not a multiple of {ncomp} components",
                    values.len()
                );
            }
            if let Some(n) = n_tuples.filter(|&n| values.len() != n * ncomp) {
                bail!(
                    "DataArray '{name}': expected {} values ({n} tuples × {ncomp}), got {}",
                    n * ncomp,
                    values.len()
                );
            }
            map.insert(name.clone(), attribute_from(&name, ncomp, values));
        }
        Ok(map)
    }

    /// Decode the single 3-component `<DataArray>` of a `<Points>` section.
    pub(crate) fn decode_points(&self, section: &str, n_points: usize) -> Result<Vec<[f32; 3]>> {
        let da = data_arrays(section)?
            .into_iter()
            .next()
            .ok_or_else(|| anyhow!("<Points> has no DataArray"))?;
        let coords = self.decode(&da).context("<Points>")?;
        let expected = n_points
            .checked_mul(3)
            .ok_or_else(|| anyhow!("NumberOfPoints overflow"))?;
        if coords.len() != expected {
            bail!(
                "expected {expected} coord values for {n_points} points, got {}",
                coords.len()
            );
        }
        Ok(coords
            .chunks_exact(3)
            .map(|c| [c[0] as f32, c[1] as f32, c[2] as f32])
            .collect())
    }

    /// Rebuild cells from a section's `connectivity` and `offsets` arrays.
    ///
    /// Cell `i` is `connectivity[offsets[i-1]..offsets[i]]` (with
    /// `offsets[-1] = 0`). Offsets must be non-decreasing and the last one
    /// must consume the whole connectivity array. When `expected` is given,
    /// the offsets array must hold exactly that many cells.
    pub(crate) fn decode_cells(
        &self,
        section: &str,
        label: &str,
        expected: Option<usize>,
    ) -> Result<gaia::domain::topology::PackedRows<u32>> {
        let conn = named_data_array(section, "connectivity")?
            .ok_or_else(|| anyhow!("{label}: missing connectivity DataArray"))?;
        let offs = named_data_array(section, "offsets")?
            .ok_or_else(|| anyhow!("{label}: missing offsets DataArray"))?;
        let connectivity = self.decode_indices::<u32>(&conn).map_err(|err| {
            anyhow!("{label}: connectivity must contain non-negative u32 indices: {err:#}")
        })?;
        let mut offsets = self.decode_indices::<usize>(&offs).map_err(|err| {
            anyhow!("{label}: offsets must contain non-negative usize indices: {err:#}")
        })?;
        if let Some(n) = expected.filter(|&n| offsets.len() != n) {
            bail!(
                "{label}: offsets count {} != declared cell count {n}",
                offsets.len()
            );
        }
        // XML omits the leading zero sentinel used by Gaia and legacy 5.1.
        offsets.try_reserve(1)?;
        offsets.insert(0, 0);
        gaia::domain::topology::PackedRows::try_from_parts(offsets, connectivity).map_err(|err| {
            use gaia::domain::topology::PackedRowsError;
            match err {
                PackedRowsError::DecreasingOffset {
                    index,
                    previous,
                    actual,
                } => anyhow!(
                    "{label}: offset {actual} at cell {} is less than previous offset {previous}",
                    index - 1
                ),
                PackedRowsError::EndMismatch { offset, values } => anyhow!(
                    "{label}: final offset {offset} does not consume connectivity length {values}"
                ),
                other => anyhow!("{label}: invalid offsets: {other}"),
            }
        })
    }
}

/// Build an [`AttributeArray`] from decoded values by component count.
pub(crate) fn attribute_from(name: &str, ncomp: usize, values: Vec<f32>) -> AttributeArray {
    match ncomp {
        3 => {
            let v3: Vec<[f32; 3]> = values.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
            if name.to_lowercase().contains("normal") {
                AttributeArray::Normals { values: v3 }
            } else {
                AttributeArray::Vectors { values: v3 }
            }
        }
        2 => AttributeArray::TextureCoords { values, dim: 2 },
        n => AttributeArray::Scalars {
            values,
            num_components: n,
        },
    }
}
