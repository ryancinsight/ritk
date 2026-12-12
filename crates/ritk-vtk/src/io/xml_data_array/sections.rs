//! Section-level decoders built on [`XmlDocument::decode`]: attribute maps,
//! `<Points>` coordinates and `connectivity`/`offsets` cells.

use super::{data_arrays, named_data_array, XmlDocument};
use crate::domain::vtk_data_object::{AttributeArray, CellArray, CellArrayError};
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
    ) -> Result<CellArray> {
        let conn = named_data_array(section, "connectivity")?
            .ok_or_else(|| anyhow!("{label}: missing connectivity DataArray"))?;
        let offs = named_data_array(section, "offsets")?
            .ok_or_else(|| anyhow!("{label}: missing offsets DataArray"))?;
        let connectivity = to_indices(&self.decode(&conn)?, "connectivity")?;
        let offsets = to_indices(&self.decode(&offs)?, "offsets")?;
        if let Some(n) = expected.filter(|&n| offsets.len() != n) {
            bail!(
                "{label}: offsets count {} != declared cell count {n}",
                offsets.len()
            );
        }
        // XML offsets are cell *ends*; prepend the implicit leading 0.
        let mut flat_offsets = Vec::with_capacity(offsets.len() + 1);
        flat_offsets.push(0);
        flat_offsets.extend_from_slice(&offsets);
        let connectivity = connectivity
            .into_iter()
            .map(|id| {
                u32::try_from(id).with_context(|| format!("{label}: point index {id} exceeds u32"))
            })
            .collect::<Result<Vec<u32>>>()?;
        CellArray::from_offsets_connectivity(flat_offsets, connectivity).map_err(|e| match e {
            CellArrayError::Decreasing {
                index,
                previous,
                value,
            } => anyhow!(
                "{label}: offset {value} at cell {} is less than previous offset {previous}",
                index - 1
            ),
            CellArrayError::FinalOffsetMismatch {
                last,
                connectivity_len,
            } if last > connectivity_len => {
                anyhow!("{label}: offset {last} exceeds connectivity length {connectivity_len}")
            }
            CellArrayError::FinalOffsetMismatch {
                last,
                connectivity_len,
            } => anyhow!(
                "{label}: final offset {last} does not consume connectivity length {connectivity_len}"
            ),
            other => anyhow!("{label}: {other}"),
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

/// Convert decoded values to non-negative integer indices.
pub(crate) fn to_indices(values: &[f64], field: &str) -> Result<Vec<usize>> {
    values
        .iter()
        .map(|&v| {
            if v < 0.0 || v.fract() != 0.0 || !v.is_finite() || v > usize::MAX as f64 {
                bail!("{field} value {v} is not a non-negative integer");
            }
            Ok(v as usize)
        })
        .collect()
}
