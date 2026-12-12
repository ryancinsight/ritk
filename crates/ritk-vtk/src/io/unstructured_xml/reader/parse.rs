//! VTU reader: `read_vtu_unstructured_grid`, `parse_vtu`.

use super::xml_helpers::{attr_usize, find_section, find_tag};
use crate::domain::vtk_data_object::{VtkCellType, VtkUnstructuredGrid};
use crate::io::xml_data_array::{named_data_array, XmlDocument};
use anyhow::{bail, Context, Result};
use std::path::Path;

/// Read a VTU XML file from disk into a [`VtkUnstructuredGrid`].
///
/// Accepts inline ASCII, inline base64 and appended (raw or base64,
/// optionally zlib-compressed) DataArrays of any VTK element type.
pub fn read_vtu_unstructured_grid<P: AsRef<Path>>(path: P) -> Result<VtkUnstructuredGrid> {
    let bytes = std::fs::read(path.as_ref())
        .with_context(|| format!("cannot open VTU: {}", path.as_ref().display()))?;
    parse_vtu_bytes(&bytes)
}

/// Parse a VTU XML string into a [`VtkUnstructuredGrid`].
#[cfg(test)]
pub(crate) fn parse_vtu(input: &str) -> Result<VtkUnstructuredGrid> {
    parse_vtu_bytes(input.as_bytes())
}

/// Parse a VTU document of any payload layout into a [`VtkUnstructuredGrid`].
pub(crate) fn parse_vtu_bytes(data: &[u8]) -> Result<VtkUnstructuredGrid> {
    let doc = XmlDocument::parse(data)?;
    let input = doc.xml;
    // ── Piece header ─────────────────────────────────────────────────────────
    let piece = find_tag(input, "Piece")
        .ok_or_else(|| anyhow::anyhow!("missing <Piece> tag in VTU document"))?;
    let n_points: usize = attr_usize(&piece, "NumberOfPoints")?;
    let n_cells: usize = attr_usize(&piece, "NumberOfCells")?;

    // ── Points ────────────────────────────────────────────────────────────────
    let points_sec =
        find_section(input, "Points").ok_or_else(|| anyhow::anyhow!("missing <Points> section"))?;
    let points = doc.decode_points(&points_sec, n_points)?;

    // ── Cells ─────────────────────────────────────────────────────────────────
    let cells_sec =
        find_section(input, "Cells").ok_or_else(|| anyhow::anyhow!("missing <Cells> section"))?;
    let cells = doc.decode_cells(&cells_sec, "Cells", Some(n_cells))?;
    let types_da = named_data_array(&cells_sec, "types")?
        .ok_or_else(|| anyhow::anyhow!("missing types DataArray in <Cells>"))?;
    let type_codes = doc.decode(&types_da)?;

    if cells.len() != n_cells {
        bail!("offsets count {} != NumberOfCells {}", cells.len(), n_cells);
    }
    if type_codes.len() != n_cells {
        bail!(
            "types count {} != NumberOfCells {}",
            type_codes.len(),
            n_cells
        );
    }

    let cell_types: Vec<VtkCellType> = type_codes
        .iter()
        .map(|&v| {
            if v.fract() != 0.0 || !(0.0..=255.0).contains(&v) {
                bail!("types value {v} must be a non-negative UInt8 cell type code");
            }
            let code = v as u8;
            Ok(VtkCellType::try_from(code).unwrap_or_else(|_| {
                tracing::warn!(
                    code = v,
                    "unknown VTK cell type code in VTU; mapped to Vertex"
                );
                VtkCellType::Vertex
            }))
        })
        .collect::<Result<_>>()?;

    // ── Attribute sections ───────────────────────────────────────────────────
    let point_data = find_section(input, "PointData")
        .map(|sec| doc.decode_attrs(&sec, Some(n_points)))
        .transpose()
        .context("VTU PointData")?
        .unwrap_or_default();
    let cell_data = find_section(input, "CellData")
        .map(|sec| doc.decode_attrs(&sec, Some(n_cells)))
        .transpose()
        .context("VTU CellData")?
        .unwrap_or_default();

    let grid = VtkUnstructuredGrid {
        points,
        cells,
        cell_types,
        point_data,
        cell_data,
    };
    grid.validate().map_err(|e| anyhow::anyhow!("{}", e))?;
    Ok(grid)
}
