//! VTK XML PolyData (.vtp) reader.
//!
//! Every DataArray goes through the shared `XmlDocument` decoder, so inline
//! ASCII, inline base64 and appended (raw or base64, optionally zlib) payloads
//! of any element type decode, and a malformed array is an error.

use crate::domain::vtk_data_object::VtkPolyData;
use crate::io::xml_data_array::XmlDocument;
use crate::io::xml_helpers::{attr_usize, attr_val, find_section, find_tag};
use anyhow::{bail, Context, Result};
use std::path::Path;

pub fn read_vtp_polydata<P: AsRef<Path>>(path: P) -> Result<VtkPolyData> {
    let bytes = std::fs::read(path.as_ref())
        .with_context(|| format!("cannot open VTP: {}", path.as_ref().display()))?;
    parse_vtp_bytes(&bytes)
}

#[cfg(test)]
pub(crate) fn parse_vtp(input: &str) -> Result<VtkPolyData> {
    parse_vtp_bytes(input.as_bytes())
}

pub(crate) fn parse_vtp_bytes(data: &[u8]) -> Result<VtkPolyData> {
    let doc = XmlDocument::parse(data)?;
    let input = doc.xml;
    let piece = find_tag(input, "Piece").ok_or_else(|| anyhow::anyhow!("missing <Piece>"))?;
    let n_points: usize = attr_usize(&piece, "NumberOfPoints")?;

    let points = if n_points == 0 && find_section(input, "Points").is_none() {
        Vec::new()
    } else {
        let points_sec =
            find_section(input, "Points").ok_or_else(|| anyhow::anyhow!("missing <Points>"))?;
        doc.decode_points(&points_sec, n_points)?
    };

    let mut poly = VtkPolyData {
        points,
        vertices: parse_cells(&doc, &piece, "Verts", "NumberOfVerts")?,
        lines: parse_cells(&doc, &piece, "Lines", "NumberOfLines")?,
        polygons: parse_cells(&doc, &piece, "Polys", "NumberOfPolys")?,
        triangle_strips: parse_cells(&doc, &piece, "Strips", "NumberOfStrips")?,
        ..VtkPolyData::default()
    };
    poly.point_data = find_section(input, "PointData")
        .map(|sec| doc.decode_attrs(&sec, Some(n_points)))
        .transpose()
        .context("VTP PointData")?
        .unwrap_or_default();
    poly.cell_data = find_section(input, "CellData")
        .map(|sec| doc.decode_attrs(&sec, Some(poly.num_cells())))
        .transpose()
        .context("VTP CellData")?
        .unwrap_or_default();
    poly.validate().map_err(|e| anyhow::anyhow!("{e}"))?;
    Ok(poly)
}

fn parse_cells(
    doc: &XmlDocument<'_>,
    piece: &str,
    sname: &str,
    count_attr: &str,
) -> Result<gaia::domain::topology::PackedRows<u32>> {
    let declared = attr_val(piece, count_attr)
        .map(|v| {
            v.trim()
                .parse::<usize>()
                .with_context(|| format!("bad {count_attr} '{v}'"))
        })
        .transpose()?;
    match find_section(doc.xml, sname) {
        Some(sec) => doc.decode_cells(&sec, sname, declared),
        None if declared.unwrap_or(0) == 0 => Ok(Default::default()),
        None => bail!("{count_attr} is non-zero but <{sname}> is missing"),
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────
#[cfg(test)]
#[path = "tests_reader.rs"]
mod tests;
