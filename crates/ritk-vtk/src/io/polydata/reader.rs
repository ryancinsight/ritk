//! VTK legacy POLYDATA reader.
//!
//! Parses the VTK legacy ASCII and BINARY POLYDATA dataset format.
//!
//! # Supported sections
//! - POINTS (float, double)
//! - VERTICES, LINES, POLYGONS, TRIANGLE_STRIPS
//! - POINT_DATA with SCALARS (+ LOOKUP_TABLE), VECTORS, NORMALS
//! - CELL_DATA with SCALARS, VECTORS, NORMALS
//!
//! # Encoding
//! ASCII: whitespace-separated tokens.
//! BINARY: big-endian encoding. Points and attribute arrays are decoded by the
//! type named on their header line (`float`, `double`, `int`, `unsigned_char`,
//! `vtktypeint64`, …) and widened to `f32`.
//!
//! # Cell layout
//! Files of version < 5 use the 4.2 layout (`POLYGONS n size` then
//! `[count, ids…]` records). Version 5.x files (the `vtkDataWriter` default
//! since VTK 9.1) use `POLYGONS nOffsets nConn` followed by typed `OFFSETS`
//! and `CONNECTIVITY` arrays.

use crate::domain::vtk_data_object::{AttributeArray, VtkPolyData};
use crate::io::read_helpers::{
    legacy_major_version, parse_cells_from_ints, read_ascii, read_binary_be, read_cells_v51,
    read_line, read_typed_f32, LegacyType,
};
use anyhow::{bail, Context, Result};
use std::io::{BufRead, BufReader};
use std::path::Path;

/// Read a VTK legacy POLYDATA file from disk.
pub fn read_vtk_polydata<P: AsRef<Path>>(path: P) -> Result<VtkPolyData> {
    let path = path.as_ref();
    let file = std::fs::File::open(path)
        .with_context(|| format!("cannot open VTK polydata file: {}", path.display()))?;
    let mut reader = BufReader::new(file);
    parse_polydata(&mut reader)
}

/// Parse a VTK legacy POLYDATA dataset from a buffered reader.
///
/// Exposed for in-memory testing without file I/O.
pub(crate) fn parse_polydata(reader: &mut dyn BufRead) -> Result<VtkPolyData> {
    // Line 1: version
    let line1 = read_line(reader)?.with_context(|| "EOF before version line")?;
    if !line1.starts_with("# vtk DataFile Version") {
        bail!("not a VTK legacy file (got: '{}')", line1);
    }
    // Line 2: description (ignored)
    let v51 = legacy_major_version(&line1) >= 5;
    let _desc = read_line(reader)?.with_context(|| "EOF before description line")?;
    // Line 3: encoding
    let enc_line = read_line(reader)?.with_context(|| "EOF before encoding line")?;
    let binary = match enc_line.to_ascii_uppercase().trim() {
        "ASCII" => false,
        "BINARY" => true,
        other => bail!("unsupported VTK encoding '{}'", other),
    };
    // Line 4: DATASET
    let ds_line = read_line(reader)?.with_context(|| "EOF before DATASET line")?;
    if !ds_line.to_ascii_uppercase().starts_with("DATASET POLYDATA") {
        bail!("expected DATASET POLYDATA, got '{}'", ds_line);
    }

    let mut poly = VtkPolyData::default();
    let mut in_point_data = false;
    // Track what is expected next after a SCALARS header
    // (name, type, ncomp, is_point_data)
    let mut pending_scalars: Option<(String, LegacyType, usize, bool)> = None;
    let mut pending_vectors: Option<(String, LegacyType, bool)> = None; // (name, type, is_point_data)
    let mut pending_normals: Option<(String, LegacyType, bool)> = None;

    loop {
        if let Some((name, ty, ncomp, is_pd)) = pending_scalars.take() {
            // Expect LOOKUP_TABLE line next.
            let lt = read_line(reader)?.with_context(|| "EOF waiting for LOOKUP_TABLE")?;
            if !lt.to_ascii_uppercase().starts_with("LOOKUP_TABLE") {
                bail!("expected LOOKUP_TABLE after SCALARS, got '{}'", lt);
            }
            let n = if is_pd {
                poly.points.len()
            } else {
                poly.num_cells()
            };
            let total = n
                .checked_mul(ncomp)
                .with_context(|| "SCALARS size overflow")?;
            let values = read_typed_f32(reader, binary, ty, total, "SCALARS")?;
            let arr = AttributeArray::Scalars {
                values,
                num_components: ncomp,
            };
            if is_pd {
                poly.point_data.insert(name, arr);
            } else {
                poly.cell_data.insert(name, arr);
            }
            continue;
        }
        if let Some((name, ty, is_pd)) = pending_vectors.take() {
            let n = if is_pd {
                poly.points.len()
            } else {
                poly.num_cells()
            };
            let total = n
                .checked_mul(3)
                .with_context(|| "attribute size overflow")?;
            let flat = read_typed_f32(reader, binary, ty, total, "VECTORS/NORMALS")?;
            let values: Vec<[f32; 3]> = flat.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
            let arr = AttributeArray::Vectors { values };
            if is_pd {
                poly.point_data.insert(name, arr);
            } else {
                poly.cell_data.insert(name, arr);
            }
            continue;
        }
        if let Some((name, ty, is_pd)) = pending_normals.take() {
            let n = if is_pd {
                poly.points.len()
            } else {
                poly.num_cells()
            };
            let total = n
                .checked_mul(3)
                .with_context(|| "attribute size overflow")?;
            let flat = read_typed_f32(reader, binary, ty, total, "VECTORS/NORMALS")?;
            let values: Vec<[f32; 3]> = flat.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
            let arr = AttributeArray::Normals { values };
            if is_pd {
                poly.point_data.insert(name, arr);
            } else {
                poly.cell_data.insert(name, arr);
            }
            continue;
        }

        let line = match read_line(reader)? {
            Some(l) => l,
            None => break,
        };
        let upper = line.to_ascii_uppercase();
        let tokens: Vec<&str> = line.split_whitespace().collect();
        if tokens.is_empty() {
            continue;
        }

        if upper.starts_with("POINTS") {
            if tokens.len() < 2 {
                bail!("POINTS line malformed: '{}'", line);
            }
            let n: usize = tokens[1].parse().with_context(|| "bad POINTS count")?;
            let ty = LegacyType::parse_or_float(tokens.get(2))?;
            let total = n.checked_mul(3).with_context(|| "POINTS size overflow")?;
            let raw = read_typed_f32(reader, binary, ty, total, "POINTS")?;
            poly.points = raw.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
        } else if upper.starts_with("POLYGONS") {
            poly.polygons = read_cell_section(reader, &tokens, binary, v51)?;
        } else if upper.starts_with("LINES") {
            poly.lines = read_cell_section(reader, &tokens, binary, v51)?;
        } else if upper.starts_with("VERTICES") {
            poly.vertices = read_cell_section(reader, &tokens, binary, v51)?;
        } else if upper.starts_with("TRIANGLE_STRIPS") {
            poly.triangle_strips = read_cell_section(reader, &tokens, binary, v51)?;
        } else if upper.starts_with("POINT_DATA") {
            in_point_data = true;
        } else if upper.starts_with("CELL_DATA") {
            in_point_data = false;
        } else if upper.starts_with("SCALARS") {
            if tokens.len() < 3 {
                bail!("SCALARS line malformed: '{}'", line);
            }
            let name = tokens[1].to_string();
            let ty = LegacyType::parse(tokens[2])
                .with_context(|| format!("bad SCALARS type in '{line}'"))?;
            let ncomp: usize = match tokens.get(3) {
                Some(t) => t
                    .parse()
                    .with_context(|| format!("bad SCALARS numComp in '{line}'"))?,
                None => 1,
            };
            pending_scalars = Some((name, ty, ncomp, in_point_data));
        } else if upper.starts_with("VECTORS") {
            if tokens.len() < 2 {
                bail!("VECTORS line malformed: '{}'", line);
            }
            let ty = LegacyType::parse_or_float(tokens.get(2))?;
            pending_vectors = Some((tokens[1].to_string(), ty, in_point_data));
        } else if upper.starts_with("NORMALS") {
            if tokens.len() < 2 {
                bail!("NORMALS line malformed: '{}'", line);
            }
            let ty = LegacyType::parse_or_float(tokens.get(2))?;
            pending_normals = Some((tokens[1].to_string(), ty, in_point_data));
        } else if upper.starts_with("LOOKUP_TABLE") {
            // Standalone LOOKUP_TABLE outside SCALARS context: skip.
        }
        // Unknown lines are skipped for forward compatibility.
    }

    Ok(poly)
}

// ── Internal helpers ──────────────────────────────────────────────────────────

/// Parse a cell section (POLYGONS, LINES, VERTICES, or TRIANGLE_STRIPS).
///
/// `tokens` is the already-parsed keyword line: `[KEYWORD, n_cells, total_size]`
/// in the 4.2 layout, or `[KEYWORD, n_offsets, n_conn]` when `v51`.
fn read_cell_section(
    reader: &mut dyn BufRead,
    tokens: &[&str],
    binary: bool,
    v51: bool,
) -> Result<gaia::domain::topology::PackedRows<u32>> {
    if tokens.len() < 3 {
        bail!("cell section header malformed: {:?}", tokens);
    }
    let n_cells: usize = tokens[1]
        .parse()
        .with_context(|| "bad cell section count")?;
    let total_size: usize = tokens[2]
        .parse()
        .with_context(|| "bad cell section total_size")?;

    if v51 {
        return read_cells_v51(reader, binary, n_cells, total_size);
    }
    if binary {
        parse_cells_from_ints(&read_binary_be::<i32>(reader, total_size, "i32")?, n_cells)
    } else {
        parse_cells_from_ints(&read_ascii::<i32>(reader, total_size, "i32")?, n_cells)
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────
#[cfg(test)]
#[path = "tests_reader.rs"]
mod tests;
