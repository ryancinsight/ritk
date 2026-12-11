//! VTK legacy UNSTRUCTURED_GRID reader/writer.
//!
//! Unstructured grid G = (V, C, T, A_P, A_C):
//! - V subset R^3, |V| = n_points
//! - C: cells (point index lists), |C| = n_cells
//! - T: VTK cell type codes, |T| = n_cells
//! - Invariants: |C|==|T|, all indices in [0, n_points).
//!
//! Reference: VTK File Formats (legacy) section 4.5, Kitware Inc.
//!
//! Version 5.x files (the `vtkDataWriter` default since VTK 9.1) store
//! `CELLS nOffsets nConn` as typed `OFFSETS`/`CONNECTIVITY` arrays; older
//! files use `[count, ids…]` records. BINARY attribute and point arrays are
//! decoded by their declared type and widened to `f32`.

use crate::domain::vtk_data_object::{AttributeArray, VtkCellType, VtkUnstructuredGrid};
use crate::io::legacy_write_attribute::write_attribute_legacy;
use crate::io::read_helpers::{
    legacy_major_version, parse_cells_from_ints, read_binary_be, read_cells_v51, read_line,
    read_typed_f32, LegacyType,
};
use anyhow::{anyhow, bail, Context, Result};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

/// Read a VTK legacy UNSTRUCTURED_GRID file from disk.
pub fn read_vtk_unstructured_grid<P: AsRef<Path>>(path: P) -> Result<VtkUnstructuredGrid> {
    let path = path.as_ref();
    let file = std::fs::File::open(path)
        .with_context(|| format!("cannot open VTK unstructured grid: {}", path.display()))?;
    let mut reader = BufReader::new(file);
    parse_unstructured_grid(&mut reader)
}

/// Write a VtkUnstructuredGrid to a VTK legacy ASCII file.
/// Returns Err immediately if grid.validate() fails.
pub fn write_vtk_unstructured_grid<P: AsRef<Path>>(
    path: P,
    grid: &VtkUnstructuredGrid,
) -> Result<()> {
    grid.validate().map_err(|e| anyhow!("{}", e))?;
    let path = path.as_ref();
    let file = std::fs::File::create(path)
        .with_context(|| format!("cannot create VTK unstructured grid: {}", path.display()))?;
    let mut w = BufWriter::new(file);
    write_unstructured_grid(&mut w, grid)
}

/// Multiply a header-declared element count by a per-element factor.
///
/// Every count in the legacy format comes from an ASCII header line, so
/// `count * factor` is caller-controlled: without the check a crafted `POINTS`
/// line overflows `usize` before the bounded readers ever see the value.
fn checked_scaled(count: usize, factor: usize, section: &str) -> Result<usize> {
    count.checked_mul(factor).with_context(|| {
        format!("VTK legacy {section} count {count} overflows usize scaled by {factor}")
    })
}

fn parse_unstructured_grid(reader: &mut dyn BufRead) -> Result<VtkUnstructuredGrid> {
    let line1 = read_line(reader)?.with_context(|| "EOF before version line")?;
    if !line1.starts_with("# vtk DataFile Version") {
        bail!("not a VTK legacy file: {}", line1);
    }

    let v51 = legacy_major_version(&line1) >= 5;
    let _desc = read_line(reader)?.with_context(|| "EOF before description")?;

    let enc_line = read_line(reader)?.with_context(|| "EOF before encoding")?;
    let binary = match enc_line.to_ascii_uppercase().trim() {
        "ASCII" => false,
        "BINARY" => true,
        other => bail!("unsupported encoding: {}", other),
    };

    let ds_line = read_line(reader)?.with_context(|| "EOF before DATASET")?;
    if !ds_line.to_ascii_uppercase().contains("UNSTRUCTURED_GRID") {
        bail!("expected DATASET UNSTRUCTURED_GRID, got: {}", ds_line);
    }

    let mut grid = VtkUnstructuredGrid::default();
    let mut in_point_data = false;
    let mut pd_n: usize = 0;
    let mut cd_n: usize = 0;
    let mut psc: Option<(String, LegacyType, usize, bool)> = None;
    let mut pvc: Option<(String, LegacyType, bool)> = None;
    let mut pnc: Option<(String, LegacyType, bool)> = None;

    loop {
        if let Some((nm, ty, nc, ip)) = psc.take() {
            let lt = read_line(reader)?.with_context(|| "EOF for LOOKUP_TABLE")?;
            if !lt.to_ascii_uppercase().starts_with("LOOKUP_TABLE") {
                bail!("expected LOOKUP_TABLE, got: {}", lt);
            }
            let n = checked_scaled(if ip { pd_n } else { cd_n }, nc, "SCALARS")?;
            let vals = read_typed_f32(reader, binary, ty, n, "SCALARS")?;
            let arr = AttributeArray::Scalars {
                values: vals,
                num_components: nc,
            };
            if ip {
                grid.point_data.insert(nm, arr);
            } else {
                grid.cell_data.insert(nm, arr);
            }
            continue;
        }

        if let Some((nm, ty, ip)) = pvc.take() {
            let n = checked_scaled(if ip { pd_n } else { cd_n }, 3, "VECTORS")?;
            let flat = read_typed_f32(reader, binary, ty, n, "VECTORS/NORMALS")?;
            let v: Vec<[f32; 3]> = flat.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
            if ip {
                grid.point_data
                    .insert(nm, AttributeArray::Vectors { values: v });
            } else {
                grid.cell_data
                    .insert(nm, AttributeArray::Vectors { values: v });
            }
            continue;
        }

        if let Some((nm, ty, ip)) = pnc.take() {
            let n = checked_scaled(if ip { pd_n } else { cd_n }, 3, "NORMALS")?;
            let flat = read_typed_f32(reader, binary, ty, n, "VECTORS/NORMALS")?;
            let v: Vec<[f32; 3]> = flat.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
            if ip {
                grid.point_data
                    .insert(nm, AttributeArray::Normals { values: v });
            } else {
                grid.cell_data
                    .insert(nm, AttributeArray::Normals { values: v });
            }
            continue;
        }

        let line = match read_line(reader)? {
            Some(l) => l,
            None => break,
        };
        let upper = line.to_ascii_uppercase();
        let toks: Vec<&str> = line.split_whitespace().collect();
        if toks.is_empty() {
            continue;
        }

        if upper.starts_with("POINTS") {
            let n: usize = checked_scaled(
                toks[1].parse().with_context(|| "bad POINTS count")?,
                3,
                "POINTS",
            )?;
            let ty = LegacyType::parse_or_float(toks.get(2))?;
            let r = read_typed_f32(reader, binary, ty, n, "POINTS")?;
            grid.points = r.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
        } else if upper.starts_with("CELLS") {
            if toks.len() < 3 {
                bail!("CELLS line malformed: {}", line);
            }
            let nc: usize = toks[1].parse().with_context(|| "bad CELLS count")?;
            let sz: usize = toks[2].parse().with_context(|| "bad CELLS size")?;
            grid.cells = if v51 {
                // VTK 5.1: `CELLS nOffsets nConn` + OFFSETS/CONNECTIVITY.
                read_cells_v51(reader, binary, nc, sz)?
            } else if binary {
                parse_cells_from_ints(&read_binary_be::<i32>(reader, sz, "i32")?, nc)?
            } else {
                // `nc` is a claim from the header line, not a fact about the
                // file, so nothing is reserved from it: `with_capacity(nc)` let
                // a short file demand tens of gigabytes before a single cell was
                // read. The vector grows as lines genuinely arrive, which bounds
                // it by the input — each iteration consumes a line, so EOF ends
                // the loop.
                let mut cells = Vec::new();
                for cell_idx in 0..nc {
                    let cl = read_line(reader)?.with_context(|| "EOF CELLS")?;
                    let p: Vec<&str> = cl.split_whitespace().collect();
                    let cnt: usize = p[0].parse().with_context(|| format!("bad count: {}", cl))?;
                    if p.len() < 1 + cnt {
                        bail!("short cell: {}", cl);
                    }
                    let mut cell = Vec::with_capacity(cnt);
                    for index_pos in 0..cnt {
                        let value = p[1 + index_pos].parse::<u32>().with_context(|| {
                            format!(
                                "bad CELLS point index at cell {cell_idx}, position {index_pos}: {}",
                                p[1 + index_pos]
                            )
                        })?;
                        cell.push(value);
                    }
                    cells.push(cell);
                }
                cells
            };
        } else if upper.starts_with("CELL_TYPES") {
            let n: usize = toks[1].parse().with_context(|| "bad CELL_TYPES count")?;
            grid.cell_types = if binary {
                read_binary_be::<i32>(reader, n, "i32")?
                    .iter()
                    .map(|&v| {
                        VtkCellType::try_from(v as u8).unwrap_or_else(|_| {
                            tracing::warn!(
                                code = v,
                                "unknown VTK cell type code; mapped to Vertex"
                            );
                            VtkCellType::Vertex
                        })
                    })
                    .collect()
            } else {
                // Same length-field reasoning as `CELLS`: `n` is a header claim,
                // so the vector grows from the lines that actually arrive.
                let mut t = Vec::new();
                for _ in 0..n {
                    let tl = read_line(reader)?.with_context(|| "EOF CELL_TYPES")?;
                    let code: i32 = tl
                        .trim()
                        .parse()
                        .with_context(|| format!("bad type: {}", tl.trim()))?;
                    t.push(VtkCellType::try_from(code as u8).unwrap_or_else(|_| {
                        tracing::warn!(code, "unknown VTK cell type code; mapped to Vertex");
                        VtkCellType::Vertex
                    }));
                }
                t
            };
        } else if upper.starts_with("POINT_DATA") {
            pd_n = toks.get(1).and_then(|s| s.parse().ok()).unwrap_or(0);
            in_point_data = true;
        } else if upper.starts_with("CELL_DATA") {
            cd_n = toks.get(1).and_then(|s| s.parse().ok()).unwrap_or(0);
            in_point_data = false;
        } else if upper.starts_with("SCALARS") {
            if toks.len() < 3 {
                bail!("SCALARS malformed: {}", line);
            }
            let ty = LegacyType::parse(toks[2])
                .with_context(|| format!("bad SCALARS type in '{line}'"))?;
            let ncomp: usize = match toks.get(3) {
                Some(t) => t
                    .parse()
                    .with_context(|| format!("bad SCALARS numComp in '{line}'"))?,
                None => 1,
            };
            psc = Some((toks[1].to_string(), ty, ncomp, in_point_data));
        } else if upper.starts_with("VECTORS") {
            if toks.len() < 2 {
                bail!("VECTORS malformed: {}", line);
            }
            let ty = LegacyType::parse_or_float(toks.get(2))?;
            pvc = Some((toks[1].to_string(), ty, in_point_data));
        } else if upper.starts_with("NORMALS") {
            if toks.len() < 2 {
                bail!("NORMALS malformed: {}", line);
            }
            let ty = LegacyType::parse_or_float(toks.get(2))?;
            pnc = Some((toks[1].to_string(), ty, in_point_data));
        }
        // Unknown keywords silently skipped for forward compatibility.
    }

    grid.validate().map_err(|e| anyhow!("{}", e))?;
    Ok(grid)
}

fn write_unstructured_grid(w: &mut dyn Write, grid: &VtkUnstructuredGrid) -> Result<()> {
    let np = grid.n_points();
    let nc = grid.n_cells();

    writeln!(w, "# vtk DataFile Version 3.0")?;
    writeln!(w, "RITK exported unstructured grid")?;
    writeln!(w, "ASCII")?;
    writeln!(w, "DATASET UNSTRUCTURED_GRID")?;

    writeln!(w, "POINTS {} float", np)?;
    for [x, y, z] in &grid.points {
        writeln!(w, "{} {} {}", x, y, z)?;
    }

    let sz = grid
        .cells
        .len()
        .checked_add(grid.cells.values().len())
        .context("cell section size overflow")?;
    writeln!(w, "CELLS {} {}", nc, sz)?;
    for cell in &grid.cells {
        write!(
            w,
            "{}",
            i32::try_from(cell.len()).context("legacy cell length exceeds i32")?
        )?;
        for index in cell {
            write!(
                w,
                " {}",
                i32::try_from(*index).context("legacy index exceeds i32")?
            )?;
        }
        writeln!(w)?;
    }

    writeln!(w, "CELL_TYPES {}", nc)?;
    for t in &grid.cell_types {
        writeln!(w, "{}", u8::from(*t))?;
    }

    if !grid.point_data.is_empty() {
        writeln!(w, "POINT_DATA {}", np)?;
        for (name, attr) in &grid.point_data {
            write_attribute_legacy(w, name, attr)?;
        }
    }

    if !grid.cell_data.is_empty() {
        writeln!(w, "CELL_DATA {}", nc)?;
        for (name, attr) in &grid.cell_data {
            write_attribute_legacy(w, name, attr)?;
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests;
