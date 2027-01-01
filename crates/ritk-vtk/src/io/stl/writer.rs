//! Validate VTK topology before file creation, then stream borrowed triangles.
//! No normal synthesis. Missing normal entries use zero, as in the original writer.

use crate::domain::vtk_data_object::{AttributeArray, VtkPolyData};
use anyhow::{ensure, Context, Result};
use gaia::domain::core::error::MeshResult;
use gaia::infrastructure::io::stl::facet::{self, Facet};
use std::io::{BufWriter, Write};
use std::path::Path;

/// Write a binary STL file. Non-triangles, invalid indices or nonfinite points
/// fail before file creation. An I/O failure may leave a partial file.
pub fn write_stl_binary(path: impl AsRef<Path>, poly: &VtkPolyData) -> Result<()> {
    let mesh = Triangles::new(poly)?;
    u32::try_from(poly.polygons.len()).context("STL facet count exceeds u32")?;
    // Amortize file writes on large triangle soups. Keep small exports cheap.
    let capacity = if poly.polygons.len() >= 256 {
        64 * 1024
    } else {
        8192
    };
    mesh.binary(&mut BufWriter::with_capacity(
        capacity,
        std::fs::File::create(path)?,
    ))
}

/// Write an ASCII STL file with the same validation as [`write_stl_binary`].
pub fn write_stl_ascii(path: impl AsRef<Path>, poly: &VtkPolyData) -> Result<()> {
    let mesh = Triangles::new(poly)?;
    mesh.ascii(&mut BufWriter::new(std::fs::File::create(path)?))
}

struct Triangles<'a> {
    poly: &'a VtkPolyData,
    consecutive: bool,
}

impl<'a> Triangles<'a> {
    fn new(poly: &'a VtkPolyData) -> Result<Self> {
        ensure!(
            poly.vertices.is_empty() && poly.lines.is_empty() && poly.triangle_strips.is_empty(),
            "STL requires triangle polygons only"
        );
        // Check densely used point arrays in contiguous, vectorizable passes.
        // Nonfinite unused points are legal. Fall back to per-reference checks
        // for those inputs, sparse exports and precise error locations.
        let ids = poly.polygons.values();
        if ids.len() >= poly.points.len()
            && poly
                .polygons
                .offsets()
                .iter()
                .enumerate()
                .map(|(i, &v)| v == i * 3)
                .fold(true, std::ops::BitAnd::bitand)
            && poly
                .points
                .as_flattened()
                .iter()
                .map(|v| v.is_finite())
                .fold(true, std::ops::BitAnd::bitand)
        {
            let consecutive = ids.len() == poly.points.len()
                && ids
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| v as usize == i)
                    .fold(true, std::ops::BitAnd::bitand);
            if consecutive
                || ids
                    .iter()
                    .map(|&v| (v as usize) < poly.points.len())
                    .fold(true, std::ops::BitAnd::bitand)
            {
                return Ok(Self { poly, consecutive });
            }
        }
        for (i, row) in poly.polygons.iter().enumerate() {
            ensure!(
                row.len() == 3,
                "polygon {i} has {} vertices; STL requires exactly 3 (triangle)",
                row.len()
            );
            for &id in row {
                let point = poly
                    .points
                    .get(id as usize)
                    .with_context(|| format!("polygon {i}: invalid point {id}"))?;
                ensure!(
                    point[0].is_finite() & point[1].is_finite() & point[2].is_finite(),
                    "polygon {i}: nonfinite point {id}"
                );
            }
        }
        Ok(Self {
            poly,
            consecutive: false,
        })
    }

    fn facets(&self) -> impl Iterator<Item = MeshResult<Facet<f32>>> + '_ {
        let poly = self.poly;
        let normals = match poly.cell_data.get("Normals") {
            Some(AttributeArray::Normals { values }) => values.as_slice(),
            _ => &[],
        };
        // Validation proved every packed row has exactly three entries.
        poly.polygons
            .values()
            .as_chunks::<3>()
            .0
            .iter()
            .enumerate()
            .map(move |(i, row)| {
                Ok(Facet {
                    normal: normals.get(i).copied().unwrap_or([0.0; 3]),
                    vertices: if self.consecutive {
                        poly.points.as_chunks::<3>().0[i]
                    } else {
                        row.map(|id| poly.points[id as usize])
                    },
                    attribute: 0,
                })
            })
    }

    fn binary(&self, w: &mut impl Write) -> Result<()> {
        let mut header = [b' '; 80];
        let tag = b"RITK binary STL";
        header[..tag.len()].copy_from_slice(tag);
        facet::write_binary(w, &header, self.poly.polygons.len(), self.facets())?;
        w.flush()?;
        Ok(())
    }

    fn ascii(&self, w: &mut impl Write) -> Result<()> {
        facet::write_ascii(w, "ritk", self.facets())?;
        w.flush()?;
        Ok(())
    }
}

#[cfg(test)]
pub(super) fn write_stl_binary_to_writer(w: &mut impl Write, poly: &VtkPolyData) -> Result<()> {
    Triangles::new(poly)?.binary(w)
}

#[cfg(test)]
pub(super) fn write_stl_ascii_to_writer(w: &mut impl Write, poly: &VtkPolyData) -> Result<()> {
    Triangles::new(poly)?.ascii(w)
}
