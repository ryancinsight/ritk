//! Decode directly into dedicated VTK points, packed triangles and cell normals.

use crate::domain::vtk_data_object::{AttributeArray, VtkPolyData};
use anyhow::{ensure, Context, Result};
use gaia::domain::topology::PackedRows;
use gaia::infrastructure::io::stl::facet::{self, Ascii, Facet};
use std::io::{BufRead, BufReader, Cursor, Seek};
use std::path::Path;

/// Read a whole STL file. Coincident points remain distinct and normals are
/// retained verbatim, including nonfinite normal components. Vertices must
/// be finite. Binary attribute words have no standard VTK mapping.
pub fn read_stl_mesh(path: impl AsRef<Path>) -> Result<VtkPolyData> {
    read_stl_mesh_with_report(path).map(|(poly, _)| poly)
}

/// Unmapped payload in the source STL.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub struct StlReadReport {
    /// Number of nonzero binary attribute words omitted from VTK cell data.
    pub nonzero_attribute_words: usize,
}

/// As [`read_stl_mesh`], also accounting for discarded binary attributes.
pub fn read_stl_mesh_with_report(path: impl AsRef<Path>) -> Result<(VtkPolyData, StlReadReport)> {
    let path = path.as_ref();
    let file = std::fs::File::open(path)
        .with_context(|| format!("opening STL file {}", path.display()))?;
    let len = file.metadata()?.len();
    let capacity = if len >= 102_400 { 64_000 } else { 32_000 };
    decode(BufReader::with_capacity(capacity, file), len)
        .with_context(|| format!("reading STL file {}", path.display()))
}

pub(crate) fn parse_stl(bytes: &[u8]) -> Result<VtkPolyData> {
    decode(Cursor::new(bytes), bytes.len() as u64).map(|(poly, _)| poly)
}

fn decode(mut input: impl BufRead + Seek, len: u64) -> Result<(VtkPolyData, StlReadReport)> {
    // Reuse the first buffered read for the common exact-size case.
    // A short first read or padded binary falls back to the seekable probe.
    let count = if let Some(n) = facet::binary_count(input.fill_buf()?, len) {
        input.consume(84);
        Some(n)
    } else if len >= 84 {
        facet::probe(&mut input, true)?
    } else {
        None
    };
    let n = count.unwrap_or_default() as usize;
    let corners = n.checked_mul(3).context("STL connectivity overflow")?;
    ensure!(
        u32::try_from(corners).is_ok(),
        "STL point index exceeds u32"
    );
    let mut points = Vec::new();
    let mut normals = Vec::new();
    points.try_reserve_exact(corners)?;
    normals.try_reserve_exact(n)?;
    let mut report = StlReadReport::default();
    if let Some(count) = count {
        // The probe verified the exact count before either reservation.
        facet::read_buffered_records(&mut input, count, |f| -> Result<()> {
            points.extend_from_slice(&f.vertices);
            normals.push(f.normal);
            report.nonzero_attribute_words += usize::from(f.attribute != 0);
            Ok(())
        })?;
    } else {
        facet::read_ascii(&mut input, Ascii::Stored, |f: Facet<f32>| -> Result<()> {
            ensure!(
                points.len() <= u32::MAX as usize - 3,
                "STL point index exceeds u32"
            );
            points.try_reserve(3)?;
            normals.try_reserve(1)?;
            points.extend_from_slice(&f.vertices);
            normals.push(f.normal);
            Ok(())
        })?;
    }
    // All corners are independent. Populate both final packed arrays in
    // contiguous passes, with no per-facet growth or temporary row vectors.
    let mut offsets = Vec::new();
    offsets.try_reserve_exact(normals.len() + 1)?;
    offsets.extend((0..=normals.len()).map(|i| 3 * i));
    let mut indices = Vec::new();
    indices.try_reserve_exact(points.len())?;
    indices.extend(0..u32::try_from(points.len())?);
    let mut poly = VtkPolyData {
        points,
        polygons: PackedRows::try_from_parts(offsets, indices)?,
        ..Default::default()
    };
    if !normals.is_empty() {
        poly.cell_data.insert(
            "Normals".into(),
            AttributeArray::Normals { values: normals },
        );
    }
    Ok((poly, report))
}
