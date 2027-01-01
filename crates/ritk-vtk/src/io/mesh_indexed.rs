//! Gaia-native mesh I/O: read/write [`gaia::IndexedMesh`] directly.
//!
//! These functions delegate to `gaia::infrastructure::io::{stl,obj,ply,gltf_export}`
//! to produce or consume welded, topologically-consistent [`IndexedMesh<f64>`]
//! values. They complement the [`VtkPolyData`]-based functions in the sibling
//! `stl`, `obj`, `ply`, and `gltf` modules, which are retained for VTK
//! interchange compatibility.
//!
//! # When to use each surface
//!
//! | Surface | Output type | Welding | Use case |
//! |---------|-------------|---------|----------|
//! | `read_stl_mesh` | `VtkPolyData` | None (triangle soup) | VTK pipeline, Paraview |
//! | `read_stl_indexed` | `IndexedMesh` | Yes (VertexPool) | CSG booleans, quality analysis |
//! | `write_stl_binary` | consumes `VtkPolyData` | N/A | VTK round-trip |
//! | `write_indexed_stl_binary` | consumes `IndexedMesh` | N/A | Gaia mesh export |
//!
//! [`VtkPolyData`]: crate::domain::VtkPolyData

use std::path::Path;

use anyhow::{Context, Result};
use gaia::IndexedMesh;

// ── STL ───────────────────────────────────────────────────────────────────────

/// Read an STL file (ASCII or binary) into a welded [`IndexedMesh<f64>`].
///
/// Auto-detects format from the binary-size invariant.  Vertices are welded
/// via gaia's `VertexPool` (default distance 1e-4 mm).
pub fn read_stl_indexed(path: impl AsRef<Path>) -> Result<IndexedMesh> {
    let path = path.as_ref();
    let file = std::fs::File::open(path)
        .with_context(|| format!("opening STL file {}", path.display()))?;
    read_indexed_facets(file).with_context(|| format!("reading STL file {}", path.display()))
}

fn read_indexed_facets(mut file: std::fs::File) -> Result<IndexedMesh> {
    use gaia::domain::core::index::RegionId;
    use gaia::infrastructure::io::stl;
    use gaia::infrastructure::storage::vertex_pool::DEFAULT_MESH_CELL_SIZE;
    use std::io::Seek;

    let Some(count) = stl::facet::probe(&mut file, false)? else {
        let mut mesh = IndexedMesh::new();
        stl::read_ascii_stl(file, &mut mesh.vertices, &mut mesh.faces, RegionId::new(0))?;
        return Ok(mesh);
    };
    // Only reserve after Gaia confirms the exact file length. Cap the initial
    // capacity even for sparse files. The final number of welded vertices
    // is unknown. Use IndexedMesh::new's tolerance, never snap rounding.
    let faces = (count as usize).min(65_536);
    let mut mesh = IndexedMesh::with_capacity_and_tolerance(
        faces.min(8192),
        faces,
        0,
        DEFAULT_MESH_CELL_SIZE,
        DEFAULT_MESH_CELL_SIZE,
    );
    file.rewind()?;
    let actual = stl::read_binary_stl(file, &mut mesh.vertices, &mut mesh.faces, RegionId::new(0))?;
    anyhow::ensure!(actual == count as usize, "STL count changed during read");
    Ok(mesh)
}

/// Write an [`IndexedMesh`] as binary STL (little-endian, compact).
pub fn write_indexed_stl_binary(path: impl AsRef<Path>, mesh: &IndexedMesh) -> Result<()> {
    let path = path.as_ref();
    gaia::infrastructure::io::stl::write_binary_file(mesh, path)
        .with_context(|| format!("writing binary STL file {}", path.display()))
}

/// Write an [`IndexedMesh`] as ASCII STL.
pub fn write_indexed_stl_ascii(
    path: impl AsRef<Path>,
    name: &str,
    mesh: &IndexedMesh,
) -> Result<()> {
    let path = path.as_ref();
    use std::io::{BufWriter, Write};
    let file = std::fs::File::create(path)
        .with_context(|| format!("creating STL file {}", path.display()))?;
    let mut writer = BufWriter::new(file);
    gaia::infrastructure::io::stl::write_stl_ascii(&mut writer, name, mesh)
        .with_context(|| format!("writing ASCII STL file {}", path.display()))?;
    writer
        .flush()
        .with_context(|| format!("flushing ASCII STL file {}", path.display()))
}

// ── OBJ ───────────────────────────────────────────────────────────────────────

/// Read a Wavefront OBJ file into an [`IndexedMesh<f64>`].
///
/// The mesh has the vertices of the file, in its order. A file that repeats a vertex
/// for every face gives faces that share no edges;
/// `gaia::application::csg::reconstruct::reconstruct_mesh` joins them. Polygons with more than
/// three vertices are cut into triangles that cover them.
pub fn read_obj_indexed(path: impl AsRef<Path>) -> Result<IndexedMesh> {
    let path = path.as_ref();
    let file = std::fs::File::open(path)
        .with_context(|| format!("opening OBJ file {}", path.display()))?;
    gaia::infrastructure::io::obj::read_obj(file).map_err(|e| anyhow::anyhow!("{}", e))
}

/// Write an [`IndexedMesh`] as Wavefront OBJ.
///
/// Emits `v` (position), `vn` (normal), and `f` (face) records with
/// 1-based indices per the OBJ specification.
pub fn write_indexed_obj(path: impl AsRef<Path>, mesh: &IndexedMesh) -> Result<()> {
    let path = path.as_ref();
    let mut file = std::fs::File::create(path)
        .with_context(|| format!("creating OBJ file {}", path.display()))?;
    gaia::infrastructure::io::obj::write_obj(&mut file, mesh).map_err(|e| anyhow::anyhow!("{}", e))
}

// ── PLY ───────────────────────────────────────────────────────────────────────

/// Read an ASCII PLY file into an [`IndexedMesh<f64>`].
///
/// The mesh has the vertices of the file, as for [`read_obj_indexed`].
pub fn read_ply_indexed(path: impl AsRef<Path>) -> Result<IndexedMesh> {
    let path = path.as_ref();
    let file = std::fs::File::open(path)
        .with_context(|| format!("opening PLY file {}", path.display()))?;
    gaia::infrastructure::io::ply::read_ply(file).map_err(|e| anyhow::anyhow!("{}", e))
}

/// Write an [`IndexedMesh`] as ASCII PLY.
///
/// Emits vertex positions, normals, and triangular face records.
pub fn write_indexed_ply(path: impl AsRef<Path>, mesh: &IndexedMesh) -> Result<()> {
    let path = path.as_ref();
    let mut file = std::fs::File::create(path)
        .with_context(|| format!("creating PLY file {}", path.display()))?;
    gaia::infrastructure::io::ply::write_ply(&mut file, mesh).map_err(|e| anyhow::anyhow!("{}", e))
}

// ── glTF 2.0 ─────────────────────────────────────────────────────────────────

/// Write an [`IndexedMesh`] as a glTF 2.0 Binary (`.glb`) file.
///
/// glTF states distances in metres, so coordinates are converted to them from the
/// unit of the mesh, which is the millimetre unless it was declared otherwise.
///
/// Produces a self-contained GLB with one mesh primitive containing
/// `POSITION` and `NORMAL` accessors (both `f32`) and a `u32` index buffer.
pub fn write_indexed_glb(path: impl AsRef<Path>, mesh: &IndexedMesh) -> Result<()> {
    let path = path.as_ref();
    let mut file = std::fs::File::create(path)
        .with_context(|| format!("creating GLB file {}", path.display()))?;
    gaia::infrastructure::io::gltf_export::write_glb(&mut file, mesh)
        .map_err(|e| anyhow::anyhow!("{}", e))
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
#[path = "tests_mesh_indexed.rs"]
mod tests;
