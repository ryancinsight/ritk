//! Canonical mesh type for surface-extraction filters.
//!
//! # SSOT
//! `Mesh` is a type alias for [`gaia::IndexedMesh<f64>`], the indexed
//! triangle surface mesh from the `gaia` crate. `MarchingCubesFilter` gives one vertex
//! per cut grid edge. A mesh built with [`MeshBuilder`] merges vertices closer than
//! 1e-4 mm as they are inserted.
//!
//! # Invariants (enforced by gaia)
//! - `face_count()` counts fully-inserted triangles.
//! - `is_watertight()` reports manifold + closed-surface status.

/// Canonical watertight indexed surface mesh backed by [`gaia::IndexedMesh<f64>`].
///
/// Coordinates follow the medical-imaging convention: `[x, y, z]` in physical
/// millimetres, where x = column axis, y = row axis, z = slice axis.
pub type Mesh = gaia::IndexedMesh<f64>;

/// Re-export `MeshBuilder` for consumers that need low-level triangle construction.
pub use gaia::MeshBuilder;
