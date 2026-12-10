//! Marching Cubes isosurface extraction.
//!
//! # Algorithm
//! Lorensen, W.E. & Cline, H.E. (1987). Marching Cubes: A High Resolution 3D Surface
//! Construction Algorithm. SIGGRAPH '87 Proceedings, pp. 163–169.
//!
//! For each axis-aligned voxel cube, the 256-entry edge table maps the binary
//! above/below-isovalue pattern of the 8 corners to the 12-bit mask of cut edges.
//! The triangle table maps the same index to up to 5 triangles (15 edge-index slots,
//! −1 terminated). Vertex positions are computed by linear interpolation along each
//! cut edge between the two corner physical positions.
//!
//! # Coordinate convention
//! Vertices are emitted in physical mm space `[x, y, z]` as
//!
//! ```text
//! vertex = origin + direction · (spacing ⊙ [ix, iy, iz])
//! ```
//!
//! where `(ix, iy, iz)` is the interpolated fractional voxel position on the cut
//! edge. With the default identity `direction` this reduces to the axis-aligned
//! form `x = origin[0] + ix * spacing[0]`, and so on per axis.
//!
//! Both `spacing` and the *columns* of `direction` are indexed in
//! `(ix, iy, iz)` order — the reverse of [`ritk_image::Image`], whose `spacing`
//! and direction columns are indexed by tensor axis with axis 0 the
//! slowest-varying. See [`MarchingCubesFilter::with_direction`] for the
//! conversion a caller holding an `Image` must apply.
//!
//! # Mesh orientation
//! Triangle winding follows the Lorensen convention: the right-hand normal of every
//! triangle, in physical space, faces away from the interior (above-isovalue)
//! region, so a closed surface around a bright object has positive signed volume.
//! This holds for mirrored direction matrices (`det < 0`) too.
//!
//! # Output
//! Triangle vertices are fed into [`gaia::MeshBuilder`] which performs spatial-hash
//! vertex welding (1e-4 mm tolerance) and returns a deduplicated [`gaia::IndexedMesh`].
//! Emission is streamed directly into the builder (no temporary global soup buffer),
//! reducing peak memory to O(1) additional storage per active cube.

use ritk_spatial::{Direction, Point, Vector};

use super::mesh::{Mesh, MeshBuilder};

/// Marching Cubes isosurface extractor.
///
/// # Invariants
/// - `isovalue` must be finite.
/// - `spacing` components must all be strictly positive.
#[derive(Debug, Clone)]
pub struct MarchingCubesFilter {
    /// Isosurface threshold value.
    ///
    /// Voxels with value > isovalue are considered "inside" (above the surface).
    pub isovalue: f32,
    /// Physical origin of the first voxel in mm, in LPS component order.
    pub origin: Point<3>,
    /// Voxel spacing `[sx, sy, sz]` in mm, indexed in `(ix, iy, iz)` order.
    pub spacing: [f64; 3],
    /// Direction cosines mapping the scaled index offset into physical space.
    ///
    /// Column `j` is the physical direction of index axis `j` in `(ix, iy, iz)`
    /// order, so column 0 is the direction the `ix` axis advances along. The
    /// identity — the default — yields an axis-aligned volume.
    pub direction: Direction<3>,
}

impl Default for MarchingCubesFilter {
    fn default() -> Self {
        Self {
            isovalue: 0.5,
            origin: Point::origin(),
            spacing: [1.0; 3],
            direction: Direction::identity(),
        }
    }
}

impl MarchingCubesFilter {
    /// Construct with `isovalue = 0.5`, unit spacing, zero origin.
    ///
    /// This default is appropriate for binary label maps where foreground = 1 and
    /// background = 0.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the isovalue. Must be finite.
    pub fn with_isovalue(mut self, isovalue: f32) -> Self {
        self.isovalue = isovalue;
        self
    }

    /// Set the physical origin of voxel (0, 0, 0) in mm.
    pub fn with_origin(mut self, origin: impl Into<Point<3>>) -> Self {
        self.origin = origin.into();
        self
    }

    /// Set voxel spacing in mm. All components must be > 0.
    ///
    /// # Panics
    /// Panics in debug mode if any spacing component is non-positive.
    pub fn with_spacing(mut self, spacing: [f64; 3]) -> Self {
        debug_assert!(
            spacing.iter().all(|&s| s > 0.0),
            "all spacing components must be strictly positive"
        );
        self.spacing = spacing;
        self
    }

    /// Set the direction cosines of the volume.
    ///
    /// Column `j` must be the physical direction of index axis `j` in
    /// `(ix, iy, iz)` order. A caller holding a [`ritk_image::Image`] must
    /// **reverse the column order**, because an `Image` indexes its direction
    /// columns and its spacing by tensor axis with axis 0 the slowest-varying:
    ///
    /// ```text
    /// filter_spacing[k]      == image.spacing()[2 - k]
    /// filter_direction[(r,k)] == image.direction()[(r, 2 - k)]
    /// ```
    ///
    /// Passing an `Image` direction unreversed transposes the x and z axes of
    /// the emitted mesh.
    #[must_use]
    pub fn with_direction(mut self, direction: Direction<3>) -> Self {
        self.direction = direction;
        self
    }

    /// Extract the isosurface from a 3D scalar volume.
    ///
    /// # Parameters
    /// - `data`: flat row-major buffer of length `shape[0]*shape[1]*shape[2]`
    ///   where index `(iz, iy, ix)` maps to `iz*shape[1]*shape[2] + iy*shape[2] + ix`.
    /// - `shape`: `[nz, ny, nx]`.
    ///
    /// # Returns
    /// A welded, deduplicated [`Mesh`] (`gaia::IndexedMesh<f64>`) in physical mm
    /// coordinates. Returns an empty mesh if `shape` is degenerate (any dimension < 2)
    /// or if no cube contains a surface crossing.
    ///
    /// Triangle vertices from marching cubes are streamed directly into
    /// [`MeshBuilder`] via per-triangle `vertex()`/`triangle()` insertion.
    /// `MeshBuilder` performs spatial-hash vertex welding (1e-4 mm tolerance),
    /// yielding a shared-vertex representation suitable for watertight checking and CSG.
    pub fn extract(&self, data: &[f32], shape: [usize; 3]) -> Mesh {
        let [nz, ny, nx] = shape;
        if nz < 2 || ny < 2 || nx < 2 {
            return MeshBuilder::new().build();
        }
        debug_assert_eq!(
            data.len(),
            nz * ny * nx,
            "data length must equal shape[0]*shape[1]*shape[2]"
        );

        let stride_z = ny * nx;
        let stride_y = nx;
        let iso = self.isovalue;

        // Vertex offset for each of the 8 cube corners: (dz, dy, dx)
        const CORNERS: [[usize; 3]; 8] = [
            [0, 0, 0], // 0
            [0, 0, 1], // 1
            [0, 1, 1], // 2
            [0, 1, 0], // 3
            [1, 0, 0], // 4
            [1, 0, 1], // 5
            [1, 1, 1], // 6
            [1, 1, 0], // 7
        ];

        // Edge pairs: (corner_a, corner_b) for each of the 12 cube edges.
        const EDGES: [[usize; 2]; 12] = [
            [0, 1], // edge 0
            [1, 2], // edge 1
            [2, 3], // edge 2
            [3, 0], // edge 3
            [4, 5], // edge 4
            [5, 6], // edge 5
            [6, 7], // edge 6
            [7, 4], // edge 7
            [0, 4], // edge 8
            [1, 5], // edge 9
            [2, 6], // edge 10
            [3, 7], // edge 11
        ];

        // Stream triangle emission directly into gaia MeshBuilder.
        let mut builder = MeshBuilder::new();

        // Physical position of a voxel corner (iz, iy, ix) in mm:
        // origin + direction · (spacing ⊙ [ix, iy, iz]).
        let phys = |iz: usize, iy: usize, ix: usize| -> [f64; 3] {
            let scaled = Vector::new([
                ix as f64 * self.spacing[0],
                iy as f64 * self.spacing[1],
                iz as f64 * self.spacing[2],
            ]);
            let point = self.origin + self.direction * scaled;
            [point[0], point[1], point[2]]
        };

        // Linear interpolation between physical positions pa and pb
        // at the isovalue crossing between scalar values va and vb.
        let interp = |pa: [f64; 3], va: f32, pb: [f64; 3], vb: f32| -> [f64; 3] {
            let dv = (vb - va) as f64;
            if dv.abs() < f64::EPSILON {
                return pa;
            }
            let t = (iso as f64 - va as f64) / dv;
            [
                pa[0] + (pb[0] - pa[0]) * t,
                pa[1] + (pb[1] - pa[1]) * t,
                pa[2] + (pb[2] - pa[2]) * t,
            ]
        };

        // The Bourke tables are built for `bit i = corner i < iso`; this
        // extractor sets the bit for `corner i > iso` (the complement case), which
        // keeps EDGE_TABLE but reverses every table triangle. Each triangle is
        // therefore emitted as (t0, t2, t1) in index space. A mirrored
        // index → physical map (`det(direction) < 0`, e.g. after an LPS/RAS
        // flip or the tensor-to-(ix, iy, iz) column reversal) reverses the
        // handedness once more, so the table order is kept there (#1228).
        let keep_table_winding = self.direction.determinant() < 0.0;

        for iz in 0..nz - 1 {
            for iy in 0..ny - 1 {
                for ix in 0..nx - 1 {
                    // Sample the 8 corner values of this cube.
                    let mut vals = [0.0f32; 8];
                    for (ci, &[dz, dy, dx]) in CORNERS.iter().enumerate() {
                        let flat = (iz + dz) * stride_z + (iy + dy) * stride_y + (ix + dx);
                        vals[ci] = data[flat];
                    }

                    // Build the 8-bit cube index: bit i = 1 iff corner i > isovalue.
                    let mut cube_idx: usize = 0;
                    for (i, &v) in vals.iter().enumerate() {
                        if v > iso {
                            cube_idx |= 1 << i;
                        }
                    }

                    let edge_mask = EDGE_TABLE[cube_idx];
                    if edge_mask == 0 {
                        continue; // Fully inside or fully outside.
                    }

                    // Compute the 3D physical positions of the 8 corners.
                    let mut cpos = [[0.0f64; 3]; 8];
                    for (ci, &[dz, dy, dx]) in CORNERS.iter().enumerate() {
                        cpos[ci] = phys(iz + dz, iy + dy, ix + dx);
                    }

                    // Compute the at most 12 edge-crossing vertex positions.
                    let mut edge_verts = [[0.0f64; 3]; 12];
                    for edge in 0..12usize {
                        if edge_mask & (1 << edge) != 0 {
                            let [a, b] = EDGES[edge];
                            edge_verts[edge] = interp(cpos[a], vals[a], cpos[b], vals[b]);
                        }
                    }

                    // Emit triangles from the triangle table, wound so the
                    // right-hand normal points out of the above-iso region.
                    let tris = &TRI_TABLE[cube_idx];
                    let mut ti = 0;
                    while ti < 15 && tris[ti] >= 0 {
                        let i0 = tris[ti] as usize;
                        let (i1, i2) = if keep_table_winding {
                            (tris[ti + 1] as usize, tris[ti + 2] as usize)
                        } else {
                            (tris[ti + 2] as usize, tris[ti + 1] as usize)
                        };
                        let v0 = builder.vertex_array(edge_verts[i0]);
                        let v1 = builder.vertex_array(edge_verts[i1]);
                        let v2 = builder.vertex_array(edge_verts[i2]);
                        builder.triangle(v0, v1, v2);
                        ti += 3;
                    }
                }
            }
        }

        // Build welded, deduplicated IndexedMesh via gaia's MeshBuilder.
        builder.build()
    }
}

// ─── Lookup Tables ────────────────────────────────────────────────────────────
#[path = "mc_tables.rs"]
mod mc_tables;
use mc_tables::{EDGE_TABLE, TRI_TABLE};

#[cfg(test)]
#[path = "tests_marching_cubes.rs"]
mod tests_marching_cubes;
