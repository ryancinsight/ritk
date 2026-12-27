//! Marching Cubes isosurface extraction.
//!
//! # Algorithm
//! Lorensen, W.E. & Cline, H.E. (1987). Marching Cubes: A High Resolution 3D Surface
//! Construction Algorithm. SIGGRAPH '87 Proceedings, pp. 163–169.
//!
//! Gaia owns the extractor ([`gaia::domain::geometry::isosurface`]): its tables, the
//! interpolation along each cut edge and the sharing of vertices. This filter states
//! an image volume in Gaia's terms.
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
//! Every cut grid edge gives one vertex, shared by all triangles around it. No
//! distance decides that, so a volume with voxels below a micrometre keeps its
//! surface. Vertex normals are the field gradient, pointing out of the interior.

use gaia::domain::geometry::isosurface::{
    marching_cubes, AffineGridFrame, IsoSurfaceError, IsoSurfaceOptions, SampledField,
};
use gaia_cartesian::{AffineGridFrameError, AxisSpacing, WorldPosition};
use ritk_spatial::{Direction, Point};

use super::mesh::Mesh;

/// Why no surface could be extracted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum SurfaceExtractionError {
    /// The spacing, origin or direction of the volume is not a grid.
    #[error("the volume is not a grid: {0}")]
    Geometry(#[from] AffineGridFrameError),
    /// The buffer does not fill the shape, or the isovalue is not finite.
    #[error(transparent)]
    Field(#[from] IsoSurfaceError),
}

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
    pub fn with_spacing(mut self, spacing: [f64; 3]) -> Self {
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
    /// The mesh is empty if a dimension is below 2 or no cube crosses the surface.
    ///
    /// # Errors
    /// [`SurfaceExtractionError`] if `data` does not fill `shape`, the isovalue is not
    /// finite, a spacing is not positive and finite, or the direction is singular.
    pub fn extract(&self, data: &[f32], shape: [usize; 3]) -> Result<Mesh, SurfaceExtractionError> {
        let [nz, ny, nx] = shape;
        if shape.contains(&0) {
            return Ok(Mesh::new());
        }
        // Gaia states positions in the SI base unit.
        let metres = |millimetres: f64| millimetres * 1e-3;
        let origin = self.origin.to_array();
        let frame = AffineGridFrame::try_new(
            [nx, ny, nz],
            origin.map(|x| WorldPosition::from_base(metres(x))),
            self.spacing.map(|x| AxisSpacing::from_base(metres(x))),
            std::array::from_fn(|r| std::array::from_fn(|c| self.direction[(r, c)])),
        )?;
        let field = SampledField::x_fastest(data, frame)?;
        let options = IsoSurfaceOptions::new(f64::from(self.isovalue));
        Ok(marching_cubes(&field, &options)?)
    }
}

#[cfg(test)]
#[path = "tests_marching_cubes.rs"]
mod tests_marching_cubes;

// Only the tests of the former tables use this. The next change removes both.
#[cfg(test)]
#[path = "mc_tables.rs"]
#[allow(dead_code)]
mod mc_tables;
