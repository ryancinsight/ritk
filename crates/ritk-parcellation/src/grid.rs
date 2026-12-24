//! Where a parcellation's voxels sit in physical space.
//!
//! A label volume is only useful if a physical point can be mapped to the voxel
//! containing it — that is the whole of what a streamline endpoint, a seed, or a
//! registered atlas needs from it. The mapping is the standard medical-imaging
//! affine:
//!
//! ```text
//! p = origin + R · (s ⊙ i)
//! ```
//!
//! where `i` is the continuous voxel index, `s` the per-axis spacing, `R` the
//! direction cosine matrix whose columns are the physical directions of the
//! index axes, and `origin` the physical position of voxel `(0, 0, 0)`'s centre.
//!
//! # Why the direction matrix is not optional
//!
//! Reducing the mapping to `origin + s ⊙ i` — treating the index axes as
//! parallel to the physical ones — is correct only for an axis-aligned volume.
//! Almost no acquired volume is: a scanner stores an oblique slice stack, and
//! `qform`/`sform` in NIfTI, the space directions in NRRD, and the DICOM image
//! orientation all exist to record that obliquity. Dropping it does not fail
//! loudly; it silently returns the label of a *different* region, displaced by
//! up to the volume's extent times the sine of the obliquity. Connectome edges
//! built on such lookups are wrong in a way no downstream check catches, because
//! every label involved is a legitimate label.
//!
//! So the grid carries the full affine, and an axis-aligned volume is the
//! special case where `R` is the identity rather than the only case supported.

use aequitas::systems::si::{quantities::Length, units::Millimeter};
use gaia_cartesian::nearest_sample_index;
use ritk_spatial::{
    CartesianGridGeometry, ContinuousIndex, CoordinateMap, Direction, Point, Spacing, TensorOrder,
};
use serde::{Deserialize, Serialize};

use crate::ParcellationError;

/// Voxel grid geometry: where each index sits in physical space.
///
/// Constructed through [`Self::new`], which rejects a geometry that cannot
/// describe a volume — a zero extent, a non-finite or zero spacing, or a
/// direction matrix that is not invertible.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "GridRepr")]
pub struct ParcellationGrid {
    shape: [usize; 3],
    spacing: [f64; 3],
    origin: [f64; 3],
    /// Direction cosines, row-major; column `k` is the physical direction of
    /// index axis `k`.
    direction: [f64; 9],
    /// Cached Cartesian index/world transform pair in tensor-axis `[z, y, x]` order.
    ///
    /// Never read from a decoded document — see [`GridRepr`].
    #[serde(skip_serializing)]
    geometry: CartesianGridGeometry<3>,
}

/// The grid as it crosses a serialisation boundary.
///
/// Deserialising a [`ParcellationGrid`] field-by-field would take the cached
/// inverse from the document, and a document is not obliged to be consistent
/// with itself: a hand-edited or truncated file could supply an inverse that
/// does not invert its own direction matrix, and every lookup afterwards would
/// return a confidently wrong voxel. Decoding through this shape instead routes
/// the value back through [`ParcellationGrid::new`], which recomputes the
/// inverse and rejects a geometry that cannot describe a volume.
#[derive(Deserialize)]
struct GridRepr {
    shape: [usize; 3],
    spacing: [f64; 3],
    origin: [f64; 3],
    direction: [f64; 9],
}

impl TryFrom<GridRepr> for ParcellationGrid {
    type Error = ParcellationError;

    fn try_from(repr: GridRepr) -> Result<Self, Self::Error> {
        Self::new(repr.shape, repr.spacing, repr.origin, repr.direction)
    }
}

impl ParcellationGrid {
    /// Build a grid from its shape, spacing, origin, and direction cosines.
    ///
    /// `direction` is row-major with the physical direction of index axis `k` in
    /// column `k` — the convention NIfTI's `sform`, NRRD's space directions, and
    /// DICOM's image orientation all reduce to.
    ///
    /// # Errors
    ///
    /// [`ParcellationError::DegenerateGrid`] when any extent is zero, any
    /// spacing is not finite and positive, any origin or direction entry is not
    /// finite, or the direction matrix is singular.
    pub fn new(
        shape: [usize; 3],
        spacing: [f64; 3],
        origin: [f64; 3],
        direction: [f64; 9],
    ) -> Result<Self, ParcellationError> {
        if shape.contains(&0) {
            return Err(ParcellationError::DegenerateGrid {
                reason: "every axis must have a nonzero extent",
            });
        }
        if spacing
            .iter()
            .any(|value| !value.is_finite() || *value <= 0.0)
        {
            return Err(ParcellationError::DegenerateGrid {
                reason: "every spacing must be finite and positive",
            });
        }
        if origin
            .iter()
            .chain(direction.iter())
            .any(|v| !v.is_finite())
        {
            return Err(ParcellationError::DegenerateGrid {
                reason: "origin and direction entries must be finite",
            });
        }

        // Validate singularity using the exact same scaled determinant guard as
        // before, then delegate the hoisted forward/inverse transform pair to
        // `CartesianGridGeometry<3>` in tensor-axis `[z, y, x]` order.
        let matrix = Direction::from_row_major(direction);
        let linear = matrix
            .inner()
            .into_rows()
            .map(|row| std::array::from_fn(|axis| row[axis] * spacing[axis]));
        let determinant = Direction::from_rows(linear).determinant();
        let magnitude = linear
            .iter()
            .flatten()
            .fold(0.0_f64, |peak, value| peak.max(value.abs()));
        let singular = ParcellationError::DegenerateGrid {
            reason: "the direction matrix is singular, so no physical point maps to an index",
        };
        if !determinant.is_finite() || determinant.abs() <= magnitude.powi(3) * f64::EPSILON {
            return Err(singular);
        }
        let reversed_dir = reverse_direction_columns(direction);
        let geometry = CartesianGridGeometry::new(
            &Point::new(origin),
            &Spacing::new([spacing[2], spacing[1], spacing[0]]),
            &Direction::from_row_major(reversed_dir),
            &CoordinateMap::Cartesian,
        )
        .map_err(|_| singular)?;

        Ok(Self {
            shape,
            spacing,
            origin,
            direction,
            geometry,
        })
    }

    /// Build a grid from typed origin and spacing in the grid's axis order.
    ///
    /// # Errors
    ///
    /// Rejects the same degenerate geometry as the raw constructor.
    pub fn try_new_typed(
        shape: [usize; 3],
        spacing: [Length<f64>; 3],
        origin: [Length<f64>; 3],
        direction: [f64; 9],
    ) -> Result<Self, ParcellationError> {
        Self::new(
            shape,
            spacing.map(|value| value.in_unit::<Millimeter>()),
            origin.map(|value| value.in_unit::<Millimeter>()),
            direction,
        )
    }

    /// Build a grid from geometry given in *image* axis order.
    ///
    /// The two conventions run in opposite directions and conflating them is
    /// silent. A medical image numbers its spatial axes outermost-first: for a
    /// `[nz, ny, nx]` volume its `spacing[0]` is the slice thickness and its
    /// direction matrix's first *column* is the slice normal. A
    /// [`ParcellationGrid`] numbers them innermost-first, with axis 0 the
    /// fastest-varying index. Bridging therefore reverses all three — the
    /// shape, the spacing, and the direction's columns:
    ///
    /// ```text
    /// origin + D·(s ⊙ [i₀, i₁, i₂])  =  origin + D_g·(s_g ⊙ [i₂, i₁, i₀])
    /// ```
    ///
    /// which holds for every index exactly when `s_g = reverse(s)` and column
    /// `c` of `D_g` is column `2 − c` of `D`. Reversing some but not all of them
    /// yields a grid that constructs, validates, and answers every query while
    /// placing voxels somewhere they are not.
    ///
    /// The flat storage order needs no adjustment: both conventions store the
    /// fastest axis contiguously, so a volume read from a file indexes the same
    /// way under either.
    ///
    /// # Errors
    ///
    /// As [`Self::new`].
    pub fn from_image_order(
        shape: [usize; 3],
        spacing: [f64; 3],
        origin: [f64; 3],
        direction: [f64; 9],
    ) -> Result<Self, ParcellationError> {
        let [nz, ny, nx] = shape;
        let [s0, s1, s2] = spacing;
        Self::new(
            [nx, ny, nz],
            [s2, s1, s0],
            origin,
            reverse_direction_columns(direction),
        )
    }

    /// An axis-aligned grid — the direction matrix is the identity.
    ///
    /// # Errors
    ///
    /// As [`Self::new`].
    pub fn axis_aligned(
        shape: [usize; 3],
        spacing: [f64; 3],
        origin: [f64; 3],
    ) -> Result<Self, ParcellationError> {
        Self::new(shape, spacing, origin, IDENTITY)
    }

    /// Grid extent `[nx, ny, nz]` in voxels.
    #[must_use]
    pub const fn shape(&self) -> [usize; 3] {
        self.shape
    }

    /// Voxel size `[sx, sy, sz]` in mm.
    #[must_use]
    pub const fn spacing(&self) -> [f64; 3] {
        self.spacing
    }

    /// Physical position of the first voxel's centre.
    #[must_use]
    pub const fn origin(&self) -> [f64; 3] {
        self.origin
    }

    /// Direction cosines, row-major.
    #[must_use]
    pub const fn direction(&self) -> [f64; 9] {
        self.direction
    }

    /// Total voxel count.
    #[must_use]
    pub const fn voxel_count(&self) -> usize {
        self.shape[0] * self.shape[1] * self.shape[2]
    }

    /// Volume of one voxel in mm³.
    ///
    /// The determinant of the direction matrix is `±1` for an orthonormal frame,
    /// so this is the product of the spacings; the absolute determinant is
    /// carried anyway so that a sheared or non-unit direction matrix — which a
    /// resampled atlas can present — still gives the right volume.
    #[must_use]
    pub fn voxel_volume(&self) -> f64 {
        let scale = self.spacing[0] * self.spacing[1] * self.spacing[2];
        scale * self.direction_matrix().determinant().abs()
    }

    /// Continuous voxel index of a physical point.
    ///
    /// Returns `None` when any coordinate is not finite. The result is *not*
    /// bounded to the grid: a point outside the volume maps to an index outside
    /// it, which is the information the caller needs to decide what to do.
    #[must_use]
    pub fn continuous_index_of(&self, point: &Point<3>) -> Option<[f64; 3]> {
        if point.to_array().iter().any(|value| !value.is_finite()) {
            return None;
        }
        let [iz, iy, ix] = self.geometry.index(point).to_array();
        Some([ix, iy, iz])
    }

    /// Physical position of a voxel centre.
    #[must_use]
    pub fn physical_point_of(&self, index: [usize; 3]) -> Point<3> {
        self.physical_point_of_continuous(index.map(|value| {
            #[expect(
                clippy::cast_precision_loss,
                reason = "grid extents are far below f64's exact-integer range"
            )]
            let coordinate = value as f64;
            coordinate
        }))
    }

    /// Physical position of a continuous voxel index.
    #[must_use]
    pub fn physical_point_of_continuous(&self, index: [f64; 3]) -> Point<3> {
        let [ix, iy, iz] = index;
        self.geometry
            .point(ContinuousIndex::<3, TensorOrder>::new([iz, iy, ix]))
    }

    /// Nearest in-bounds voxel index for a physical point.
    ///
    /// Returns `None` when the point is outside the volume or not finite.
    /// Rounding is applied before the bounds test, so a point within half a
    /// voxel of the edge still lands on the edge voxel — the volume covers half
    /// a voxel beyond the outermost centre, and excluding that band would carve
    /// a hole out of every surface.
    #[must_use]
    pub fn voxel_of(&self, point: &Point<3>) -> Option<[usize; 3]> {
        let [x, y, z] = self.continuous_index_of(point)?;
        let [nx, ny, nz] = self.shape;
        Some([
            nearest_sample_index(nx, x)?,
            nearest_sample_index(ny, y)?,
            nearest_sample_index(nz, z)?,
        ])
    }

    /// Flat offset of a voxel index in the crate's z-major storage order.
    ///
    /// Returns `None` when the index is outside the grid.
    #[must_use]
    pub const fn offset_of(&self, index: [usize; 3]) -> Option<usize> {
        let [nx, ny, nz] = self.shape;
        let [ix, iy, iz] = index;
        if ix >= nx || iy >= ny || iz >= nz {
            return None;
        }
        Some(iz * ny * nx + iy * nx + ix)
    }

    /// Voxel index of a flat offset — the inverse of [`Self::offset_of`].
    ///
    /// Returns `None` when the offset is past the end of the volume.
    #[must_use]
    pub const fn index_of_offset(&self, offset: usize) -> Option<[usize; 3]> {
        if offset >= self.voxel_count() {
            return None;
        }
        let [nx, ny, _] = self.shape;
        let plane = nx * ny;
        Some([offset % nx, (offset % plane) / nx, offset / plane])
    }

    /// The direction cosines as a [`Direction`], for callers composing this grid
    /// with a spatial transform.
    #[must_use]
    pub fn direction_matrix(&self) -> Direction<3> {
        Direction::from_row_major(self.direction)
    }

    /// Squared physical length of an integer index offset, in mm².
    ///
    /// Returned squared because the callers that need it are comparing
    /// distances, and the square root is the expensive half of the comparison.
    #[must_use]
    pub fn physical_displacement_of(&self, offset: [isize; 3]) -> f64 {
        #[expect(
            clippy::cast_precision_loss,
            reason = "offsets are bounded by the grid extent, far below f64's exact-integer range"
        )]
        let steps = offset.map(|value| value as f64);
        let [dx, dy, dz] = steps;
        let sx = dx * self.spacing[0];
        let sy = dy * self.spacing[1];
        let sz = dz * self.spacing[2];
        let dir = self.direction_matrix();
        let rows = dir.inner().rows();
        // Multiply R · diag(s) · offset directly to avoid catastrophic
        // cancellation from adding and subtracting a large origin.
        let displacement = [
            rows[0][0] * sx + rows[0][1] * sy + rows[0][2] * sz,
            rows[1][0] * sx + rows[1][1] * sy + rows[1][2] * sz,
            rows[2][0] * sx + rows[2][1] * sy + rows[2][2] * sz,
        ];
        displacement.iter().map(|value| value * value).sum()
    }

    /// Largest index offset per axis that any point within `radius` mm of a
    /// voxel centre can reach.
    ///
    /// A neighbourhood search enumerates integer offsets and must not miss one.
    /// The offset of a physical displacement `p` is `L⁻¹p` with `L = R·diag(s)`,
    /// so component `k` is bounded by the Cauchy-Schwarz inequality:
    ///
    /// ```text
    /// |(L⁻¹p)ₖ| ≤ ‖rowₖ(L⁻¹)‖ · ‖p‖ ≤ ‖rowₖ(L⁻¹)‖ · radius
    /// ```
    ///
    /// The bound is therefore exact for an orthonormal direction matrix — where
    /// the row norm is `1/sₖ` and it reduces to `radius/sₖ` — and stays a valid
    /// over-estimate for a sheared one, which is the direction an enumeration
    /// bound must err in. Callers still test the true physical distance per
    /// offset, so over-inclusion costs work rather than correctness.
    ///
    /// A non-finite or negative radius yields no neighbourhood at all.
    #[must_use]
    pub fn index_radius_bounds(&self, radius: f64) -> [usize; 3] {
        if !radius.is_finite() || radius < 0.0 {
            return [0; 3];
        }
        let mut bounds = [0_usize; 3];
        let inv_dir = self.geometry.inverse_direction().inner().rows();
        for (axis, bound) in bounds.iter_mut().enumerate() {
            // `geometry` stores tensor-axis order `[z, y, x]`, so `[x, y, z]`
            // axis `k` corresponds to row `2 - k` of `inv_dir`, scaled by `1/sₖ`.
            let row = &inv_dir[2 - axis];
            let inv_s = 1.0 / self.spacing[axis];
            let row_norm = row.iter().map(|value| value * value).sum::<f64>().sqrt() * inv_s;
            let extent = (radius * row_norm).ceil();
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "the product of two nonnegative finite values, clamped to the grid extent"
            )]
            let steps = extent.min(self.shape[axis] as f64) as usize;
            *bound = steps;
        }
        bounds
    }
}

/// Reverse the columns of a row-major 3×3 direction matrix to convert between
/// image/tensor axis order (`[z, y, x]`) and parcellation axis order (`[x, y, z]`).
#[inline]
const fn reverse_direction_columns(direction: [f64; 9]) -> [f64; 9] {
    [
        direction[2],
        direction[1],
        direction[0],
        direction[5],
        direction[4],
        direction[3],
        direction[8],
        direction[7],
        direction[6],
    ]
}

/// Row-major 3×3 identity.
const IDENTITY: [f64; 9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];

#[cfg(test)]
mod tests;
