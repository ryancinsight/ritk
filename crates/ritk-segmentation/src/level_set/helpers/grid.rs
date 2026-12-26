//! Finite differences on a grid with clamped boundaries, per millimetre.

use ritk_core::spatial::Spacing;

/// Extents and resolution of the grid that a field is sampled on.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Grid {
    /// Voxels along z, y and x.
    pub(crate) dims: [usize; 3],
    /// `1 / h` along z, y and x, in 1/mm.
    pub(crate) per_mm: [f64; 3],
}

impl Grid {
    pub(crate) fn new(dims: [usize; 3], spacing: &Spacing<3>) -> Self {
        Self {
            dims,
            per_mm: spacing.to_array().map(f64::recip),
        }
    }

    /// A grid measured in voxels.
    pub(crate) fn unit(dims: [usize; 3]) -> Self {
        Self {
            dims,
            per_mm: [1.0; 3],
        }
    }

    pub(crate) fn len(self) -> usize {
        self.dims.iter().product()
    }

    /// `Σ 1/h²` over the axes along which a field can change.
    pub(crate) fn curvature_of_scale(self) -> f64 {
        let axes = self.dims.iter().zip(self.per_mm);
        axes.filter(|(extent, _)| **extent > 1)
            .map(|(_, per_mm)| per_mm * per_mm)
            .sum()
    }
}

/// A field around one voxel. Neighbours past the boundary repeat the outermost
/// value, so differences across it are zero.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Stencil<'a> {
    field: &'a [f64],
    per_mm: [f64; 3],
    centre: usize,
    /// Distance in memory to the neighbour before and after along each axis.
    before: [usize; 3],
    after: [usize; 3],
    /// `(φ_i − φ_{i−1}) / h` along each axis.
    backward: [f64; 3],
    /// `(φ_{i+1} − φ_i) / h` along each axis.
    forward: [f64; 3],
}

impl<'a> Stencil<'a> {
    #[inline(always)]
    pub(crate) fn new(field: &'a [f64], grid: Grid, at: [usize; 3]) -> Self {
        let [nz, ny, nx] = grid.dims;
        let strides = [ny * nx, nx, 1];
        let centre = at[0] * strides[0] + at[1] * strides[1] + at[2];
        let before = [
            if at[0] > 0 { strides[0] } else { 0 },
            if at[1] > 0 { strides[1] } else { 0 },
            usize::from(at[2] > 0),
        ];
        let after = [
            if at[0] + 1 < nz { strides[0] } else { 0 },
            if at[1] + 1 < ny { strides[1] } else { 0 },
            usize::from(at[2] + 1 < nx),
        ];
        let value = field[centre];
        let per_mm = grid.per_mm;
        Self {
            field,
            per_mm,
            centre,
            before,
            after,
            backward: [0, 1, 2].map(|a| (value - field[centre - before[a]]) * per_mm[a]),
            forward: [0, 1, 2].map(|a| (field[centre + after[a]] - value) * per_mm[a]),
        }
    }

    /// Every term in both front equations vanishes on a flat stencil.
    #[inline]
    pub(crate) fn flat(&self) -> bool {
        self.backward == [0.0; 3] && self.forward == [0.0; 3]
    }

    /// Signed distance update on the physical grid.
    #[inline]
    pub(crate) fn redistance(&self, spacing: [f64; 3], limit: Option<f64>) -> f64 {
        let neighbours = [0, 1, 2].map(|a| {
            [
                (self.before[a] != 0).then(|| self.field[self.centre - self.before[a]]),
                (self.after[a] != 0).then(|| self.field[self.centre + self.after[a]]),
            ]
        });
        ritk_filter::reinitialize_level_set::redistance_sample(
            self.field[self.centre],
            neighbours,
            spacing,
            limit,
        )
    }

    /// Central differences along z, y and x.
    #[inline(always)]
    pub(crate) fn gradient(&self) -> [f64; 3] {
        [0, 1, 2].map(|a| 0.5 * (self.backward[a] + self.forward[a]))
    }

    /// Second differences along z, y and x.
    #[inline(always)]
    pub(crate) fn second(&self) -> [f64; 3] {
        [0, 1, 2].map(|a| (self.forward[a] - self.backward[a]) * self.per_mm[a])
    }

    /// `κ|∇φ|³` and `|∇φ|²`, with 1e-10 added to the square.
    ///
    /// For the mean curvature `κ = div(∇φ / |∇φ|)` the quotient rule gives
    ///
    /// ```text
    /// κ|∇φ|³ = φ_xx(φ_y² + φ_z²) + φ_yy(φ_x² + φ_z²) + φ_zz(φ_x² + φ_y²)
    ///          − 2φ_xφ_yφ_xy − 2φ_xφ_zφ_xz − 2φ_yφ_zφ_yz
    /// ```
    #[inline(always)]
    fn bending(&self) -> (f64, f64) {
        let [z, y, x] = self.gradient();
        let [zz, yy, xx] = self.second();
        let twist = x * y * self.mixed(1, 2) + x * z * self.mixed(0, 2) + y * z * self.mixed(0, 1);
        let bending = xx * (y * y + z * z) + yy * (x * x + z * z) + zz * (x * x + y * y);
        (bending - 2.0 * twist, x * x + y * y + z * z + 1e-10)
    }

    /// Mean curvature `κ`, which is 0 in flat regions.
    #[inline(always)]
    pub(crate) fn curvature(&self) -> f64 {
        let (bending, square) = self.bending();
        bending / (square * square.sqrt())
    }

    /// `κ|∇φ|`, the rate of change of a front that moves by its curvature.
    #[inline(always)]
    pub(crate) fn curvature_flow(&self) -> f64 {
        let (bending, square) = self.bending();
        bending / square
    }

    /// `|∇φ|` for a front that moves outward at `speed`, so `φ_t = −speed·|∇φ|`.
    ///
    /// Only differences the front comes from count (Osher & Sethian 1988). At the
    /// ridge between two approaching fronts a central difference is zero and would
    /// hold them one voxel apart for ever (#1191).
    #[inline(always)]
    pub(crate) fn upwind(&self, speed: f64) -> f64 {
        let (left, right) = if speed >= 0.0 {
            (self.backward, self.forward)
        } else {
            (self.forward, self.backward)
        };
        let square = |difference: f64| difference * difference;
        let [z, y, x] = [0, 1, 2].map(|a| square(left[a].max(0.0)) + square(right[a].min(0.0)));
        (z + y + x).sqrt()
    }

    /// `v·∇φ` taken from the side that `φ_t = v·∇φ` carries values from.
    #[inline(always)]
    pub(crate) fn advection(&self, velocity: [f64; 3]) -> f64 {
        let [z, y, x] = [0, 1, 2].map(|a| {
            let v = velocity[a];
            v * if v > 0.0 {
                self.forward[a]
            } else {
                self.backward[a]
            }
        });
        z + y + x
    }

    /// Mixed second difference along axes `p` and `q`.
    #[inline(always)]
    fn mixed(&self, p: usize, q: usize) -> f64 {
        let (low, high) = (self.centre - self.before[p], self.centre + self.after[p]);
        let across = |i: usize| self.field[i + self.after[q]] - self.field[i - self.before[q]];
        (across(high) - across(low)) * (0.25 * self.per_mm[p] * self.per_mm[q])
    }
}

/// Evaluate `at` on the stencil of every voxel of `field`.
pub(crate) fn map_stencils<T: Copy + Default + Send>(
    field: &[f64],
    grid: Grid,
    at: impl Fn(Stencil<'_>) -> T + Send + Sync,
) -> Vec<T> {
    debug_assert_eq!(field.len(), grid.len());
    let [_, ny, nx] = grid.dims;
    let mut mapped = vec![T::default(); field.len()];
    moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(
        &mut mapped,
        ny * nx,
        |z, slice| {
            for (y, row) in slice.chunks_exact_mut(nx).enumerate() {
                for (x, out) in row.iter_mut().enumerate() {
                    *out = at(Stencil::new(field, grid, [z, y, x]));
                }
            }
        },
    );
    mapped
}

/// Mean curvature `κ = div(∇φ / |∇φ|)` of `phi`, written into `kappa`.
pub(crate) fn compute_curvature_into(phi: &[f64], grid: Grid, kappa: &mut [f64]) {
    debug_assert_eq!(phi.len(), grid.len());
    debug_assert_eq!(kappa.len(), grid.len());
    let [_, ny, nx] = grid.dims;
    moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(
        kappa,
        ny * nx,
        |z, slice| {
            for (y, row) in slice.chunks_exact_mut(nx).enumerate() {
                for (x, out) in row.iter_mut().enumerate() {
                    *out = Stencil::new(phi, grid, [z, y, x]).curvature();
                }
            }
        },
    );
}
