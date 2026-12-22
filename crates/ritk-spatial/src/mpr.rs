//! Orthogonal multiplanar reconstruction in a shared physical coordinate frame.
//! Volumes must already be registered. No reslicing of their source buffers is required.

/// Axis-aligned output grid. Origin and limits denote voxel centres.
#[derive(Clone, Copy, Debug)]
pub struct WorldGrid {
    pub origin: [f64; 3],
    pub spacing: [f64; 3],
    pub dims: [usize; 3],
}

impl WorldGrid {
    /// Bound all eight corners, including oblique and reflected inputs. The spacing
    /// in each world direction advances at most one voxel in index space.
    #[must_use]
    pub fn from_affine(
        dims: [usize; 3],
        affine: &[[f64; 4]; 4],
        inverse: &[[f64; 4]; 4],
    ) -> Option<Self> {
        if dims.contains(&0) {
            return None;
        }
        let mut min = [0.; 3];
        let mut max = [0.; 3];
        let mut step = [0.; 3];
        for i in 0..3 {
            min[i] = affine[i][3];
            max[i] = affine[i][3];
            let mut length = 0.;
            for j in 0..3 {
                let delta = (dims[j] - 1) as f64 * affine[i][j];
                if !delta.is_finite() {
                    return None;
                }
                min[i] += delta.min(0.);
                max[i] += delta.max(0.);
                length += inverse[j][i].powi(2);
            }
            step[i] = 1. / length.sqrt();
        }
        Self::bounds(min, max, step)
    }

    /// Include the complete extent of a second registered volume.
    #[must_use]
    pub fn union(self, other: Self) -> Option<Self> {
        let a = self.last();
        let b = other.last();
        Self::bounds(
            std::array::from_fn(|i| self.origin[i].min(other.origin[i])),
            std::array::from_fn(|i| a[i].max(b[i])),
            std::array::from_fn(|i| self.spacing[i].min(other.spacing[i])),
        )
    }

    /// Use a coarser isotropic grid and add an exterior halo for surface extraction.
    #[must_use]
    pub fn padded(self, step: f64, halo: u16) -> Option<Self> {
        let offset = step * f64::from(halo);
        Self::bounds(
            self.origin.map(|x| x - offset),
            self.last().map(|x| x + offset),
            [step; 3],
        )
    }

    fn bounds(origin: [f64; 3], last: [f64; 3], mut spacing: [f64; 3]) -> Option<Self> {
        let mut dims = [1; 3];
        for i in 0..3 {
            let length = last[i] - origin[i];
            if !spacing[i].is_finite() || spacing[i] <= 0. || !length.is_finite() || length < 0. {
                return None;
            }
            if length > 0. {
                let intervals = (length / spacing[i] - 1.0e-8).ceil().max(1.);
                if intervals > f64::from(u32::MAX - 1) {
                    return None;
                }
                dims[i] += intervals as usize;
                spacing[i] = length / intervals;
            }
        }
        Some(Self {
            origin,
            spacing,
            dims,
        })
    }

    #[must_use]
    pub fn last(&self) -> [f64; 3] {
        self.world(self.dims.map(|n| n.saturating_sub(1) as f64))
    }
    #[must_use]
    pub fn world(&self, ijk: [f64; 3]) -> [f64; 3] {
        std::array::from_fn(|i| self.origin[i] + ijk[i] * self.spacing[i])
    }
    #[must_use]
    pub fn index(&self, xyz: [f64; 3]) -> [f64; 3] {
        std::array::from_fn(|i| (xyz[i] - self.origin[i]) / self.spacing[i])
    }
    #[must_use]
    pub fn affine(&self) -> [[f64; 4]; 4] {
        let [x, y, z] = self.origin;
        let [a, b, c] = self.spacing;
        [
            [a, 0., 0., x],
            [0., b, 0., y],
            [0., 0., c, z],
            [0., 0., 0., 1.],
        ]
    }
}

/// Sample a contiguous `[x,y,z]` array with z fastest. Do not extrapolate beyond
/// the acquired extent. A small tolerance absorbs inverse-affine roundoff.
#[inline]
#[must_use]
pub fn trilinear(data: &[f32], dims: [usize; 3], mut point: [f64; 3]) -> Option<f32> {
    let [nx, ny, nz] = dims;
    if dims.contains(&0) || nx.checked_mul(ny)?.checked_mul(nz)? != data.len() {
        return None;
    }
    for i in 0..3 {
        let upper = (dims[i] - 1) as f64;
        if !point[i].is_finite() || point[i] < -1e-6 || point[i] > upper + 1e-6 {
            return None;
        }
        point[i] = point[i].clamp(0., upper);
    }
    let [x, y, z] = point.map(|v| v.floor() as usize);
    let [dx, dy, dz] = point.map(|v| v.fract() as f32);
    let mix = |a: f32, b: f32, t: f32| a * (1. - t) + b * t;
    let row = |i: usize, j: usize| {
        let start = (i * ny + j) * nz;
        mix(data[start + z], data[start + (z + 1).min(nz - 1)], dz)
    };
    let plane = |i| mix(row(i, y), row(i, (y + 1).min(ny - 1)), dy);
    Some(mix(plane(x), plane((x + 1).min(nx - 1)), dx))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reflected_input_and_roundoff() {
        let a = [
            [0., -1., 0., 5.],
            [1., 0., 0., 0.],
            [0., 0., 1., 0.],
            [0., 0., 0., 1.],
        ];
        let inv = [
            [0., 1., 0., 0.],
            [-1., 0., 0., 5.],
            [0., 0., 1., 0.],
            [0., 0., 0., 1.],
        ];
        let grid = WorldGrid::from_affine([7, 4, 2], &a, &inv).expect("valid affine");
        assert_eq!(grid.origin, [2., 0., 0.]);
        assert_eq!(grid.last(), [5., 6., 1.]);
        assert_eq!(trilinear(&[1., 5.], [1, 1, 2], [-1e-10, 0., 0.5]), Some(3.));
        assert_eq!(trilinear(&[1., 5.], [1, 1, 2], [-0.1, 0., 0.5]), None);
    }
}
