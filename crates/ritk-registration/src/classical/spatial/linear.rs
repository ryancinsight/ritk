//! Linear interpolation on the continuous voxel domain, in xyz index units.

use leto::Array3;

use super::transform_point;
use crate::types::AffineTransform;

#[derive(Clone, Copy)]
pub(crate) struct Grid<'a> {
    pub data: &'a [f64],
    pub size: [usize; 3],
    pub valid: Option<&'a [bool]>,
}

impl<'a> Grid<'a> {
    pub fn new(volume: &'a Array3<f64>, valid: Option<&'a [bool]>) -> Option<Self> {
        let shape = volume.shape();
        let data = volume.as_slice()?;
        if data.is_empty() || valid.is_some_and(|mask| mask.len() != data.len()) {
            return None;
        }
        Some(Self {
            data,
            size: [shape[2], shape[1], shape[0]],
            valid,
        })
    }

    /// Replicate the nearest edge only in the half-voxel fringe. At knots use
    /// the right derivative, and in the replicated fringe use zero slope.
    #[inline]
    pub fn sample<const GRADIENT: bool>(&self, p: [f64; 3]) -> Option<(f64, [f64; 3])> {
        let [nx, ny, _] = self.size;
        let mut base = 0;
        let mut strides = [1, nx, nx * ny];
        let mut t = [0.0; 3];
        for axis in 0..3 {
            let n = self.size[axis];
            let q = p[axis];
            if !(-0.5..n as f64 - 0.5).contains(&q) {
                return None;
            }
            let i = q as usize;
            base += i * strides[axis];
            if q < 0.0 || i == n - 1 {
                strides[axis] = 0;
            } else {
                t[axis] = q - i as f64;
            }
        }
        let [dx, dy, dz] = strides;
        let [x, y, z] = t;
        // Axis-aligned steps often need just one row or one plane. Keep
        // the full stencil for derivatives, including zero-weight neighbours.
        let lerp = |a: f64, b: f64, t: f64| a + t * (b - a);
        if !GRADIENT && self.valid.is_none() && z == 0.0 {
            let row = |i: usize| lerp(self.data[i], self.data[i + dx], x);
            let low = row(base);
            let value = if y == 0.0 {
                low
            } else {
                lerp(low, row(base + dy), y)
            };
            return Some((value, [0.0; 3]));
        }
        let offsets = [0, dx, dy, dy + dx, dz, dz + dx, dz + dy, dz + dy + dx];
        let mut v = offsets.map(|offset| self.data[base + offset]);
        if let Some(valid) = self.valid {
            // Only nonzero-weight corners determine membership. Missing
            // neighbours at a knot cannot define a one-sided derivative.
            for (k, offset) in offsets.iter().enumerate() {
                if !valid[base + offset] {
                    let needed = (k & 1 == 0 || x != 0.0)
                        && (k & 2 == 0 || y != 0.0)
                        && (k & 4 == 0 || z != 0.0);
                    if needed {
                        return None;
                    }
                    let mut supported = k;
                    for (axis, &fraction) in t.iter().enumerate() {
                        if fraction == 0.0 {
                            supported &= !(1 << axis);
                        }
                    }
                    v[k] = v[supported];
                }
            }
        }
        Some(interpolate::<GRADIENT>(v, t))
    }

    /// Full, unmasked derivative stencil in the image interior. Reuse the
    /// general sampler for fringes, missing neighbours and nonfinite points.
    #[inline]
    pub(crate) fn gradient_sample(&self, p: [f64; 3]) -> Option<(f64, [f64; 3])> {
        let [nx, ny, nz] = self.size;
        let [x, y, z] = p;
        if self.valid.is_some()
            || !(x >= 0.
                && x < (nx - 1) as f64
                && y >= 0.
                && y < (ny - 1) as f64
                && z >= 0.
                && z < (nz - 1) as f64)
        {
            return self.sample::<true>(p);
        }
        let (i, j, k) = (x as usize, y as usize, z as usize);
        let base = (k * ny + j) * nx + i;
        let plane = nx * ny;
        let row = |start: usize| {
            let pair = &self.data[start..start + 2];
            (pair[0], pair[1])
        };
        let (a, b) = row(base);
        let (c, d) = row(base + nx);
        let (e, f) = row(base + plane);
        let (g, h) = row(base + plane + nx);
        Some(interpolate::<true>(
            [a, b, c, d, e, f, g, h],
            [x - i as f64, y - j as f64, z - k as f64],
        ))
    }
}

#[inline]
fn interpolate<const GRADIENT: bool>(v: [f64; 8], [x, y, z]: [f64; 3]) -> (f64, [f64; 3]) {
    let lerp = |a: f64, b: f64, t: f64| a + t * (b - a);
    let [a, b, c, d, e, f, g, h] = v;
    let ab = lerp(a, b, x);
    let cd = lerp(c, d, x);
    let ef = lerp(e, f, x);
    let gh = lerp(g, h, x);
    let low = lerp(ab, cd, y);
    let high = lerp(ef, gh, y);
    let gradient = if GRADIENT {
        [
            lerp(lerp(b - a, d - c, y), lerp(f - e, h - g, y), z),
            lerp(cd - ab, gh - ef, z),
            high - low,
        ]
    } else {
        [0.0; 3]
    };
    (lerp(low, high, z), gradient)
}

/// Resample intensities on the requested output grid (zyx shape). Zero fill
/// is for rendered output only. Registration drops unsupported points.
pub fn resample_linear(
    volume: &Array3<f64>,
    output: &Array3<f64>,
    transform: &AffineTransform,
) -> Option<Array3<f64>> {
    let source = Grid::new(volume, None)?;
    let [nx, ny, nz] = Grid::new(output, None)?.size;
    let mut values = Vec::with_capacity(output.as_slice()?.len());
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let point = transform_point(&[x as f64, y as f64, z as f64], transform);
                values.push(source.sample::<false>(point).map_or(0.0, |s| s.0));
            }
        }
    }
    Array3::from_vec([nz, ny, nx], values).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derivative_stencils_match_general_sampler_at_knots_interiors_and_fringes() {
        let image = Array3::from_vec([5, 4, 3], (0..60).map(|i| f64::from(i).sin()).collect())
            .expect("shape");
        let mut valid = [true; 60];
        valid[4] = false;
        for mask in [None, Some(valid.as_slice())] {
            let grid = Grid::new(&image, mask).expect("grid");
            for x in [-0.5, 0., 0.1, 1., 1.8, 2., 2.5, f64::NAN] {
                for y in [-0.55, 0., 1.41, 2.99, 3.1] {
                    for z in [-0.1, 0., 2.6, 3., 4.3] {
                        let p = [x, y, z];
                        assert_eq!(grid.gradient_sample(p), grid.sample::<true>(p));
                    }
                }
            }
        }
    }
}
