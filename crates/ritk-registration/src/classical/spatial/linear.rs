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
        Some((lerp(low, high, z), gradient))
    }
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
