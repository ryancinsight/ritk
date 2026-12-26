//! Level-set reinitialization to a signed distance function
//! (`itk::ReinitializeLevelSetImageFilter` / `sitk.ReinitializeLevelSet`).
//!
//! # Mathematical Specification
//!
//! Deterministic (NOT an iterative PDE). The zero level set of `phi` is located by
//! a neighbourhood crossing extractor: a voxel adjacent to a sign change of
//! `phi - level` is a fast-marching seed whose sub-pixel arrival time is
//!
//! ```text
//! dist_j = centerVal / (centerVal - neighVal) * spacing_j
//! trial = 1 / sqrt(sum_j 1 / dist_j^2)
//! ```
//!
//! Then [`FastMarchingFilter`] propagates unit speed
//! from the *outside* seeds (`centerVal > 0`) and the *inside* seeds
//! (`centerVal <= 0`); the output is `+T_out` on outside voxels and `-T_in` on
//! inside voxels: a signed distance to the level set. Float-exact to SimpleITK.

use anyhow::{ensure, Result};
use ritk_image::tensor::Backend;
use ritk_image::Image;
use ritk_tensor_ops::{extract_vec_infallible, rebuild};

use crate::FastMarchingFilter;

// Combine the nearest subvoxel intercept on each axis in ITK's order.
#[inline]
fn seed_distance(mut node: [f64; 3]) -> Option<f64> {
    node.sort_by(f64::total_cmp);
    let mut dsum = 0.0;
    for nd in node {
        if nd >= f64::MAX {
            break;
        }
        dsum += 1.0 / (nd * nd);
    }
    (dsum > 0.0).then(|| 1.0 / dsum.sqrt())
}

/// One unit-speed relaxation of a signed distance field in physical units.
///
/// Supply the two adjacent values per axis, using None at a
/// boundary. Pass Some(band radius) first to interpolate the zero crossing on cut edges.
/// On later passes supply None to keep these seeds fixed and propagate their distances
/// by the same upwind quadratic as fast marching. This local operation
/// needs no heap, label image or conversion to a binary mask.
///
/// The caller supplies finite values and positive physical spacing.
#[must_use]
#[inline]
pub fn redistance_sample(
    centre: f64,
    neighbours: [[Option<f64>; 2]; 3],
    spacing: [f64; 3],
    initial_limit: Option<f64>,
) -> f64 {
    if centre == 0.0 {
        return centre;
    }
    let seed = initial_limit.is_some();
    let mut cuts = [f64::MAX; 3];
    let mut adjacent = false;
    let mut nodes = [(f64::MAX, 0); 3];
    for (axis, &[lo, hi]) in neighbours.iter().enumerate() {
        let near = match (lo, hi) {
            (Some(a), Some(b)) if centre < 0.0 => a.max(b),
            (Some(a), Some(b)) => a.min(b),
            (Some(a), None) | (None, Some(a)) => a,
            (None, None) => continue,
        };
        if near == 0.0 || near.is_sign_negative() != centre.is_sign_negative() {
            if !seed {
                return centre;
            }
            adjacent = true;
            cuts[axis] = centre / (centre - near) * spacing[axis];
        } else if seed && lo != hi {
            // Include the tangential slope for oblique planes. Ignoring an
            // uncut axis overestimates distance and shifts a tilted front.
            let span = hi.unwrap_or(centre) - lo.unwrap_or(centre);
            let width = if lo.is_some() && hi.is_some() {
                2.0
            } else {
                1.0
            };
            cuts[axis] = (centre / span).abs() * width * spacing[axis];
        }
        nodes[axis] = (near.abs(), axis);
    }
    let magnitude = if adjacent {
        seed_distance(cuts).unwrap_or(centre.abs())
    } else if let Some(limit) = initial_limit {
        limit
    } else {
        crate::fast_marching::arrival(nodes, spacing, 1.0)
    };
    if magnitude > 0.0 && magnitude.is_finite() {
        magnitude.copysign(centre)
    } else {
        centre
    }
}

fn validate_finite_input(values: &[f32], level: f64) -> Result<()> {
    ensure!(
        level.is_finite(),
        "level-set value must be finite, got {level}"
    );
    if let Some((index, value)) = values
        .iter()
        .copied()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        anyhow::bail!("level-set sample at flat index {index} must be finite, got {value}");
    }
    Ok(())
}

/// Reinitialize a level-set image to a signed distance function.
#[derive(Debug, Clone, Default)]
pub struct ReinitializeLevelSetFilter {
    /// Iso-value defining the zero level set (ITK/sitk default 0.0).
    pub level_set_value: f64,
}

impl ReinitializeLevelSetFilter {
    /// Construct for the given level-set value.
    pub fn new(level_set_value: f64) -> Self {
        Self { level_set_value }
    }

    /// Reinitialize the level set.
    ///
    /// # Errors
    ///
    /// Returns an error when the configured iso-value or any image sample is
    /// non-finite, because sign classification and crossing interpolation are
    /// undefined for NaN and infinity.
    pub fn apply<B: Backend>(&self, image: &Image<f32, B, 3>) -> Result<Image<f32, B, 3>> {
        let (vals, dims) = extract_vec_infallible(image);
        validate_finite_input(&vals, self.level_set_value)?;
        let [nz, ny, nx] = dims;
        let n = nz * ny * nx;
        let sp = image.spacing(); // [sz, sy, sx]
        let level = self.level_set_value;
        let idx = |z: usize, y: usize, x: usize| (z * ny + y) * nx + x;
        let cval = |i: usize| vals[i] as f64 - level;

        let (mut out_pts, mut out_vals) = (Vec::new(), Vec::new());
        let (mut in_pts, mut in_vals) = (Vec::new(), Vec::new());

        // Per-axis (dz, dy, dx) and its spacing index.
        let axes: [([i64; 3], usize); 3] = [([1, 0, 0], 0), ([0, 1, 0], 1), ([0, 0, 1], 2)];

        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let i = idx(z, y, x);
                    let cv = cval(i);
                    if cv == 0.0 {
                        in_pts.push([z, y, x]);
                        in_vals.push(0.0);
                        continue;
                    }
                    let inside = cv <= 0.0;
                    let mut node = [f64::MAX; 3];
                    for (j, (d, spj)) in axes.iter().enumerate() {
                        let mut best = f64::MAX;
                        for s in [-1i64, 1] {
                            let (zz, yy, xx) = (
                                z as i64 + s * d[0],
                                y as i64 + s * d[1],
                                x as i64 + s * d[2],
                            );
                            if zz < 0
                                || yy < 0
                                || xx < 0
                                || zz >= nz as i64
                                || yy >= ny as i64
                                || xx >= nx as i64
                            {
                                continue;
                            }
                            let nv = cval(idx(zz as usize, yy as usize, xx as usize));
                            if (nv > 0.0 && inside) || (nv < 0.0 && !inside) {
                                let dist = cv / (cv - nv) * sp[*spj];
                                if best > dist {
                                    best = dist;
                                }
                            }
                        }
                        node[j] = best;
                    }
                    let Some(trial) = seed_distance(node) else {
                        continue;
                    };
                    if inside {
                        in_pts.push([z, y, x]);
                        in_vals.push(trial);
                    } else {
                        out_pts.push([z, y, x]);
                        out_vals.push(trial);
                    }
                }
            }
        }

        // Unit-speed fast marching from each seed set.
        let speed = rebuild(vec![1.0f32; n], dims, image);
        let mut out = vec![0.0f32; n];
        if !out_pts.is_empty() {
            let t = FastMarchingFilter {
                trial_points: out_pts,
                initial_trial_values: out_vals,
                normalization_factor: 1.0,
                stopping_value: f64::MAX / 2.0,
            }
            .apply(&speed);
            let (tv, _) = extract_vec_infallible(&t);
            for i in 0..n {
                if cval(i) > 0.0 {
                    out[i] = tv[i];
                }
            }
        }
        if !in_pts.is_empty() {
            let t = FastMarchingFilter {
                trial_points: in_pts,
                initial_trial_values: in_vals,
                normalization_factor: 1.0,
                stopping_value: f64::MAX / 2.0,
            }
            .apply(&speed);
            let (tv, _) = extract_vec_infallible(&t);
            for i in 0..n {
                if cval(i) <= 0.0 {
                    out[i] = -tv[i];
                }
            }
        }
        Ok(rebuild(out, dims, image))
    }

    /// Apply reinitialization through a Coeus compute backend.
    ///
    /// # Errors
    ///
    /// Returns an error when host extraction fails or when the configured
    /// iso-value or any image sample is non-finite.
    pub fn apply_native<B>(
        &self,
        image: &ritk_image::Image<f32, B, 3>,
        backend: &B,
    ) -> anyhow::Result<ritk_image::Image<f32, B, 3>>
    where
        B: coeus_core::ComputeBackend,
        B::DeviceBuffer<f32>: coeus_core::CpuAddressableStorage<f32>,
    {
        let (vals, dims) = ritk_tensor_ops::native::extract_image_vec(image)?;
        validate_finite_input(&vals, self.level_set_value)?;
        let [nz, ny, nx] = dims;
        let n = nz * ny * nx;
        let sp = image.spacing();
        let level = self.level_set_value;
        let idx = |z: usize, y: usize, x: usize| (z * ny + y) * nx + x;
        let cval = |i: usize| vals[i] as f64 - level;

        let (mut out_pts, mut out_vals) = (Vec::new(), Vec::new());
        let (mut in_pts, mut in_vals) = (Vec::new(), Vec::new());
        let axes: [([i64; 3], usize); 3] = [([1, 0, 0], 0), ([0, 1, 0], 1), ([0, 0, 1], 2)];

        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let i = idx(z, y, x);
                    let cv = cval(i);
                    if cv == 0.0 {
                        in_pts.push([z, y, x]);
                        in_vals.push(0.0);
                        continue;
                    }
                    let inside = cv <= 0.0;
                    let mut node = [f64::MAX; 3];
                    for (j, (d, spj)) in axes.iter().enumerate() {
                        let mut best = f64::MAX;
                        for s in [-1i64, 1] {
                            let (zz, yy, xx) = (
                                z as i64 + s * d[0],
                                y as i64 + s * d[1],
                                x as i64 + s * d[2],
                            );
                            if zz < 0
                                || yy < 0
                                || xx < 0
                                || zz >= nz as i64
                                || yy >= ny as i64
                                || xx >= nx as i64
                            {
                                continue;
                            }
                            let nv = cval(idx(zz as usize, yy as usize, xx as usize));
                            if (nv > 0.0 && inside) || (nv < 0.0 && !inside) {
                                let dist = cv / (cv - nv) * sp[*spj];
                                if best > dist {
                                    best = dist;
                                }
                            }
                        }
                        node[j] = best;
                    }
                    let Some(trial) = seed_distance(node) else {
                        continue;
                    };
                    if inside {
                        in_pts.push([z, y, x]);
                        in_vals.push(trial);
                    } else {
                        out_pts.push([z, y, x]);
                        out_vals.push(trial);
                    }
                }
            }
        }

        let speed = crate::native_support::rebuild_image(vec![1.0f32; n], dims, image, backend)?;
        let mut out = vec![0.0f32; n];
        if !out_pts.is_empty() {
            let t = FastMarchingFilter {
                trial_points: out_pts,
                initial_trial_values: out_vals,
                normalization_factor: 1.0,
                stopping_value: f64::MAX / 2.0,
            }
            .apply_native(&speed, backend)?;
            let (tv, _) = ritk_tensor_ops::native::extract_image_vec(&t)?;
            for i in 0..n {
                if cval(i) > 0.0 {
                    out[i] = tv[i];
                }
            }
        }
        if !in_pts.is_empty() {
            let t = FastMarchingFilter {
                trial_points: in_pts,
                initial_trial_values: in_vals,
                normalization_factor: 1.0,
                stopping_value: f64::MAX / 2.0,
            }
            .apply_native(&speed, backend)?;
            let (tv, _) = ritk_tensor_ops::native::extract_image_vec(&t)?;
            for i in 0..n {
                if cval(i) <= 0.0 {
                    out[i] = -tv[i];
                }
            }
        }
        crate::native_support::rebuild_image(out, dims, image, backend)
    }
}

#[cfg(test)]
#[path = "tests_reinitialize_level_set.rs"]
mod tests_reinitialize_level_set;
