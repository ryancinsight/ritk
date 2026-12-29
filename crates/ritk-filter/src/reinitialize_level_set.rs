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

pub use coeus_spatial::redistance_sample;
use coeus_spatial::seed_distance;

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
        let out = self.reinitialize(&vals, dims, image.spacing().to_array())?;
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
        let out = self.reinitialize(&vals, dims, image.spacing().to_array())?;
        crate::native_support::rebuild_image(out, dims, image, backend)
    }

    fn reinitialize(&self, vals: &[f32], dims: [usize; 3], sp: [f64; 3]) -> Result<Vec<f32>> {
        validate_finite_input(vals, self.level_set_value)?;
        let [nz, ny, nx] = dims;
        let n = nz * ny * nx;
        let level = self.level_set_value;
        let idx = |z: usize, y: usize, x: usize| (z * ny + y) * nx + x;
        let cval = |i: usize| f64::from(vals[i]) - level;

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

        let speed = vec![1.0; n];
        let mut out = vec![0.0; n];
        for (inside, trial_points, initial_trial_values) in
            [(false, out_pts, out_vals), (true, in_pts, in_vals)]
        {
            if trial_points.is_empty() {
                continue;
            }
            let times = FastMarchingFilter {
                trial_points,
                initial_trial_values,
                ..Default::default()
            }
            .propagate(&speed, dims, sp);
            for (i, time) in times.into_iter().enumerate() {
                if (cval(i) <= 0.0) == inside {
                    out[i] = if inside { -time } else { time };
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
#[path = "tests_reinitialize_level_set.rs"]
mod tests_reinitialize_level_set;
