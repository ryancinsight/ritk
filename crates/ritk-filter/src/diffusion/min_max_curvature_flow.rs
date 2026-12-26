//! Min/max curvature flow (`itk::MinMaxCurvatureFlowImageFilter`).
//!
//! # Mathematical Specification
//!
//! Min/max curvature flow is mean curvature flow whose speed is gated to suppress
//! the smoothing of features finer than a stencil of radius `R`: each voxel's
//! curvature-flow speed `v = |∇I|·κ` is replaced by `max(v, 0)` when the
//! `R`-sphere average of the neighbourhood is below a directional threshold, and
//! by `min(v, 0)` otherwise.  The threshold is the average of the two (2-D) or
//! four (3-D) neighbourhood samples perpendicular to the gradient at distance
//! `R` (ITK `MinMaxCurvatureFlowFunction::ComputeThreshold`).
//!
//! The base curvature-flow update reuses the exact discretization of
//! [`CurvatureFlowImageFilter`](super::CurvatureFlowImageFilter) (speed
//! `= N / |∇I|²`), and each iteration advances by `time_step`, split where the
//! spacing needs it (`StableSteps`). The stencil radius only sets where the gate
//! looks.
//!
//! # ITK / SimpleITK parity
//! Released ITK (5.4.8, SimpleITK 2.6.0) differs in two ways, which #1246 reports
//! as ITK defects:
//!
//! - It divides the time step by `R²`. In 2-D the result here is float-exact to
//!   `sitk.MinMaxCurvatureFlow` called with `time_step · R²`.
//! - In 3-D it places the threshold samples with a gradient of length `R` and
//!   the single-quadrant `atan(g_y / g_x)`, so for `R ≥ 2`, or where the gradient
//!   points towards −x, they are not perpendicular to the gradient. Here they
//!   always are; see `perpendicular_axes`.

use super::StableSteps;
use ritk_image::tensor::Backend;
use ritk_image::Image;
use ritk_tensor_ops::{extract_vec, rebuild};

/// Denominator floor below which curvature is treated as zero (flat region).
const GRAD_MAG_EPSILON: f64 = 1e-9;

/// Configuration for [`MinMaxCurvatureFlowImageFilter`].
#[derive(Debug, Clone, Copy)]
pub struct MinMaxCurvatureFlowConfig {
    /// Number of evolution iterations (ITK default 5).
    pub num_iterations: usize,
    /// Time step of one iteration (ITK default 0.05). A step too long for the
    /// spacing is taken as several shorter ones (#1215).
    pub time_step: f32,
    /// Stencil radius `R` for the min/max gate (ITK default 2).
    pub stencil_radius: usize,
}

impl Default for MinMaxCurvatureFlowConfig {
    fn default() -> Self {
        Self {
            num_iterations: 5,
            time_step: 0.05,
            stencil_radius: 2,
        }
    }
}

/// Min/max curvature flow filter.
#[derive(Debug, Clone, Copy)]
pub struct MinMaxCurvatureFlowImageFilter {
    /// Filter configuration.
    pub config: MinMaxCurvatureFlowConfig,
}

impl MinMaxCurvatureFlowImageFilter {
    /// Construct with the given configuration.
    pub fn new(config: MinMaxCurvatureFlowConfig) -> Self {
        Self { config }
    }

    /// Apply min/max curvature flow to a 3-D image (`z = 1` is treated as 2-D).
    pub fn apply<B: Backend>(&self, image: &Image<f32, B, 3>) -> anyhow::Result<Image<f32, B, 3>> {
        let (vals_vec, dims) = extract_vec(image)?;
        let sp = image.spacing();
        let spacing = [sp[0], sp[1], sp[2]];
        let steps =
            StableSteps::for_curvature_flow(f64::from(self.config.time_step), dims, spacing)?;
        let result = min_max_curvature_flow_evolve(&vals_vec, dims, spacing, &self.config, steps);
        Ok(rebuild(result, dims, image))
    }

    /// Coeus-native sister of [`MinMaxCurvatureFlowImageFilter::apply`].
    ///
    /// Runs the identical directional-threshold min/max curvature-flow evolution
    /// via the shared `min_max_curvature_flow_evolve` host core on the image's
    /// contiguous host buffer, so the result is bitwise-identical to the Coeus
    /// path. No Coeus tensor is constructed. Spatial metadata is preserved.
    ///
    /// # Errors
    /// Returns an error when the image tensor is not host-addressable/contiguous
    /// or the rebuilt image fails shape validation.
    pub fn apply_native<B>(
        &self,
        image: &ritk_image::Image<f32, B, 3>,
        backend: &B,
    ) -> anyhow::Result<ritk_image::Image<f32, B, 3>>
    where
        B: coeus_core::ComputeBackend,
        B::DeviceBuffer<f32>: coeus_core::CpuAddressableStorage<f32>,
    {
        let sp = image.spacing();
        let spacing = [sp[0], sp[1], sp[2]];
        let steps = StableSteps::for_curvature_flow(
            f64::from(self.config.time_step),
            image.shape(),
            spacing,
        )?;
        crate::native_support::map_flat_image(image, backend, |vals, dims| {
            min_max_curvature_flow_evolve(vals, dims, spacing, &self.config, steps)
        })
    }
}

/// Substrate-agnostic host core for [`MinMaxCurvatureFlowImageFilter`]: the
/// directional-threshold min/max curvature-flow explicit-Euler evolution on a
/// flat z-major buffer (`f32` double buffer with `f64` per-voxel arithmetic to
/// match ITK's image-pixel-type accumulation). Single source of truth for the
/// Coeus [`apply`](MinMaxCurvatureFlowImageFilter::apply) and Coeus-native
/// [`apply_native`](MinMaxCurvatureFlowImageFilter::apply_native) paths.
fn min_max_curvature_flow_evolve(
    vals: &[f32],
    dims: [usize; 3],
    spacing: [f64; 3],
    config: &MinMaxCurvatureFlowConfig,
    steps: StableSteps,
) -> Vec<f32> {
    assert!(
        config.stencil_radius >= 1,
        "MinMaxCurvatureFlowImageFilter: stencil_radius must be >= 1, got {}",
        config.stencil_radius
    );
    let [nz, ny, nx] = dims;
    let n = nz * ny * nx;
    let slab = ny * nx;
    let r = config.stencil_radius as isize;
    let two_d = nz == 1;
    let dt = steps.dt;

    let (sphere, sphere_w) = sphere_offsets(r, two_d);
    let rf = r as f64;

    let inv_sp = [1.0 / spacing[2], 1.0 / spacing[1], 1.0 / spacing[0]];

    let mut cur: Vec<f32> = vals.to_vec();

    // Reusable f32 double buffer: ITK rounds each iteration to the image pixel
    // type (f32), so storing f32 halves memory and drops the final cast copy
    // while keeping per-voxel math in f64 (bit-identical).
    let mut next: Vec<f32> = vec![0.0f32; n];
    for _ in 0..config.num_iterations * steps.count {
        {
            // Shared borrow of `cur` outlives the moirai scope; moirai
            // uses scoped threads so non-'static borrows are safe.
            let cur_ref: &[f32] = &cur;
            moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(
                &mut next,
                slab,
                |iz, iz_out| {
                    let get = |zz: isize, yy: isize, xx: isize| -> f64 {
                        let zc = zz.clamp(0, nz as isize - 1) as usize;
                        let yc = yy.clamp(0, ny as isize - 1) as usize;
                        let xc = xx.clamp(0, nx as isize - 1) as usize;
                        cur_ref[zc * slab + yc * nx + xc] as f64
                    };
                    for rem in 0..slab {
                        let iy = rem / nx;
                        let ix = rem - iy * nx;
                        let (z, y, x) = (iz as isize, iy as isize, ix as isize);
                        let c = cur_ref[iz * slab + rem] as f64;
                        let (mut speed, dx_, dy_, dz_) = curvature_speed(&get, z, y, x, c, inv_sp);

                        if speed != 0.0 {
                            let threshold = if two_d {
                                threshold_2d(&get, z, y, x, dx_, dy_, rf)
                            } else {
                                threshold_3d(&get, z, y, x, dx_, dy_, dz_, rf)
                            };
                            // Sphere average (normalized inner product).
                            let mut avg = 0.0;
                            for o in &sphere {
                                avg += sphere_w * get(z + o[0], y + o[1], x + o[2]);
                            }
                            speed = if avg < threshold {
                                speed.max(0.0)
                            } else {
                                speed.min(0.0)
                            };
                        }
                        // ITK accumulates in the image pixel type (f32); round each
                        // iteration to f32 so high-dynamic-range volumes match bit-exactly.
                        iz_out[rem] = (c + dt * speed) as f32;
                    }
                },
            );
        }
        std::mem::swap(&mut cur, &mut next);
    }

    cur
}

/// Build the normalized Euclidean-ball stencil offsets of radius `r` (`z`-axis
/// omitted when `two_d`).
fn sphere_offsets(r: isize, two_d: bool) -> (Vec<[isize; 3]>, f64) {
    let mut sphere = Vec::new();
    let zr = if two_d { 0 } else { r };
    for dz in -zr..=zr {
        for dy in -r..=r {
            for dx in -r..=r {
                if dz * dz + dy * dy + dx * dx <= r * r {
                    sphere.push([dz, dy, dx]);
                }
            }
        }
    }
    let w = 1.0 / sphere.len() as f64;
    (sphere, w)
}

/// Mean curvature-flow speed `N / |∇I|²` at a voxel, plus the first derivatives
/// `(dx, dy, dz)` (reused by the directional threshold).  Matches the covered
/// [`CurvatureFlowImageFilter`](super::CurvatureFlowImageFilter) discretization.
fn curvature_speed<F: Fn(isize, isize, isize) -> f64>(
    get: &F,
    z: isize,
    y: isize,
    x: isize,
    c: f64,
    inv_sp: [f64; 3],
) -> (f64, f64, f64, f64) {
    let dx_ = (get(z, y, x + 1) - get(z, y, x - 1)) * 0.5 * inv_sp[0];
    let dy_ = (get(z, y + 1, x) - get(z, y - 1, x)) * 0.5 * inv_sp[1];
    let dz_ = (get(z + 1, y, x) - get(z - 1, y, x)) * 0.5 * inv_sp[2];
    let dxx = (get(z, y, x + 1) - 2.0 * c + get(z, y, x - 1)) * inv_sp[0] * inv_sp[0];
    let dyy = (get(z, y + 1, x) - 2.0 * c + get(z, y - 1, x)) * inv_sp[1] * inv_sp[1];
    let dzz = (get(z + 1, y, x) - 2.0 * c + get(z - 1, y, x)) * inv_sp[2] * inv_sp[2];
    let dxy = (get(z, y + 1, x + 1) - get(z, y + 1, x - 1) - get(z, y - 1, x + 1)
        + get(z, y - 1, x - 1))
        * 0.25
        * inv_sp[0]
        * inv_sp[1];
    let dxz = (get(z + 1, y, x + 1) - get(z + 1, y, x - 1) - get(z - 1, y, x + 1)
        + get(z - 1, y, x - 1))
        * 0.25
        * inv_sp[0]
        * inv_sp[2];
    let dyz = (get(z + 1, y + 1, x) - get(z + 1, y - 1, x) - get(z - 1, y + 1, x)
        + get(z - 1, y - 1, x))
        * 0.25
        * inv_sp[1]
        * inv_sp[2];
    let num = dxx * (dy_ * dy_ + dz_ * dz_)
        + dyy * (dx_ * dx_ + dz_ * dz_)
        + dzz * (dx_ * dx_ + dy_ * dy_)
        - 2.0 * dx_ * dy_ * dxy
        - 2.0 * dx_ * dz_ * dxz
        - 2.0 * dy_ * dz_ * dyz;
    let grad_sq = dx_ * dx_ + dy_ * dy_ + dz_ * dz_;
    let speed = if grad_sq > GRAD_MAG_EPSILON {
        num / grad_sq
    } else {
        0.0
    };
    (speed, dx_, dy_, dz_)
}

/// Configuration for [`BinaryMinMaxCurvatureFlowImageFilter`].
#[derive(Debug, Clone, Copy)]
pub struct BinaryMinMaxCurvatureFlowConfig {
    /// Number of evolution iterations (ITK default 5).
    pub num_iterations: usize,
    /// Time step of one iteration (ITK default 0.05). A step too long for the
    /// spacing is taken as several shorter ones (#1215).
    pub time_step: f32,
    /// Stencil radius `R` (ITK default 2).
    pub stencil_radius: usize,
    /// Scalar gate threshold (ITK default 0.0).
    pub threshold: f64,
}

impl Default for BinaryMinMaxCurvatureFlowConfig {
    fn default() -> Self {
        Self {
            num_iterations: 5,
            time_step: 0.05,
            stencil_radius: 2,
            threshold: 0.0,
        }
    }
}

/// Binary min/max curvature flow (`itk::BinaryMinMaxCurvatureFlowImageFilter`).
///
/// Like [`MinMaxCurvatureFlowImageFilter`] but the speed gate compares the
/// `R`-sphere average to a fixed scalar `threshold`: `avg < threshold ⇒
/// min(v, 0)`, else `max(v, 0)` (note the direction is opposite to the
/// directional-threshold variant).  Float-exact to `sitk.BinaryMinMaxCurvatureFlow`.
#[derive(Debug, Clone, Copy)]
pub struct BinaryMinMaxCurvatureFlowImageFilter {
    /// Filter configuration.
    pub config: BinaryMinMaxCurvatureFlowConfig,
}

impl BinaryMinMaxCurvatureFlowImageFilter {
    /// Construct with the given configuration.
    pub fn new(config: BinaryMinMaxCurvatureFlowConfig) -> Self {
        Self { config }
    }

    /// Apply binary min/max curvature flow.
    pub fn apply<B: Backend>(&self, image: &Image<f32, B, 3>) -> anyhow::Result<Image<f32, B, 3>> {
        let (vals_vec, dims) = extract_vec(image)?;
        let sp = image.spacing();
        let spacing = [sp[0], sp[1], sp[2]];
        let steps =
            StableSteps::for_curvature_flow(f64::from(self.config.time_step), dims, spacing)?;
        let result =
            binary_min_max_curvature_flow_evolve(&vals_vec, dims, spacing, &self.config, steps);
        Ok(rebuild(result, dims, image))
    }

    /// Coeus-native sister of [`BinaryMinMaxCurvatureFlowImageFilter::apply`].
    ///
    /// Runs the identical scalar-threshold binary min/max curvature-flow
    /// evolution via the shared `binary_min_max_curvature_flow_evolve` host
    /// core on the image's contiguous host buffer, so the result is
    /// bitwise-identical to the Coeus path. No tensor is constructed.
    /// Spatial metadata is preserved.
    ///
    /// # Errors
    /// Returns an error when the image tensor is not host-addressable/contiguous
    /// or the rebuilt image fails shape validation.
    pub fn apply_native<B>(
        &self,
        image: &ritk_image::Image<f32, B, 3>,
        backend: &B,
    ) -> anyhow::Result<ritk_image::Image<f32, B, 3>>
    where
        B: coeus_core::ComputeBackend,
        B::DeviceBuffer<f32>: coeus_core::CpuAddressableStorage<f32>,
    {
        let sp = image.spacing();
        let spacing = [sp[0], sp[1], sp[2]];
        let steps = StableSteps::for_curvature_flow(
            f64::from(self.config.time_step),
            image.shape(),
            spacing,
        )?;
        crate::native_support::map_flat_image(image, backend, |vals, dims| {
            binary_min_max_curvature_flow_evolve(vals, dims, spacing, &self.config, steps)
        })
    }
}

/// Substrate-agnostic host core for [`BinaryMinMaxCurvatureFlowImageFilter`]:
/// the scalar-threshold binary min/max curvature-flow explicit-Euler evolution
/// on a flat z-major buffer. Single source of truth for the Coeus
/// [`apply`](BinaryMinMaxCurvatureFlowImageFilter::apply) and Coeus-native
/// [`apply_native`](BinaryMinMaxCurvatureFlowImageFilter::apply_native) paths.
fn binary_min_max_curvature_flow_evolve(
    vals: &[f32],
    dims: [usize; 3],
    spacing: [f64; 3],
    config: &BinaryMinMaxCurvatureFlowConfig,
    steps: StableSteps,
) -> Vec<f32> {
    assert!(
        config.stencil_radius >= 1,
        "BinaryMinMaxCurvatureFlowImageFilter: stencil_radius must be >= 1, got {}",
        config.stencil_radius
    );
    let [nz, ny, nx] = dims;
    let n = nz * ny * nx;
    let slab = ny * nx;
    let r = config.stencil_radius as isize;
    let two_d = nz == 1;
    let dt = steps.dt;
    let thr = config.threshold;
    let (sphere, sphere_w) = sphere_offsets(r, two_d);

    let inv_sp = [1.0 / spacing[2], 1.0 / spacing[1], 1.0 / spacing[0]];

    let mut cur: Vec<f32> = vals.to_vec();
    // Reusable f32 double buffer (see the min/max path above): halves memory
    // and drops the final cast copy while keeping per-voxel math in f64.
    let mut next: Vec<f32> = vec![0.0f32; n];
    for _ in 0..config.num_iterations * steps.count {
        {
            let cur_ref: &[f32] = &cur;
            moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(
                &mut next,
                slab,
                |iz, iz_out| {
                    let get = |zz: isize, yy: isize, xx: isize| -> f64 {
                        let zc = zz.clamp(0, nz as isize - 1) as usize;
                        let yc = yy.clamp(0, ny as isize - 1) as usize;
                        let xc = xx.clamp(0, nx as isize - 1) as usize;
                        cur_ref[zc * slab + yc * nx + xc] as f64
                    };
                    for rem in 0..slab {
                        let iy = rem / nx;
                        let ix = rem - iy * nx;
                        let (z, y, x) = (iz as isize, iy as isize, ix as isize);
                        let c = cur_ref[iz * slab + rem] as f64;
                        let (mut speed, _, _, _) = curvature_speed(&get, z, y, x, c, inv_sp);
                        if speed != 0.0 {
                            let mut avg = 0.0;
                            for o in &sphere {
                                avg += sphere_w * get(z + o[0], y + o[1], x + o[2]);
                            }
                            speed = if avg < thr {
                                speed.min(0.0)
                            } else {
                                speed.max(0.0)
                            };
                        }
                        // ITK accumulates in the image pixel type (f32); round each
                        // iteration to f32 so high-dynamic-range volumes match bit-exactly.
                        iz_out[rem] = (c + dt * speed) as f32;
                    }
                },
            );
        }
        std::mem::swap(&mut cur, &mut next);
    }
    cur
}

/// ITK `Math::Round` for non-negative arguments: round half up.
#[inline]
fn round_pos(v: f64) -> isize {
    (v + 0.5).floor() as isize
}

/// 2-D directional threshold (`Dispatch<2>`): average of the two neighbourhood
/// samples perpendicular to the gradient at distance `R`.
fn threshold_2d<F: Fn(isize, isize, isize) -> f64>(
    get: &F,
    z: isize,
    y: isize,
    x: isize,
    dx_: f64,
    dy_: f64,
    r: f64,
) -> f64 {
    let gm = (dx_ * dx_ + dy_ * dy_).sqrt();
    if gm == 0.0 {
        return 0.0;
    }
    let gm2 = gm / r;
    let gg0 = dx_ / gm2; // along x
    let gg1 = dy_ / gm2; // along y
                         // Offsets are relative to the stencil centre R; subtract R to get image deltas.
    let p1y = round_pos(r + gg0) - r as isize;
    let p1x = round_pos(r - gg1) - r as isize;
    let p2y = round_pos(r - gg0) - r as isize;
    let p2x = round_pos(r + gg1) - r as isize;
    (get(z, y + p1y, x + p1x) + get(z, y + p2y, x + p2x)) * 0.5
}

/// Two unit vectors perpendicular to the gradient `(gx, gy, gz)` and to each
/// other, or `None` where the gradient is zero.
///
/// With `u` the unit gradient and `ρ = √(u_x² + u_y²)`, these are
/// `(u_z u_x / ρ, u_z u_y / ρ, −ρ)` and `(−u_y / ρ, u_x / ρ, 0)`: the polar and
/// azimuthal axes at `u`, which ITK builds from the angles. Their products with
/// `u` are `u_z ρ − ρ u_z` and `0` for every gradient. Taking the azimuth as
/// `atan(g_y / g_x)` loses the sign of `g_x`, and the first product becomes
/// `−2 u_z ρ` for half of all directions.
fn perpendicular_axes(gx: f64, gy: f64, gz: f64) -> Option<[[f64; 3]; 2]> {
    let length = (gx * gx + gy * gy + gz * gz).sqrt();
    if length == 0.0 {
        return None;
    }
    let (ux, uy, uz) = (gx / length, gy / length, gz / length);
    let rho = (ux * ux + uy * uy).sqrt();
    // Along z every azimuth is valid.
    let (cos, sin) = if rho > 0.0 {
        (ux / rho, uy / rho)
    } else {
        (1.0, 0.0)
    };
    Some([[uz * cos, uz * sin, -rho], [-sin, cos, 0.0]])
}

/// 3-D directional threshold (`Dispatch<3>`): average of the four neighbourhood
/// samples perpendicular to the gradient at distance `R`.
#[expect(clippy::too_many_arguments, reason = "ratchet RITK-LINT-1")]
fn threshold_3d<F: Fn(isize, isize, isize) -> f64>(
    get: &F,
    z: isize,
    y: isize,
    x: isize,
    dx_: f64,
    dy_: f64,
    dz_: f64,
    r: f64,
) -> f64 {
    let Some(axes) = perpendicular_axes(dx_, dy_, dz_) else {
        return 0.0;
    };
    let sample = |[ax, ay, az]: [f64; 3], distance: f64| {
        let offset = |component: f64| round_pos(r + distance * component) - r as isize;
        get(z + offset(az), y + offset(ay), x + offset(ax))
    };
    let sum: f64 = axes
        .iter()
        .map(|&axis| sample(axis, r) + sample(axis, -r))
        .sum();
    sum * 0.25
}

#[cfg(test)]
#[path = "tests_min_max_curvature_flow.rs"]
mod tests;

#[cfg(test)]
mod tests_native {
    use super::{
        BinaryMinMaxCurvatureFlowConfig, BinaryMinMaxCurvatureFlowImageFilter,
        MinMaxCurvatureFlowConfig, MinMaxCurvatureFlowImageFilter,
    };
    use crate::native_support::{assert_coeus_matches_coeus, make_native_image, native_vals};
    use coeus_core::SequentialBackend;

    #[test]
    fn min_max_matches_coeus() {
        let vals: Vec<f32> = (0..60).map(|i| ((i * 13) % 19) as f32).collect();
        assert_coeus_matches_coeus(
            vals,
            [3, 4, 5],
            |img| {
                MinMaxCurvatureFlowImageFilter::new(MinMaxCurvatureFlowConfig::default())
                    .apply(img)
                    .expect("coeus min/max curvature flow")
            },
            |img, backend| {
                MinMaxCurvatureFlowImageFilter::new(MinMaxCurvatureFlowConfig::default())
                    .apply_native(img, backend)
            },
        );
    }

    #[test]
    fn binary_min_max_matches_coeus() {
        let vals: Vec<f32> = (0..60).map(|i| ((i * 5) % 7) as f32).collect();
        assert_coeus_matches_coeus(
            vals,
            [3, 4, 5],
            |img| {
                BinaryMinMaxCurvatureFlowImageFilter::new(BinaryMinMaxCurvatureFlowConfig::default())
                    .apply(img)
                    .expect("coeus binary min/max curvature flow")
            },
            |img, backend| {
                BinaryMinMaxCurvatureFlowImageFilter::new(BinaryMinMaxCurvatureFlowConfig::default())
                    .apply_native(img, backend)
            },
        );
    }

    #[test]
    fn oracle_constant_field_preserved() {
        // Both variants gate the curvature speed to 0 on a constant field
        // (all derivatives 0), so the field is a fixed point of the evolution.
        let img = make_native_image(vec![4.0f32; 64], [4, 4, 4]);
        let out = MinMaxCurvatureFlowImageFilter::new(MinMaxCurvatureFlowConfig::default())
            .apply_native(&img, &SequentialBackend)
            .expect("native min/max curvature flow");
        for &v in &native_vals(&out) {
            assert_eq!(v, 4.0, "constant field must be a fixed point, got {v}");
        }
    }
}
