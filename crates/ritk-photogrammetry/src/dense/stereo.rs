//! Working-resolution ZNCC multi-view patch stereo and geometric depth consistency filtering.

use crate::raster::RgbImage;
use crate::sfm::{Camera, Solution};
use leto::{FixedMatrix, Vector3};

/// Maximum working-resolution long dimension for fast stereo matching.
const MAX_WORK_DIM: u32 = 384;
/// Number of inverse-depth steps during coarse 9-point sweep.
pub(super) const COARSE_STEPS: usize = 48;
/// Half-window fine steps around each top coarse peak.
pub(super) const FINE_HALF_STEPS: isize = 4;
/// Minimum reference patch variance to reject flat/featureless white-sheet pixels.
pub(super) const MIN_REF_VAR: f32 = 2.25;
/// Minimum neighbor patch variance to prevent flat-background false correlation.
pub(super) const MIN_NB_VAR: f32 = 1.5;
/// Minimum aggregated top-K ZNCC score to accept a depth measurement.
pub(super) const MIN_ZNCC: f32 = 0.45;
/// Maximum number of calibrated stereo neighbors per reference view.
pub(super) const MAX_NEIGHBORS: usize = 6;
/// 9-point coarse patch offsets (strided `5x5` window).
pub(super) const COARSE_OFFSETS: [(f64, f64); 9] = [
    (-2.0, -2.0),
    (0.0, -2.0),
    (2.0, -2.0),
    (-2.0, 0.0),
    (0.0, 0.0),
    (2.0, 0.0),
    (-2.0, 2.0),
    (0.0, 2.0),
    (2.0, 2.0),
];
/// Full `5x5` patch offsets for fine ZNCC matching.
pub(super) const FINE_OFFSETS: [(f64, f64); 25] = [
    (-2.0, -2.0),
    (-1.0, -2.0),
    (0.0, -2.0),
    (1.0, -2.0),
    (2.0, -2.0),
    (-2.0, -1.0),
    (-1.0, -1.0),
    (0.0, -1.0),
    (1.0, -1.0),
    (2.0, -1.0),
    (-2.0, 0.0),
    (-1.0, 0.0),
    (0.0, 0.0),
    (1.0, 0.0),
    (2.0, 0.0),
    (-2.0, 1.0),
    (-1.0, 1.0),
    (0.0, 1.0),
    (1.0, 1.0),
    (2.0, 1.0),
    (-2.0, 2.0),
    (-1.0, 2.0),
    (0.0, 2.0),
    (1.0, 2.0),
    (2.0, 2.0),
];

/// Pinhole camera model with shared single radial distortion coefficient `k1`.
#[derive(Clone, Copy, Debug)]
pub(super) struct CameraModel {
    pub focal: f64,
    pub k1: f64,
    pub cx: f64,
    pub cy: f64,
}

impl CameraModel {
    pub(super) fn project(&self, p_cam: Vector3<f64>) -> Option<[f64; 2]> {
        if !p_cam.iter().all(|v| v.is_finite()) || p_cam.z <= 1e-4 {
            return None;
        }
        let inv_z = 1.0 / p_cam.z;
        let un = p_cam.x * inv_z;
        let vn = p_cam.y * inv_z;
        let r2 = un * un + vn * vn;
        if !r2.is_finite() || r2 > 16.0 {
            return None;
        }
        let d = 1.0 + self.k1 * r2;
        if !d.is_finite() || d <= 0.1 {
            return None;
        }
        let u = self.focal * d * un + self.cx;
        let v = self.focal * d * vn + self.cy;
        (u.is_finite() && v.is_finite()).then_some([u, v])
    }

    /// Unproject pixel coordinates to unnormalized camera ray `[x/z, y/z, 1.0]`.
    pub(super) fn unproject_ray_cam(&self, px: [f64; 2]) -> Option<Vector3<f64>> {
        if !self.focal.is_finite() || self.focal <= 1e-6 {
            return None;
        }
        let xd = (px[0] - self.cx) / self.focal;
        let yd = (px[1] - self.cy) / self.focal;
        if !xd.is_finite() || !yd.is_finite() {
            return None;
        }
        if self.k1.abs() < 1e-12 {
            return Some(Vector3::new(xd, yd, 1.0));
        }
        let rd = xd.hypot(yd);
        if rd < 1e-12 {
            return Some(Vector3::new(xd, yd, 1.0));
        }
        let mut rho = rd;
        for _ in 0..6 {
            let g = rho * (1.0 + self.k1 * rho * rho) - rd;
            let gp = 1.0 + 3.0 * self.k1 * rho * rho;
            if !gp.is_finite() || gp <= 0.1 {
                return None;
            }
            let step = g / gp;
            rho -= step;
            if !rho.is_finite() || rho < 0.0 {
                return None;
            }
            if step.abs() < 1e-12 {
                break;
            }
        }
        let scale = rho / rd;
        Some(Vector3::new(xd * scale, yd * scale, 1.0))
    }
}

/// Camera center `C = -R^T t` in world coordinates (mm).
#[inline]
pub(super) fn camera_center(cam: &Camera) -> Vector3<f64> {
    -(cam.rotation_leto().transpose() * cam.translation_leto())
}

/// Centered subject foreground mask excluding background edges and bottom hand region.
#[inline]
pub(super) fn in_subject_mask(x: f64, y: f64, w: f64, h: f64) -> bool {
    if w <= 0.0 || h <= 0.0 {
        return false;
    }
    let nx = (x / w - 0.5) / 0.39;
    let ny = (y / h - 0.47) / 0.345;
    nx * nx + ny * ny < 1.0 && (y / h) < 0.765
}

/// Axis-aligned metric bounding box around the subject in world coordinates (mm).
#[derive(Clone, Copy, Debug)]
pub(super) struct SubjectRoi {
    pub min: [f64; 3],
    pub max: [f64; 3],
    pub center: Vector3<f64>,
}

impl SubjectRoi {
    pub(super) fn from_solution(solution: &Solution) -> Result<Self, String> {
        let mut axes: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for pt in solution.points.iter().flatten() {
            if pt.iter().all(|v| v.is_finite()) {
                axes[0].push(pt[0]);
                axes[1].push(pt[1]);
                axes[2].push(pt[2]);
            }
        }
        if axes[0].len() < 6 {
            return Err("Insufficient finite sparse points to bound subject ROI".into());
        }

        let mut lo = [0.0; 3];
        let mut hi = [0.0; 3];
        for a in 0..3 {
            axes[a].sort_by(f64::total_cmp);
            let n = axes[a].len();
            let p5 = axes[a][n / 20];
            let p95 = axes[a][((n - 1) * 19) / 20];
            let mid = 0.5 * (p5 + p95);
            // A smooth jaw or scalp rarely supplies corners. Leave room for
            // stereo support beyond the sparse feature extent.
            let half = (0.5 * (p95 - p5) * 1.28 + 35.).clamp(25.0, 220.0);
            lo[a] = mid - half;
            hi[a] = mid + half;
        }
        let center = Vector3::new(
            0.5 * (lo[0] + hi[0]),
            0.5 * (lo[1] + hi[1]),
            0.5 * (lo[2] + hi[2]),
        );

        let mut cam_dists: Vec<f64> = solution
            .cameras
            .iter()
            .filter_map(Option::as_ref)
            .map(|c| (camera_center(c) - center).norm())
            .filter(|d| d.is_finite() && *d > 1.0)
            .collect();
        if !cam_dists.is_empty() {
            cam_dists.sort_by(f64::total_cmp);
            let max_half = (0.85 * cam_dists[cam_dists.len() / 2]).max(30.0);
            for a in 0..3 {
                let half = (0.5 * (hi[a] - lo[a])).min(max_half);
                lo[a] = center[a] - half;
                hi[a] = center[a] + half;
            }
        }
        Ok(Self {
            min: lo,
            max: hi,
            center,
        })
    }

    /// Intersect camera ray `C + z * R^T ray_cam` with this ROI box and return `[z_lo, z_hi]`.
    pub(super) fn ray_z_range(
        &self,
        r_t: FixedMatrix<f64, 3, 3>,
        origin: Vector3<f64>,
        ray_cam: Vector3<f64>,
    ) -> Option<(f64, f64)> {
        let dir = r_t * ray_cam;
        let mut t_min = 10.0f64;
        let mut t_max = f64::INFINITY;
        for a in 0..3 {
            let d = dir[a];
            if d.abs() < 1e-12 {
                if origin[a] < self.min[a] || origin[a] > self.max[a] {
                    return None;
                }
            } else {
                let inv_d = 1.0 / d;
                let mut t0 = (self.min[a] - origin[a]) * inv_d;
                let mut t1 = (self.max[a] - origin[a]) * inv_d;
                if t0 > t1 {
                    std::mem::swap(&mut t0, &mut t1);
                }
                t_min = t_min.max(t0);
                t_max = t_max.min(t1);
                if t_min > t_max {
                    return None;
                }
            }
        }
        (t_max > t_min + 2.0 && t_max.is_finite()).then_some((t_min, t_max))
    }
}

/// Downsampled shadow-lifted grayscale view prepared for ZNCC stereo matching.
#[derive(Clone, Debug)]
pub(super) struct WorkView {
    pub orig_index: usize,
    pub r: FixedMatrix<f64, 3, 3>,
    pub t: Vector3<f64>,
    pub center: Vector3<f64>,
    pub width: usize,
    pub height: usize,
    pub intr: CameraModel,
    pub luma: Vec<f32>,
}

impl WorkView {
    pub(super) fn from_rgb(
        orig_index: usize,
        img: &RgbImage,
        cam: &Camera,
        full_intr: CameraModel,
        gamma_lut: &[f32; 256],
    ) -> Self {
        let iw = img.width();
        let ih = img.height();
        let scale = (iw.max(ih) / MAX_WORK_DIM).max(1) as usize;
        let w = (iw as usize / scale).max(1);
        let h = (ih as usize / scale).max(1);
        let raw = img.as_raw();
        let iw_u = iw as usize;

        let mut luma = vec![0.0f32; w * h];
        for wy in 0..h {
            let y0 = wy * scale;
            let y1 = (y0 + scale).min(ih as usize);
            for wx in 0..w {
                let x0 = wx * scale;
                let x1 = (x0 + scale).min(iw_u);
                let mut sum = 0.0f32;
                let mut cnt = 0.0f32;
                for y in y0..y1 {
                    let row = y * iw_u * 3;
                    for x in x0..x1 {
                        let off = row + x * 3;
                        let r = raw[off] as f32;
                        let g = raw[off + 1] as f32;
                        let b = raw[off + 2] as f32;
                        sum += 0.299 * r + 0.587 * g + 0.114 * b;
                        cnt += 1.0;
                    }
                }
                let idx = ((sum / cnt.max(1.0)).round().clamp(0.0, 255.0)) as usize;
                luma[wy * w + wx] = gamma_lut[idx];
            }
        }

        let inv_s = 1.0 / scale as f64;
        Self {
            orig_index,
            r: cam.rotation_leto(),
            t: cam.translation_leto(),
            center: camera_center(cam),
            width: w,
            height: h,
            intr: CameraModel {
                focal: full_intr.focal * inv_s,
                k1: full_intr.k1,
                cx: full_intr.cx * inv_s,
                cy: full_intr.cy * inv_s,
            },
            luma,
        }
    }

    #[inline]
    pub(super) fn sample_luma(&self, u: f64, v: f64) -> Option<f32> {
        let px = u - 0.5;
        let py = v - 0.5;
        if !px.is_finite()
            || !py.is_finite()
            || px < 0.0
            || py < 0.0
            || px > (self.width.saturating_sub(1)) as f64
            || py > (self.height.saturating_sub(1)) as f64
        {
            return None;
        }
        let x0 = px.floor() as usize;
        let y0 = py.floor() as usize;
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);
        let fx = (px - x0 as f64) as f32;
        let fy = (py - y0 as f64) as f32;
        let i00 = self.luma[y0 * self.width + x0];
        let i10 = self.luma[y0 * self.width + x1];
        let i01 = self.luma[y1 * self.width + x0];
        let i11 = self.luma[y1 * self.width + x1];
        let top = i00 + (i10 - i00) * fx;
        let bot = i01 + (i11 - i01) * fx;
        Some(top + (bot - top) * fy)
    }
}

/// Build shadow-lifting gamma lookup table (`0.68`) to retain dark-band texture contrast.
pub(super) fn build_gamma_lut() -> [f32; 256] {
    let mut lut = [0.0f32; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        *slot = 255.0 * (i as f32 / 255.0).powf(0.68);
    }
    lut
}

/// Per-view working-resolution camera depth map (`0.0` where invalid).
#[derive(Clone, Debug)]
pub(super) struct DepthMap {
    pub width: usize,
    pub height: usize,
    pub depth_z: Vec<f32>,
    pub conf: Vec<f32>,
}

pub(super) use super::stereo_filter::filter_consistent_depths;
pub(super) use super::stereo_match::{estimate_depth_maps, select_neighbors};
