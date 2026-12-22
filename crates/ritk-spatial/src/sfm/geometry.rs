//! Camera projection model, SO(3) helpers, essential-matrix RANSAC, and triangulation.

use super::Camera;
use leto::{Array2, FixedMatrix, FixedVector, Vector2, Vector3};
use leto_ops::svd_decompose;

/// Deterministic SplitMix64 PRNG helper (zero external RNG dependencies).
#[inline]
pub(super) const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Skew-symmetric cross-product matrix `[v]_x` satisfying `[v]_x w = v x w`.
#[inline]
pub(super) fn skew(v: Vector3<f64>) -> FixedMatrix<f64, 3, 3> {
    FixedMatrix::cross_matrix(v)
}

/// Exponential map on `SO(3)` via Rodrigues' formula with small-angle Taylor series.
pub(super) fn so3_exp(w: Vector3<f64>) -> FixedMatrix<f64, 3, 3> {
    let theta2 = w.norm_squared();
    if theta2 < 1e-12 {
        let k = skew(w);
        return FixedMatrix::identity() + k + (k * k) * 0.5;
    }
    FixedMatrix::from_rotation_vector(w)
}

/// Camera center `C = -R^T t` in world coordinates.
#[inline]
pub(super) fn camera_center(cam: &Camera) -> Vector3<f64> {
    -(cam.r.transpose() * cam.t)
}

/// Construct a camera from rotation `R` and world-frame center `C`.
#[inline]
pub(super) fn camera_from_center(r: FixedMatrix<f64, 3, 3>, c: Vector3<f64>) -> Camera {
    Camera { r, t: -(r * c) }
}

/// Shared pinhole intrinsics with single radial distortion term `k1`.
#[derive(Clone, Copy, Debug)]
pub(super) struct SimpleRadial {
    pub focal: f64,
    pub k1: f64,
    pub cx: f64,
    pub cy: f64,
}

/// Analytic projection and Jacobians for camera-center parameterization `X_c = R (X - C)`.
#[derive(Clone, Copy, Debug)]
pub(super) struct ProjectionJac {
    pub pred: [f64; 2],
    pub j_x: FixedMatrix<f64, 2, 3>,
    pub j_c: FixedMatrix<f64, 2, 3>,
    pub j_w: FixedMatrix<f64, 2, 3>,
    pub j_f: Vector2<f64>,
    pub j_k1: Vector2<f64>,
}

impl SimpleRadial {
    /// Project a camera-frame 3-D point into pixel coordinates.
    pub(super) fn project(&self, p_cam: Vector3<f64>) -> Option<[f64; 2]> {
        if !p_cam.as_array().iter().all(|v| v.is_finite()) || p_cam.z <= 1e-6 {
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

    /// Invert radial distortion from pixel coordinates to normalized undistorted `(x/z, y/z)`.
    pub(super) fn unproject_normalized(&self, px: [f64; 2]) -> Option<[f64; 2]> {
        if !self.focal.is_finite() || self.focal <= 1e-6 || !px[0].is_finite() || !px[1].is_finite()
        {
            return None;
        }
        let xd = (px[0] - self.cx) / self.focal;
        let yd = (px[1] - self.cy) / self.focal;
        if !xd.is_finite() || !yd.is_finite() {
            return None;
        }
        if self.k1.abs() < 1e-12 {
            return Some([xd, yd]);
        }
        let rd = xd.hypot(yd);
        if rd < 1e-12 {
            return Some([xd, yd]);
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
        let ux = xd * scale;
        let uy = yd * scale;
        (ux.is_finite() && uy.is_finite()).then_some([ux, uy])
    }

    /// Unit bearing vector in camera frame corresponding to a pixel observation.
    pub(super) fn bearing_cam(&self, px: [f64; 2]) -> Option<Vector3<f64>> {
        let [ux, uy] = self.unproject_normalized(px)?;
        let v = Vector3::new(ux, uy, 1.0);
        let n = v.norm();
        (n.is_finite() && n > 1e-12).then_some(v / n)
    }

    /// Reprojection error in pixels if `x_world` projects strictly in front of `cam`.
    pub(super) fn reproj_error_px(
        &self,
        cam: &Camera,
        x_world: [f64; 3],
        obs: [f64; 2],
    ) -> Option<f64> {
        let pc = cam.r * Vector3::from(x_world) + cam.t;
        let pred = self.project(pc)?;
        let err = (pred[0] - obs[0]).hypot(pred[1] - obs[1]);
        err.is_finite().then_some(err)
    }

    /// Analytic projection and Jacobians w.r.t. `(X, C, w_left, focal, k1)`.
    pub(super) fn project_jacobians(
        &self,
        cam: &Camera,
        x_world: [f64; 3],
    ) -> Option<ProjectionJac> {
        let xc = cam.r * Vector3::from(x_world) + cam.t;
        if !xc.as_array().iter().all(|v| v.is_finite()) || xc.z <= 1e-6 {
            return None;
        }
        let inv_z = 1.0 / xc.z;
        let un = xc.x * inv_z;
        let vn = xc.y * inv_z;
        let r2 = un * un + vn * vn;
        if !r2.is_finite() || r2 > 16.0 {
            return None;
        }
        let d = 1.0 + self.k1 * r2;
        if !d.is_finite() || d <= 0.1 {
            return None;
        }
        let f = self.focal;
        let pred = [f * d * un + self.cx, f * d * vn + self.cy];
        if !pred[0].is_finite() || !pred[1].is_finite() {
            return None;
        }

        let j_dist = FixedMatrix::from_rows([
            [
                f * (d + 2.0 * self.k1 * un * un),
                f * (2.0 * self.k1 * un * vn),
            ],
            [
                f * (2.0 * self.k1 * un * vn),
                f * (d + 2.0 * self.k1 * vn * vn),
            ],
        ]);
        let j_proj = FixedMatrix::from_rows([[inv_z, 0.0, -un * inv_z], [0.0, inv_z, -vn * inv_z]]);
        let j_xc = j_dist * j_proj;
        let j_x = j_xc * cam.r;
        let j_c = -j_x;
        let j_w = j_xc * (-skew(xc));
        let j_f = Vector2::new(d * un, d * vn);
        let j_k1 = Vector2::new(f * r2 * un, f * r2 * vn);

        Some(ProjectionJac {
            pred,
            j_x,
            j_c,
            j_w,
            j_f,
            j_k1,
        })
    }
}

/// Angle in degrees between viewing rays from `cam_a` and `cam_b` to `x_world`.
pub(super) fn parallax_angle_deg(cam_a: &Camera, cam_b: &Camera, x_world: [f64; 3]) -> f64 {
    let x = Vector3::from(x_world);
    let ra = x - camera_center(cam_a);
    let rb = x - camera_center(cam_b);
    let na = ra.norm();
    let nb = rb.norm();
    if !na.is_finite() || !nb.is_finite() || na <= 1e-12 || nb <= 1e-12 {
        return 0.0;
    }
    let ua = ra / na;
    let ub = rb / nb;
    ua.cross(ub).norm().atan2(ua.dot(ub)).to_degrees()
}

/// Two-view DLT triangulation using normalized undistorted coordinates `(x/z, y/z)`.
pub(super) fn triangulate_two_view(
    cam_a: &Camera,
    u_a: [f64; 2],
    cam_b: &Camera,
    u_b: [f64; 2],
) -> Option<[f64; 3]> {
    let mut a = vec![0.0_f64; 16];
    let p_a = [
        [cam_a.r[(0, 0)], cam_a.r[(0, 1)], cam_a.r[(0, 2)], cam_a.t.x],
        [cam_a.r[(1, 0)], cam_a.r[(1, 1)], cam_a.r[(1, 2)], cam_a.t.y],
        [cam_a.r[(2, 0)], cam_a.r[(2, 1)], cam_a.r[(2, 2)], cam_a.t.z],
    ];
    let p_b = [
        [cam_b.r[(0, 0)], cam_b.r[(0, 1)], cam_b.r[(0, 2)], cam_b.t.x],
        [cam_b.r[(1, 0)], cam_b.r[(1, 1)], cam_b.r[(1, 2)], cam_b.t.y],
        [cam_b.r[(2, 0)], cam_b.r[(2, 1)], cam_b.r[(2, 2)], cam_b.t.z],
    ];
    for c in 0..4 {
        a[c] = u_a[0] * p_a[2][c] - p_a[0][c];
        a[4 + c] = u_a[1] * p_a[2][c] - p_a[1][c];
        a[8 + c] = u_b[0] * p_b[2][c] - p_b[0][c];
        a[12 + c] = u_b[1] * p_b[2][c] - p_b[1][c];
    }
    let a_arr = Array2::from_shape_vec([4, 4], a).ok()?;
    let svd = svd_decompose(&a_arr.view()).ok()?;
    // `leto_ops::svd_decompose` returns V (n×k) with singular values descending.
    let v = &svd.right_singular_vectors;
    let w = v[[3, 3]];
    if !w.is_finite() || w.abs() < 1e-10 {
        return None;
    }
    let x = [v[[0, 3]] / w, v[[1, 3]] / w, v[[2, 3]] / w];
    if !x.iter().all(|v| v.is_finite()) {
        return None;
    }
    let za = (cam_a.r * Vector3::from(x) + cam_a.t).z;
    let zb = (cam_b.r * Vector3::from(x) + cam_b.t).z;
    (za.is_finite() && zb.is_finite() && za > 1e-4 && zb > 1e-4).then_some(x)
}

fn polish_point_gn(
    cams: &[&Camera],
    obs_px: &[[f64; 2]],
    inliers: &[usize],
    intr: SimpleRadial,
    mut x: [f64; 3],
    iters: usize,
) -> Option<[f64; 3]> {
    let mut lambda = 1e-3;
    let eval_cost = |pt: [f64; 3]| -> Option<f64> {
        let mut s = 0.0;
        for &i in inliers {
            let err = intr.reproj_error_px(cams[i], pt, obs_px[i])?;
            s += err * err;
        }
        s.is_finite().then_some(s)
    };
    let mut cur_cost = eval_cost(x)?;
    for _ in 0..iters {
        let mut h = FixedMatrix::<f64, 3, 3>::zeros();
        let mut g = FixedVector::<f64, 3>::zeros();
        for &i in inliers {
            let jac = intr.project_jacobians(cams[i], x)?;
            let r = FixedVector::new([jac.pred[0] - obs_px[i][0], jac.pred[1] - obs_px[i][1]]);
            let jt = jac.j_x.transpose();
            h += jt * jac.j_x;
            g += jt * r;
        }
        for d in 0..3 {
            h[(d, d)] += lambda * h[(d, d)].max(1e-6);
        }
        let Some(step) = h.solve_cholesky(&(-g)) else {
            break;
        };
        if !step.as_array().iter().all(|v| v.is_finite()) {
            break;
        }
        let cand = [x[0] + step[0], x[1] + step[1], x[2] + step[2]];
        if let Some(cc) = eval_cost(cand)
            && cc < cur_cost
        {
            let impr = cur_cost - cc;
            x = cand;
            cur_cost = cc;
            lambda = (lambda * 0.3).max(1e-7);
            if impr < 1e-7 {
                break;
            }
        } else {
            lambda = (lambda * 5.0).min(1e4);
        }
    }
    Some(x)
}

fn max_inlier_parallax_deg(cams: &[&Camera], inliers: &[usize], x: [f64; 3]) -> f64 {
    let mut best = 0.0f64;
    if inliers.len() <= 24 {
        for i in 0..inliers.len() {
            for j in (i + 1)..inliers.len() {
                best = best.max(parallax_angle_deg(cams[inliers[i]], cams[inliers[j]], x));
            }
        }
        return best;
    }
    let step = (inliers.len() / 16).max(1);
    let sample: Vec<usize> = inliers.iter().copied().step_by(step).collect();
    for i in 0..sample.len() {
        for j in (i + 1)..sample.len() {
            best = best.max(parallax_angle_deg(cams[sample[i]], cams[sample[j]], x));
        }
    }
    best
}

/// Robust multiview triangulation with deterministic pairwise seeding and GN polish.
pub(super) fn triangulate_multiview(
    cams: &[&Camera],
    obs_px: &[[f64; 2]],
    intr: SimpleRadial,
    min_angle_deg: f64,
    max_err_px: f64,
) -> Option<([f64; 3], Vec<usize>)> {
    let n = cams.len();
    if n < 2 || obs_px.len() != n {
        return None;
    }
    let mut norm_obs = Vec::with_capacity(n);
    for &px in obs_px {
        norm_obs.push(intr.unproject_normalized(px));
    }

    if n == 2 {
        let (Some(ua), Some(ub)) = (norm_obs[0], norm_obs[1]) else {
            return None;
        };
        let seed = triangulate_two_view(cams[0], ua, cams[1], ub)?;
        if parallax_angle_deg(cams[0], cams[1], seed) < min_angle_deg {
            return None;
        }
        let e0 = intr.reproj_error_px(cams[0], seed, obs_px[0])?;
        let e1 = intr.reproj_error_px(cams[1], seed, obs_px[1])?;
        if e0 > max_err_px * 1.5 || e1 > max_err_px * 1.5 {
            return None;
        }
        let polished = polish_point_gn(cams, obs_px, &[0, 1], intr, seed, 4).unwrap_or(seed);
        let p0 = intr.reproj_error_px(cams[0], polished, obs_px[0])?;
        let p1 = intr.reproj_error_px(cams[1], polished, obs_px[1])?;
        if p0 > max_err_px || p1 > max_err_px {
            return None;
        }
        if parallax_angle_deg(cams[0], cams[1], polished) < min_angle_deg {
            return None;
        }
        return Some((polished, vec![0, 1]));
    }

    let valid_idx: Vec<usize> = (0..n).filter(|&i| norm_obs[i].is_some()).collect();
    if valid_idx.len() < 2 {
        return None;
    }
    let sample: Vec<usize> = if valid_idx.len() <= 12 {
        valid_idx.clone()
    } else {
        (0..12)
            .map(|k| valid_idx[(k * (valid_idx.len() - 1)) / 11])
            .collect()
    };

    let mut best_seed: Option<([f64; 3], Vec<usize>, f64)> = None;
    for i in 0..sample.len() {
        let a = sample[i];
        let Some(ua) = norm_obs[a] else { continue };
        for &b in &sample[(i + 1)..] {
            let Some(ub) = norm_obs[b] else { continue };
            let Some(seed) = triangulate_two_view(cams[a], ua, cams[b], ub) else {
                continue;
            };
            if parallax_angle_deg(cams[a], cams[b], seed) < min_angle_deg * 0.5 {
                continue;
            }
            let mut inliers = Vec::new();
            let mut err_sum = 0.0;
            for &k in &valid_idx {
                if let Some(err) = intr.reproj_error_px(cams[k], seed, obs_px[k])
                    && err <= max_err_px * 1.25
                {
                    inliers.push(k);
                    err_sum += err;
                }
            }
            if inliers.len() < 2 {
                continue;
            }
            let better = match &best_seed {
                None => true,
                Some((_, best_in, best_err)) => {
                    inliers.len() > best_in.len()
                        || (inliers.len() == best_in.len() && err_sum < *best_err)
                }
            };
            if better {
                best_seed = Some((seed, inliers, err_sum));
            }
        }
    }

    let (seed, seed_inliers, _) = best_seed?;
    let polished = polish_point_gn(cams, obs_px, &seed_inliers, intr, seed, 4).unwrap_or(seed);
    let mut final_inliers = Vec::new();
    for &k in &valid_idx {
        if let Some(err) = intr.reproj_error_px(cams[k], polished, obs_px[k])
            && err <= max_err_px
        {
            final_inliers.push(k);
        }
    }
    if final_inliers.len() < 2 {
        return None;
    }
    if max_inlier_parallax_deg(cams, &final_inliers, polished) < min_angle_deg {
        return None;
    }
    let final_pt =
        polish_point_gn(cams, obs_px, &final_inliers, intr, polished, 3).unwrap_or(polished);
    let verified: Vec<usize> = final_inliers
        .into_iter()
        .filter(|&k| {
            intr.reproj_error_px(cams[k], final_pt, obs_px[k])
                .is_some_and(|e| e <= max_err_px)
        })
        .collect();
    if verified.len() < 2 || max_inlier_parallax_deg(cams, &verified, final_pt) < min_angle_deg {
        return None;
    }
    Some((final_pt, verified))
}

pub(super) use super::essential::{estimate_initial_pair, EssentialInit};
