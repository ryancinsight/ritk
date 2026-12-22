//! Object-centered LM PnP refinement and deterministic P3P-RANSAC.

use super::geometry::{skew, so3_exp, splitmix64, SimpleRadial};
pub(super) use super::p3p::p3p_grunert;
#[cfg(test)]
pub(super) use super::p3p::solve_quartic_real;
use super::Camera;
use leto::{FixedMatrix, FixedVector, Vector3};

#[inline]
fn huber_weight(err: f64, delta: f64) -> f64 {
    if err <= delta || err <= 1e-12 {
        1.0
    } else {
        delta / err
    }
}

/// Object-centered Levenberg-Marquardt PnP refinement with `SimpleRadial` model and Huber IRLS.
pub(super) fn refine_pnp_centered(
    pts_3d: &[[f64; 3]],
    obs_px: &[[f64; 2]],
    inliers: &[usize],
    intr: SimpleRadial,
    init: &Camera,
    iters: usize,
    huber_px: f64,
) -> Camera {
    if inliers.len() < 4 {
        return init.clone();
    }
    let inv_n = 1.0 / inliers.len() as f64;
    let cw = inliers.iter().fold(Vector3::<f64>::zeros(), |acc, &i| {
        acc + Vector3::from(pts_3d[i])
    }) * inv_n;

    let mut r = init.r;
    let mut tc: Vector3<f64> = r * cw + init.t;

    let eval_cost = |rot: &FixedMatrix<f64, 3, 3>, t_c: &Vector3<f64>| -> f64 {
        let mut cost = 0.0;
        for &i in inliers {
            let pc = *rot * (Vector3::from(pts_3d[i]) - cw) + *t_c;
            if let Some(pred) = intr.project(pc) {
                let err = (pred[0] - obs_px[i][0]).hypot(pred[1] - obs_px[i][1]);
                if err <= huber_px {
                    cost += 0.5 * err * err;
                } else {
                    cost += huber_px * (err - 0.5 * huber_px);
                }
            } else {
                cost += 1e6;
            }
        }
        cost
    };

    let mut lambda = 1e-3;
    let mut cur_cost = eval_cost(&r, &tc);
    for _ in 0..iters {
        let mut h = FixedMatrix::<f64, 6, 6>::zeros();
        let mut g = FixedVector::<f64, 6>::zeros();
        let mut used = 0usize;
        for &i in inliers {
            let x_rel = Vector3::from(pts_3d[i]) - cw;
            let pc = r * x_rel + tc;
            if pc.z <= 1e-4 {
                continue;
            }
            let Some(pred) = intr.project(pc) else {
                continue;
            };
            let inv_z = 1.0 / pc.z;
            let un = pc.x * inv_z;
            let vn = pc.y * inv_z;
            let r2 = un * un + vn * vn;
            let d = 1.0 + intr.k1 * r2;
            let f = intr.focal;
            let j_dist = FixedMatrix::from_rows([
                [
                    f * (d + 2.0 * intr.k1 * un * un),
                    f * (2.0 * intr.k1 * un * vn),
                ],
                [
                    f * (2.0 * intr.k1 * un * vn),
                    f * (d + 2.0 * intr.k1 * vn * vn),
                ],
            ]);
            let j_proj =
                FixedMatrix::from_rows([[inv_z, 0.0, -un * inv_z], [0.0, inv_z, -vn * inv_z]]);
            let j_xc = j_dist * j_proj;
            // Local perturbation around centroid: p_c' = exp([w]_x) * (R x_rel) + t_c + dv.
            let j_w = j_xc * (-skew(r * x_rel));
            let j_t = j_xc;

            let j = FixedMatrix::from_rows([
                [
                    j_w[(0, 0)],
                    j_w[(0, 1)],
                    j_w[(0, 2)],
                    j_t[(0, 0)],
                    j_t[(0, 1)],
                    j_t[(0, 2)],
                ],
                [
                    j_w[(1, 0)],
                    j_w[(1, 1)],
                    j_w[(1, 2)],
                    j_t[(1, 0)],
                    j_t[(1, 1)],
                    j_t[(1, 2)],
                ],
            ]);
            let res = FixedVector::new([pred[0] - obs_px[i][0], pred[1] - obs_px[i][1]]);
            let w = huber_weight(res.norm(), huber_px);
            let jt = j.transpose();
            h += (jt * j) * w;
            g += (jt * res) * w;
            used += 1;
        }
        if used < 4 {
            break;
        }
        for d in 0..6 {
            h[(d, d)] += lambda * h[(d, d)].max(1.0);
        }
        let Some(step) = h.solve_cholesky(&(-g)) else {
            lambda = (lambda * 5.0).min(1e5);
            continue;
        };
        if !step.as_array().iter().all(|v| v.is_finite()) {
            break;
        }
        let dw = Vector3::new(step[0], step[1], step[2]);
        let dt = Vector3::new(step[3], step[4], step[5]);
        let cand_r = so3_exp(dw) * r;
        let cand_tc = tc + dt;
        let cand_cost = eval_cost(&cand_r, &cand_tc);
        if cand_cost < cur_cost {
            let impr = cur_cost - cand_cost;
            r = cand_r;
            tc = cand_tc;
            cur_cost = cand_cost;
            lambda = (lambda * 0.3).max(1e-7);
            if impr < 1e-6 * cur_cost.max(1.0) {
                break;
            }
        } else {
            lambda = (lambda * 5.0).min(1e5);
        }
    }

    Camera { r, t: tc - r * cw }
}

/// Result of deterministic P3P-RANSAC camera pose estimation.
#[derive(Clone, Debug)]
pub(super) struct PnpResult {
    pub camera: Camera,
    pub inliers: Vec<usize>,
    pub median_err_px: f64,
}

fn score_pose(
    cam: &Camera,
    pts_3d: &[[f64; 3]],
    obs_px: &[[f64; 2]],
    intr: SimpleRadial,
    max_err_px: f64,
) -> (Vec<usize>, f64) {
    let mut inliers = Vec::new();
    let mut err_sum = 0.0;
    for i in 0..pts_3d.len() {
        if let Some(err) = intr.reproj_error_px(cam, pts_3d[i], obs_px[i])
            && err <= max_err_px
        {
            inliers.push(i);
            err_sum += err;
        }
    }
    (inliers, err_sum)
}

/// Estimate camera pose from 3D-2D correspondences using neighbor seeds + deterministic P3P-RANSAC.
pub(super) fn estimate_pose_pnp_ransac(
    pts_3d: &[[f64; 3]],
    obs_px: &[[f64; 2]],
    intr: SimpleRadial,
    neighbor_seeds: &[Camera],
    max_err_px: f64,
    min_inliers: usize,
) -> Option<PnpResult> {
    let n = pts_3d.len();
    if n < min_inliers.max(4) || obs_px.len() != n {
        return None;
    }

    let mut best: Option<(Camera, Vec<usize>, f64)> = None;
    let consider = |cam: Camera,
                    inliers: Vec<usize>,
                    err_sum: f64,
                    best: &mut Option<(Camera, Vec<usize>, f64)>| {
        if inliers.is_empty() {
            return;
        }
        let better = match best {
            None => true,
            Some((_, bi, be)) => {
                inliers.len() > bi.len() || (inliers.len() == bi.len() && err_sum < *be)
            }
        };
        if better {
            *best = Some((cam, inliers, err_sum));
        }
    };

    // Evaluate adjacent registered cameras as fast warm-start hypotheses.
    for seed in neighbor_seeds {
        let (in0, _) = score_pose(seed, pts_3d, obs_px, intr, max_err_px * 3.0);
        if in0.len() >= 6 {
            let ref_cam = refine_pnp_centered(pts_3d, obs_px, &in0, intr, seed, 12, max_err_px);
            let (in1, es1) = score_pose(&ref_cam, pts_3d, obs_px, intr, max_err_px);
            consider(ref_cam, in1, es1, &mut best);
        }
    }

    // Precompute unit bearing vectors once for P3P.
    let bearings: Vec<Option<Vector3<f64>>> =
        obs_px.iter().map(|&px| intr.bearing_cam(px)).collect();
    let valid: Vec<usize> = (0..n).filter(|&i| bearings[i].is_some()).collect();
    if valid.len() < 4 {
        return None;
    }

    // During recovery a valid triplet can be rare. Score its pose on the
    // entire set instead of requiring a random fourth point to be an inlier.
    let recovery = min_inliers == 8 && !neighbor_seeds.is_empty();
    let trials = if recovery { 1600 } else { 240 };
    let m = valid.len();
    for trial in 0..trials {
        let mut pick = [0usize; 4];
        for k in 0..4 {
            let mut idx = (splitmix64((trial as u64) * 31 + k as u64 + 7) as usize) % m;
            while pick[..k].contains(&idx) {
                idx = (idx + 1) % m;
            }
            pick[k] = idx;
        }
        let i0 = valid[pick[0]];
        let i1 = valid[pick[1]];
        let i2 = valid[pick[2]];
        let i3 = valid[pick[3]];
        let (Some(b0), Some(b1), Some(b2)) = (bearings[i0], bearings[i1], bearings[i2]) else {
            continue;
        };
        let cands = p3p_grunert([pts_3d[i0], pts_3d[i1], pts_3d[i2]], [b0, b1, b2]);
        for cam in cands {
            let Some(e3) = intr.reproj_error_px(&cam, pts_3d[i3], obs_px[i3]) else {
                continue;
            };
            if e3 > max_err_px * 1.5 && !recovery {
                continue;
            }
            let (inliers, err_sum) = score_pose(&cam, pts_3d, obs_px, intr, max_err_px);
            consider(cam, inliers, err_sum, &mut best);
        }
    }

    let (mut cam, mut inliers, _) = best?;
    if inliers.len() < min_inliers {
        return None;
    }

    cam = refine_pnp_centered(pts_3d, obs_px, &inliers, intr, &cam, 20, 2.0);
    let (new_inliers, _) = score_pose(&cam, pts_3d, obs_px, intr, max_err_px);
    if new_inliers.len() < min_inliers {
        return None;
    }
    if new_inliers.len() > inliers.len() {
        inliers = new_inliers;
        cam = refine_pnp_centered(pts_3d, obs_px, &inliers, intr, &cam, 12, 2.0);
        let (final_in, _) = score_pose(&cam, pts_3d, obs_px, intr, max_err_px);
        if final_in.len() < min_inliers {
            return None;
        }
        inliers = final_in;
    } else {
        inliers = new_inliers;
    }

    let mut errs: Vec<f64> = inliers
        .iter()
        .filter_map(|&i| intr.reproj_error_px(&cam, pts_3d[i], obs_px[i]))
        .collect();
    if errs.is_empty() {
        return None;
    }
    errs.sort_by(f64::total_cmp);
    let median_err_px = errs[errs.len() / 2];
    Some(PnpResult {
        camera: cam,
        inliers,
        median_err_px,
    })
}
