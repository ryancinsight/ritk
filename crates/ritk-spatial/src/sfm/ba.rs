//! Deterministic parallel Schur-complement Levenberg-Marquardt bundle adjustment.

use super::geometry::{camera_center, camera_from_center, so3_exp, SimpleRadial};
use super::Camera;
use leto::{Array1, Array2, FixedMatrix, FixedVector, Vector3};
use leto_ops::cholesky_solve;
use moirai_parallel::{map_collect_with, Parallel};

/// Fixed partition count so parallel reduction order is bit-for-bit deterministic.
pub(super) const NUM_PARTITIONS: usize = 8;
/// Soft rank-1 scale gauge penalty locking the baseline distance between anchor cameras.
pub(super) const GAUGE_WEIGHT: f64 = 1e6;

/// Bundle adjustment configuration and gauge anchor specification.
#[derive(Clone, Debug)]
pub(super) struct BaConfig {
    pub refine_intrinsics: bool,
    pub max_iters: usize,
    pub huber_px: f64,
    pub initial_focal: f64,
    pub anchor_a: usize,
    pub anchor_b: Option<(usize, Vector3<f64>, f64)>,
}

pub(super) struct TrackCache {
    pub(super) track_idx: usize,
    pub(super) h_pp_inv: FixedMatrix<f64, 3, 3>,
    pub(super) b_p: FixedVector<f64, 3>,
    pub(super) blocks: Vec<(usize, FixedMatrix<f64, 6, 3>)>,
    pub(super) h_ip: FixedMatrix<f64, 2, 3>,
}

pub(super) use super::ba_cost::trim_outliers;
use super::ba_cost::{eval_total_cost, huber_cost_and_weight, PartitionAccum};

/// Run Schur-complement LM bundle adjustment over `active_views` and all observed points.
///
/// Fixed registered cameras outside `active_views` (including `config.anchor_a`) still
/// contribute observations to keep shared points anchored during local BA.
pub(super) fn run_bundle_adjustment(
    cameras: &mut [Option<Camera>],
    points: &mut [Option<[f64; 3]>],
    obs_by_track: &[Vec<(usize, [f64; 2])>],
    active_views: &[usize],
    intr: &mut SimpleRadial,
    config: &BaConfig,
    cancel: &dyn Fn() -> bool,
) -> Result<(), String> {
    if config.max_iters == 0 {
        return Ok(());
    }
    if cancel() {
        return Err("cancelled".into());
    }

    let mut view_to_var = vec![usize::MAX; cameras.len()];
    let mut var_views = Vec::with_capacity(active_views.len());
    for &vi in active_views {
        if vi < cameras.len()
            && vi != config.anchor_a
            && cameras[vi].is_some()
            && view_to_var[vi] == usize::MAX
        {
            view_to_var[vi] = var_views.len();
            var_views.push(vi);
        }
    }
    let n_var_cams = var_views.len();
    let refine_intr = config.refine_intrinsics && n_var_cams >= 2;
    let f_off = 6 * n_var_cams;
    let n_vars = f_off + if refine_intr { 2 } else { 0 };
    if n_vars == 0 {
        return Ok(());
    }

    // Active tracks: triangulated points with >= 2 registered views and >= 1 variable view.
    let mut active_tracks = Vec::new();
    for (ti, obs_list) in obs_by_track.iter().enumerate() {
        if points.get(ti).and_then(|p| *p).is_none() {
            continue;
        }
        let mut reg_count = 0usize;
        let mut touches_var = false;
        for &(vi, _) in obs_list {
            if vi < cameras.len() && cameras[vi].is_some() {
                reg_count += 1;
                if view_to_var[vi] != usize::MAX {
                    touches_var = true;
                }
            }
        }
        if reg_count >= 2 && touches_var {
            active_tracks.push(ti);
        }
    }
    if active_tracks.is_empty() {
        return Ok(());
    }

    let mut cur_cost =
        eval_total_cost(cameras, points, obs_by_track, &active_tracks, *intr, config);
    if !cur_cost.is_finite() {
        return Ok(());
    }
    let mut lambda = 1e-3;
    let chunk_len = active_tracks.len().div_ceil(NUM_PARTITIONS).max(1);
    let min_focal = 0.35 * config.initial_focal;
    let max_focal = 2.0 * config.initial_focal;

    for _iter in 0..config.max_iters {
        if cancel() {
            return Err("cancelled".into());
        }

        let cams_ref: &[Option<Camera>] = cameras;
        let pts_ref: &[Option<[f64; 3]>] = points;
        let intr_cur = *intr;
        let view_map_ref: &[usize] = &view_to_var;

        let track_chunks: Vec<&[usize]> = active_tracks.chunks(chunk_len).collect();
        let parts: Vec<PartitionAccum> =
            map_collect_with::<Parallel, _, _, _>(&track_chunks, |chunk| {
                let mut s = vec![0.0_f64; n_vars * n_vars];
                let mut rhs = vec![0.0_f64; n_vars];
                let mut caches = Vec::with_capacity(chunk.len());

                for &ti in *chunk {
                    let Some(pt) = pts_ref[ti] else { continue };
                    let mut h_pp = FixedMatrix::<f64, 3, 3>::zeros();
                    let mut b_p = FixedVector::<f64, 3>::zeros();
                    let mut blocks: Vec<(usize, FixedMatrix<f64, 6, 3>)> =
                        Vec::with_capacity(obs_by_track[ti].len());
                    let mut cam_diag: Vec<(usize, FixedVector<f64, 6>, FixedMatrix<f64, 6, 6>)> =
                        Vec::with_capacity(obs_by_track[ti].len());
                    let mut h_ip = FixedMatrix::<f64, 2, 3>::zeros();
                    let mut h_ii = FixedMatrix::<f64, 2, 2>::zeros();
                    let mut b_i = FixedVector::<f64, 2>::zeros();
                    let mut cam_ci: Vec<(usize, FixedMatrix<f64, 6, 2>)> = Vec::new();
                    let mut valid_obs = 0usize;

                    for &(vi, obs) in &obs_by_track[ti] {
                        if vi >= cams_ref.len() {
                            continue;
                        }
                        let Some(cam) = cams_ref[vi].as_ref() else {
                            continue;
                        };
                        let Some(jac) = intr_cur.project_jacobians(cam, pt) else {
                            continue;
                        };
                        let res = FixedVector::new([jac.pred[0] - obs[0], jac.pred[1] - obs[1]]);
                        let err = res.norm();
                        if !err.is_finite() {
                            continue;
                        }
                        let (_, w) = huber_cost_and_weight(err, config.huber_px);
                        valid_obs += 1;

                        let jxt = jac.j_x.transpose();
                        h_pp += (jxt * jac.j_x) * w;
                        b_p -= (jxt * res) * w;

                        let v_idx = view_map_ref[vi];
                        let j_intr = FixedMatrix::from_rows([
                            [jac.j_f.x, jac.j_k1.x],
                            [jac.j_f.y, jac.j_k1.y],
                        ]);
                        if refine_intr {
                            let jit = j_intr.transpose();
                            h_ip += (jit * jac.j_x) * w;
                            h_ii += (jit * j_intr) * w;
                            b_i -= (jit * res) * w;
                        }

                        if v_idx != usize::MAX {
                            let off = 6 * v_idx;
                            let j_cam = FixedMatrix::from_rows([
                                [
                                    jac.j_w[(0, 0)],
                                    jac.j_w[(0, 1)],
                                    jac.j_w[(0, 2)],
                                    jac.j_c[(0, 0)],
                                    jac.j_c[(0, 1)],
                                    jac.j_c[(0, 2)],
                                ],
                                [
                                    jac.j_w[(1, 0)],
                                    jac.j_w[(1, 1)],
                                    jac.j_w[(1, 2)],
                                    jac.j_c[(1, 0)],
                                    jac.j_c[(1, 1)],
                                    jac.j_c[(1, 2)],
                                ],
                            ]);
                            let jct = j_cam.transpose();
                            let h_cc: FixedMatrix<f64, 6, 6> = (jct * j_cam) * w;
                            let b_c: FixedVector<f64, 6> = -((jct * res) * w);
                            cam_diag.push((off, b_c, h_cc));
                            let h_cp: FixedMatrix<f64, 6, 3> = (jct * jac.j_x) * w;
                            blocks.push((off, h_cp));

                            if refine_intr {
                                let h_ci: FixedMatrix<f64, 6, 2> = (jct * j_intr) * w;
                                cam_ci.push((off, h_ci));
                            }
                        }
                    }

                    if valid_obs < 2 {
                        continue;
                    }
                    if blocks.is_empty() && !refine_intr {
                        continue;
                    }

                    let mut h_pp_d = h_pp;
                    for d in 0..3 {
                        h_pp_d[(d, d)] += lambda * h_pp_d[(d, d)].max(1e-6) + 1e-9;
                    }
                    let Some(h_pp_inv) = h_pp_d.try_inverse() else {
                        continue;
                    };
                    if !h_pp_inv.iter().all(|v| v.is_finite()) {
                        continue;
                    }

                    for (off, b_c, h_cc) in cam_diag {
                        for r in 0..6 {
                            rhs[off + r] += b_c[r];
                            let row_base = (off + r) * n_vars + off;
                            for c in 0..6 {
                                s[row_base + c] += h_cc[(r, c)];
                            }
                        }
                    }
                    if refine_intr {
                        for r in 0..2 {
                            rhs[f_off + r] += b_i[r];
                            let row_base = (f_off + r) * n_vars + f_off;
                            for c in 0..2 {
                                s[row_base + c] += h_ii[(r, c)];
                            }
                        }
                        for (off, h_ci) in cam_ci {
                            for r in 0..6 {
                                for c in 0..2 {
                                    let val = h_ci[(r, c)];
                                    s[(off + r) * n_vars + (f_off + c)] += val;
                                    s[(f_off + c) * n_vars + (off + r)] += val;
                                }
                            }
                        }
                    }

                    let v_p = h_pp_inv * b_p;
                    for (idx_i, &(off_i, w_i)) in blocks.iter().enumerate() {
                        let rhs_sub = w_i * v_p;
                        for r in 0..6 {
                            rhs[off_i + r] -= rhs_sub[r];
                        }
                        let u_i: FixedMatrix<f64, 6, 3> = w_i * h_pp_inv;
                        for (idx_j, &(off_j, w_j)) in blocks.iter().enumerate().skip(idx_i) {
                            let sub: FixedMatrix<f64, 6, 6> = u_i * w_j.transpose();
                            for r in 0..6 {
                                for c in 0..6 {
                                    let val = sub[(r, c)];
                                    s[(off_i + r) * n_vars + (off_j + c)] -= val;
                                    if idx_j > idx_i {
                                        s[(off_j + c) * n_vars + (off_i + r)] -= val;
                                    }
                                }
                            }
                        }
                        if refine_intr {
                            let sub_ci: FixedMatrix<f64, 6, 2> = u_i * h_ip.transpose();
                            for r in 0..6 {
                                for c in 0..2 {
                                    let val = sub_ci[(r, c)];
                                    s[(off_i + r) * n_vars + (f_off + c)] -= val;
                                    s[(f_off + c) * n_vars + (off_i + r)] -= val;
                                }
                            }
                        }
                    }
                    if refine_intr {
                        let rhs_i_sub = h_ip * v_p;
                        let sub_ii = h_ip * h_pp_inv * h_ip.transpose();
                        for r in 0..2 {
                            rhs[f_off + r] -= rhs_i_sub[r];
                            let row_base = (f_off + r) * n_vars + f_off;
                            for c in 0..2 {
                                s[row_base + c] -= sub_ii[(r, c)];
                            }
                        }
                    }

                    caches.push(TrackCache {
                        track_idx: ti,
                        h_pp_inv,
                        b_p,
                        blocks,
                        h_ip,
                    });
                }

                PartitionAccum { s, rhs, caches }
            });

        // Deterministic fixed-order reduction.
        let mut s_total = vec![0.0_f64; n_vars * n_vars];
        let mut rhs_total = vec![0.0_f64; n_vars];
        for p in &parts {
            for (dst, &src) in s_total.iter_mut().zip(p.s.iter()) {
                *dst += src;
            }
            for (dst, &src) in rhs_total.iter_mut().zip(p.rhs.iter()) {
                *dst += src;
            }
        }

        // Rank-1 scale gauge constraint locking distance between anchor_a and anchor_b.
        if let Some((vb, u_ab, target_d)) = config.anchor_b {
            let v_b = view_to_var.get(vb).copied().unwrap_or(usize::MAX);
            if v_b != usize::MAX
                && let (Some(ca), Some(cb)) = (
                    cameras.get(config.anchor_a).and_then(Option::as_ref),
                    cameras.get(vb).and_then(Option::as_ref),
                )
            {
                let u_arr = u_ab.as_array();
                let e_g = (camera_center(cb) - camera_center(ca)).dot(u_ab) - target_d;
                let cb_off = 6 * v_b + 3;
                for r in 0..3 {
                    rhs_total[cb_off + r] -= GAUGE_WEIGHT * e_g * u_arr[r];
                    let row_base = (cb_off + r) * n_vars + cb_off;
                    for c in 0..3 {
                        s_total[row_base + c] += GAUGE_WEIGHT * u_arr[r] * u_arr[c];
                    }
                }
            }
        }

        for d in 0..n_vars {
            let idx = d * n_vars + d;
            s_total[idx] += lambda * s_total[idx].max(1.0) + 1e-9;
        }

        let Ok(s_arr) = Array2::from_shape_vec([n_vars, n_vars], s_total) else {
            lambda = (lambda * 5.0).min(1e6);
            continue;
        };
        let Ok(rhs_arr) = Array1::from_vec(rhs_total.len(), rhs_total) else {
            lambda = (lambda * 5.0).min(1e6);
            continue;
        };
        let Ok(delta_c) = cholesky_solve(&s_arr.view(), &rhs_arr.view()) else {
            lambda = (lambda * 5.0).min(1e6);
            continue;
        };
        if !delta_c.iter().all(|v| v.is_finite()) {
            lambda = (lambda * 5.0).min(1e6);
            continue;
        }

        // Build candidate cameras and intrinsics.
        let mut cand_cams = cameras.to_vec();
        for (v_idx, &vi) in var_views.iter().enumerate() {
            if let Some(old_cam) = cameras[vi].as_ref() {
                let off = 6 * v_idx;
                let w = Vector3::new(delta_c[off], delta_c[off + 1], delta_c[off + 2]);
                let dc = Vector3::new(delta_c[off + 3], delta_c[off + 4], delta_c[off + 5]);
                let r_new = so3_exp(w) * old_cam.r;
                let c_new = camera_center(old_cam) + dc;
                cand_cams[vi] = Some(camera_from_center(r_new, c_new));
            }
        }
        let cand_intr = if refine_intr {
            SimpleRadial {
                focal: (intr.focal + delta_c[f_off]).clamp(min_focal, max_focal),
                k1: (intr.k1 + delta_c[f_off + 1]).clamp(-0.35, 0.35),
                cx: intr.cx,
                cy: intr.cy,
            }
        } else {
            *intr
        };

        // Back-substitute 3D point updates in parallel across cached partitions.
        let point_updates: Vec<(usize, [f64; 3])> =
            map_collect_with::<Parallel, _, _, _>(&parts, |p| {
                p.caches
                    .iter()
                    .filter_map(|tc| {
                        let old_p = pts_ref[tc.track_idx]?;
                        let mut rhs_p = tc.b_p;
                        for &(off, w_i) in &tc.blocks {
                            let d_cam = FixedVector::new(std::array::from_fn(|k| delta_c[off + k]));
                            rhs_p -= w_i.transpose() * d_cam;
                        }
                        if refine_intr {
                            let d_i = FixedVector::new([delta_c[f_off], delta_c[f_off + 1]]);
                            rhs_p -= tc.h_ip.transpose() * d_i;
                        }
                        let dp = tc.h_pp_inv * rhs_p;
                        if !dp.as_array().iter().all(|v| v.is_finite()) {
                            return None;
                        }
                        let next = [old_p[0] + dp[0], old_p[1] + dp[1], old_p[2] + dp[2]];
                        next.iter()
                            .all(|v| v.is_finite())
                            .then_some((tc.track_idx, next))
                    })
                    .collect::<Vec<_>>()
            })
            .into_iter()
            .flatten()
            .collect();

        let mut cand_pts = points.to_vec();
        for (ti, next) in point_updates {
            cand_pts[ti] = Some(next);
        }

        let cand_cost = eval_total_cost(
            &cand_cams,
            &cand_pts,
            obs_by_track,
            &active_tracks,
            cand_intr,
            config,
        );
        if cand_cost.is_finite() && cand_cost < cur_cost {
            let rel = (cur_cost - cand_cost) / cur_cost.max(1.0);
            cameras.clone_from_slice(&cand_cams);
            points.clone_from_slice(&cand_pts);
            *intr = cand_intr;
            cur_cost = cand_cost;
            lambda = (lambda * 0.35).max(1e-7);
            if rel < 1e-6 {
                break;
            }
        } else {
            lambda = (lambda * 4.0).min(1e6);
        }
    }

    Ok(())
}
