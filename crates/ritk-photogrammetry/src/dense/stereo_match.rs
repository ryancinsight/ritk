//! Neighbor selection and two-stage ZNCC multi-view patch stereo.

use super::stereo::{
    in_subject_mask, DepthMap, SubjectRoi, WorkView, COARSE_OFFSETS, COARSE_STEPS, FINE_HALF_STEPS,
    FINE_OFFSETS, MAX_NEIGHBORS, MIN_NB_VAR, MIN_REF_VAR, MIN_ZNCC,
};
use leto::Vector3;
use moirai_parallel::{map_collect_index_with, Parallel};

/// Select up to 6 balanced calibrated stereo neighbors per registered view.
pub(super) fn select_neighbors(views: &[WorkView], roi_center: Vector3<f64>) -> Vec<Vec<usize>> {
    let n = views.len();
    let dirs: Vec<Vector3<f64>> = views
        .iter()
        .map(|v| {
            let d = v.center - roi_center;
            let len = d.norm();
            if len > 1e-9 {
                d / len
            } else {
                Vector3::z()
            }
        })
        .collect();

    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut left = Vec::new();
        let mut right = Vec::new();
        for j in 0..n {
            if i == j {
                continue;
            }
            let ang = dirs[i]
                .cross(dirs[j])
                .norm()
                .atan2(dirs[i].dot(dirs[j]))
                .to_degrees();
            if (4.0..=28.0).contains(&ang) {
                let score = (ang - 12.0).abs();
                if j < i {
                    left.push((score, j));
                } else {
                    right.push((score, j));
                }
            }
        }
        if left.len() + right.len() < 3 {
            left.clear();
            right.clear();
            for j in 0..n {
                if i == j {
                    continue;
                }
                let ang = dirs[i]
                    .cross(dirs[j])
                    .norm()
                    .atan2(dirs[i].dot(dirs[j]))
                    .to_degrees();
                if (2.0..=45.0).contains(&ang) {
                    let score = (ang - 14.0).abs();
                    if j < i {
                        left.push((score, j));
                    } else {
                        right.push((score, j));
                    }
                }
            }
        }
        left.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        right.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let mut picked = Vec::with_capacity(MAX_NEIGHBORS);
        let half = MAX_NEIGHBORS / 2;
        for &(_, j) in left.iter().take(half) {
            picked.push(j);
        }
        for &(_, j) in right.iter().take(half) {
            picked.push(j);
        }
        // Fill remaining slots if one side of an open arc has fewer neighbors.
        if picked.len() < MAX_NEIGHBORS {
            for &(_, j) in left.iter().skip(half).chain(right.iter().skip(half)) {
                picked.push(j);
                if picked.len() >= MAX_NEIGHBORS {
                    break;
                }
            }
        }
        picked.sort_unstable();
        out.push(picked);
    }
    out
}

fn prepare_centered_patch<const N: usize>(
    view: &WorkView,
    cx: f64,
    cy: f64,
    offsets: &[(f64, f64); N],
) -> Option<([f32; N], f32)> {
    let mut vals = [0.0f32; N];
    let mut sum = 0.0f32;
    for (k, &(ox, oy)) in offsets.iter().enumerate() {
        let v = view.sample_luma(cx + ox, cy + oy)?;
        vals[k] = v;
        sum += v;
    }
    let mean = sum / N as f32;
    let mut sq = 0.0f32;
    for v in &mut vals {
        *v -= mean;
        sq += *v * *v;
    }
    let var = sq / N as f32;
    if !var.is_finite() || var < MIN_REF_VAR {
        return None;
    }
    Some((vals, 1.0 / sq.sqrt()))
}

fn zncc_at_depth_precomp<const N: usize>(
    nb: &WorkView,
    c_n: Vector3<f64>,
    ray_n: Vector3<f64>,
    dx_n: Vector3<f64>,
    dy_n: Vector3<f64>,
    z: f64,
    inv_f: f64,
    offsets: &[(f64, f64); N],
    ref_centered: &[f32; N],
    inv_ref_norm: f32,
) -> Option<f32> {
    let x_n = c_n + ray_n * z;
    if x_n.z <= 10.0 {
        return None;
    }
    let step_mm = z * inv_f;
    let du_n = dx_n * step_mm;
    let dv_n = dy_n * step_mm;
    let mut n_vals = [0.0f32; N];
    let mut sum = 0.0f32;
    for (k, &(ox, oy)) in offsets.iter().enumerate() {
        let pc = x_n + du_n * ox + dv_n * oy;
        let uv = nb.intr.project(pc)?;
        let val = nb.sample_luma(uv[0], uv[1])?;
        n_vals[k] = val;
        sum += val;
    }
    let mean = sum / N as f32;
    let mut dot = 0.0f32;
    let mut sq = 0.0f32;
    for k in 0..N {
        let nv = n_vals[k] - mean;
        dot += ref_centered[k] * nv;
        sq += nv * nv;
    }
    let var = sq / N as f32;
    if !var.is_finite() || var < MIN_NB_VAR {
        return None;
    }
    let score = dot * inv_ref_norm / sq.sqrt();
    score.is_finite().then_some(score)
}

fn top_k_mean(scores: &mut [f32], min_obs: usize) -> Option<f32> {
    if scores.len() < min_obs {
        return None;
    }
    scores.sort_by(|a, b| b.total_cmp(a));
    let k = if scores.len() >= 4 {
        3
    } else {
        2.min(scores.len())
    };
    let mut sum = 0.0f32;
    for &s in &scores[..k] {
        sum += s;
    }
    Some(sum / k as f32)
}

/// Run two-stage robust ZNCC patch stereo across all registered views in parallel.
pub(super) fn estimate_depth_maps(
    views: &[WorkView],
    neighbors: &[Vec<usize>],
    roi: &SubjectRoi,
    cancel: &(dyn Fn() -> bool + Sync),
) -> Result<Vec<DepthMap>, String> {
    let results: Vec<Result<DepthMap, String>> =
        map_collect_index_with::<Parallel, _, _>(views.len(), |vi| {
            let view = &views[vi];
            if cancel() {
                return Err("cancelled".into());
            }
            let w = view.width;
            let h = view.height;
            let mut depth_z = vec![0.0f32; w * h];
            let mut conf = vec![0.0f32; w * h];
            let nbs = &neighbors[vi];
            if nbs.is_empty() {
                return Ok(DepthMap {
                    width: w,
                    height: h,
                    depth_z,
                    conf,
                });
            }
            let min_obs = 2.min(nbs.len());
            let r_t = view.r.transpose();
            let c_world = view.center;
            let inv_f = 1.0 / view.intr.focal;
            let dx_dir = r_t * Vector3::x();
            let dy_dir = r_t * Vector3::y();

            let mut score_buf = Vec::with_capacity(nbs.len());
            let mut coarse_scores = [f32::NEG_INFINITY; COARSE_STEPS];

            for y in 2..h.saturating_sub(2) {
                if cancel() {
                    return Err("cancelled".into());
                }
                let py = y as f64 + 0.5;
                for x in 2..w.saturating_sub(2) {
                    let px = x as f64 + 0.5;
                    if !in_subject_mask(px, py, w as f64, h as f64) {
                        continue;
                    }
                    let Some((ref_coarse, inv_rc)) =
                        prepare_centered_patch(view, px, py, &COARSE_OFFSETS)
                    else {
                        continue;
                    };
                    let Some(ray_cam) = view.intr.unproject_ray_cam([px, py]) else {
                        continue;
                    };
                    let Some((z_lo, z_hi)) = roi.ray_z_range(r_t, c_world, ray_cam) else {
                        continue;
                    };
                    let ray_world = r_t * ray_cam;
                    let inv_lo = 1.0 / z_hi;
                    let inv_hi = 1.0 / z_lo;
                    let d_inv = (inv_hi - inv_lo) / (COARSE_STEPS - 1) as f64;
                    type NeighborProjection = (
                        usize,
                        Vector3<f64>,
                        Vector3<f64>,
                        Vector3<f64>,
                        Vector3<f64>,
                    );
                    let nb_proj: Vec<NeighborProjection> = nbs
                        .iter()
                        .map(|&ni| {
                            let nb = &views[ni];
                            (
                                ni,
                                nb.r * c_world + nb.t,
                                nb.r * ray_world,
                                nb.r * dx_dir,
                                nb.r * dy_dir,
                            )
                        })
                        .collect();

                    // Stage 1: coarse inverse-depth sweep with 9-point patch.
                    let mut best1 = (0usize, f32::NEG_INFINITY);
                    for s in 0..COARSE_STEPS {
                        let z = 1.0 / (inv_lo + s as f64 * d_inv);
                        score_buf.clear();
                        for &(ni, c_n, ray_n, dx_n, dy_n) in &nb_proj {
                            if let Some(sc) = zncc_at_depth_precomp(
                                &views[ni],
                                c_n,
                                ray_n,
                                dx_n,
                                dy_n,
                                z,
                                inv_f,
                                &COARSE_OFFSETS,
                                &ref_coarse,
                                inv_rc,
                            ) {
                                score_buf.push(sc);
                            }
                        }
                        if let Some(agg) = top_k_mean(&mut score_buf, min_obs) {
                            coarse_scores[s] = agg;
                            if agg > best1.1 {
                                best1 = (s, agg);
                            }
                        } else {
                            coarse_scores[s] = f32::NEG_INFINITY;
                        }
                    }
                    if best1.1 < 0.25 {
                        continue;
                    }
                    let mut peaks = [best1.0, 0];
                    let mut n_peaks = 1usize;
                    let mut best2 = (0usize, f32::NEG_INFINITY);
                    for (s, &sc) in coarse_scores.iter().enumerate() {
                        if s.abs_diff(best1.0) >= 3 && sc > best2.1 {
                            best2 = (s, sc);
                        }
                    }
                    if best2.1 >= 0.30 {
                        peaks[1] = best2.0;
                        n_peaks = 2;
                    }

                    // Stage 2: fine 5x5 ZNCC sweep around top-2 coarse peaks with parabolic fit.
                    let Some((ref_fine, inv_rf)) =
                        prepare_centered_patch(view, px, py, &FINE_OFFSETS)
                    else {
                        continue;
                    };
                    let fine_d_inv = (1.5 * d_inv) / FINE_HALF_STEPS as f64;
                    let mut global_best: Option<(f64, f32)> = None;

                    for &peak_s in &peaks[..n_peaks] {
                        let base_inv = inv_lo + peak_s as f64 * d_inv;
                        let mut f_scores = [f32::NEG_INFINITY; (2 * FINE_HALF_STEPS + 1) as usize];
                        let mut f_invs = [0.0f64; (2 * FINE_HALF_STEPS + 1) as usize];
                        let mut local_best = (0usize, f32::NEG_INFINITY);
                        for k in -FINE_HALF_STEPS..=FINE_HALF_STEPS {
                            let idx = (k + FINE_HALF_STEPS) as usize;
                            let inv_z = (base_inv + k as f64 * fine_d_inv).clamp(inv_lo, inv_hi);
                            f_invs[idx] = inv_z;
                            let z = 1.0 / inv_z;
                            score_buf.clear();
                            for &(ni, c_n, ray_n, dx_n, dy_n) in &nb_proj {
                                if let Some(sc) = zncc_at_depth_precomp(
                                    &views[ni],
                                    c_n,
                                    ray_n,
                                    dx_n,
                                    dy_n,
                                    z,
                                    inv_f,
                                    &FINE_OFFSETS,
                                    &ref_fine,
                                    inv_rf,
                                ) {
                                    score_buf.push(sc);
                                }
                            }
                            if let Some(agg) = top_k_mean(&mut score_buf, min_obs) {
                                f_scores[idx] = agg;
                                if agg > local_best.1 {
                                    local_best = (idx, agg);
                                }
                            }
                        }
                        if local_best.1 < MIN_ZNCC {
                            continue;
                        }
                        let mut best_inv = f_invs[local_best.0];
                        if local_best.0 > 0 && local_best.0 + 1 < f_scores.len() {
                            let y0 = f_scores[local_best.0 - 1];
                            let y1 = f_scores[local_best.0];
                            let y2 = f_scores[local_best.0 + 1];
                            if y0.is_finite() && y2.is_finite() {
                                let denom = y0 - 2.0 * y1 + y2;
                                if denom.abs() > 1e-6 {
                                    let delta = (0.5 * (y0 - y2) / denom).clamp(-0.5, 0.5) as f64;
                                    best_inv =
                                        (best_inv + delta * fine_d_inv).clamp(inv_lo, inv_hi);
                                }
                            }
                        }
                        let z_ref = 1.0 / best_inv;
                        if global_best.is_none_or(|(_, sc)| local_best.1 > sc) {
                            global_best = Some((z_ref, local_best.1));
                        }
                    }

                    if let Some((z_best, score)) = global_best {
                        let i = y * w + x;
                        depth_z[i] = z_best as f32;
                        conf[i] = score;
                    }
                }
            }

            Ok(DepthMap {
                width: w,
                height: h,
                depth_z,
                conf,
            })
        });

    results.into_iter().collect()
}
