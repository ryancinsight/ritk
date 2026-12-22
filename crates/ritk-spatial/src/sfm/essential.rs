//! Normalized 8-point essential-matrix estimation, decomposition, and RANSAC initialization.

use super::geometry::{parallax_angle_deg, splitmix64, triangulate_two_view, SimpleRadial};
use super::Camera;
use leto::{Array2, FixedMatrix, Vector3};
use leto_ops::svd_decompose;

fn hartley_normalize_2d(pts: &[[f64; 2]]) -> Option<(Vec<[f64; 2]>, FixedMatrix<f64, 3, 3>)> {
    let n = pts.len();
    if n < 8 {
        return None;
    }
    let inv_n = 1.0 / n as f64;
    let mx = pts.iter().map(|p| p[0]).sum::<f64>() * inv_n;
    let my = pts.iter().map(|p| p[1]).sum::<f64>() * inv_n;
    let mean_dist = pts
        .iter()
        .map(|p| (p[0] - mx).hypot(p[1] - my))
        .sum::<f64>()
        * inv_n;
    if !mean_dist.is_finite() || mean_dist < 1e-9 {
        return None;
    }
    let s = std::f64::consts::SQRT_2 / mean_dist;
    let norm_pts: Vec<[f64; 2]> = pts
        .iter()
        .map(|p| [(p[0] - mx) * s, (p[1] - my) * s])
        .collect();
    let tf = FixedMatrix::from_rows([[s, 0.0, -s * mx], [0.0, s, -s * my], [0.0, 0.0, 1.0]]);
    Some((norm_pts, tf))
}

/// Normalized 8-point Essential matrix estimator in undistorted normalized coordinates.
pub(super) fn essential_8point(p1: &[[f64; 2]], p2: &[[f64; 2]]) -> Option<FixedMatrix<f64, 3, 3>> {
    let n = p1.len();
    if n < 8 || n != p2.len() {
        return None;
    }
    let (n1, t1) = hartley_normalize_2d(p1)?;
    let (n2, t2) = hartley_normalize_2d(p2)?;
    // Thin SVD returns V (9×9) when rows >= 9; pad 8-point systems with a zero row.
    let rows = n.max(9);
    let mut a = vec![0.0_f64; rows * 9];
    for i in 0..n {
        let [x1, y1] = n1[i];
        let [x2, y2] = n2[i];
        let base = i * 9;
        a[base] = x2 * x1;
        a[base + 1] = x2 * y1;
        a[base + 2] = x2;
        a[base + 3] = y2 * x1;
        a[base + 4] = y2 * y1;
        a[base + 5] = y2;
        a[base + 6] = x1;
        a[base + 7] = y1;
        a[base + 8] = 1.0;
    }
    let a_arr = Array2::from_shape_vec([rows, 9], a).ok()?;
    let svd = svd_decompose(&a_arr.view()).ok()?;
    let v = &svd.right_singular_vectors;
    let col = 8;
    let f_norm = FixedMatrix::from_rows([
        [v[[0, col]], v[[1, col]], v[[2, col]]],
        [v[[3, col]], v[[4, col]], v[[5, col]]],
        [v[[6, col]], v[[7, col]], v[[8, col]]],
    ]);
    let f = t2.transpose() * f_norm * t1;
    let f_arr = Array2::from_shape_vec([3, 3], f.iter().copied().collect()).ok()?;
    let f_svd = svd_decompose(&f_arr.view()).ok()?;
    let u = FixedMatrix::from_rows(std::array::from_fn(|r| {
        std::array::from_fn(|c| f_svd.left_singular_vectors[[r, c]])
    }));
    let fv = FixedMatrix::from_rows(std::array::from_fn(|r| {
        std::array::from_fn(|c| f_svd.right_singular_vectors[[r, c]])
    }));
    let diag = FixedMatrix::from_rows([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]);
    let e = u * diag * fv.transpose();
    e.iter().all(|x| x.is_finite()).then_some(e)
}

#[inline]
fn sampson_error_px(e: &FixedMatrix<f64, 3, 3>, p1: [f64; 2], p2: [f64; 2], focal: f64) -> f64 {
    let x1 = Vector3::new(p1[0], p1[1], 1.0);
    let x2 = Vector3::new(p2[0], p2[1], 1.0);
    let ep1 = *e * x1;
    let etp2 = e.transpose() * x2;
    let num = x2.dot(ep1);
    let denom = ep1.x * ep1.x + ep1.y * ep1.y + etp2.x * etp2.x + etp2.y * etp2.y;
    if !denom.is_finite() || denom < 1e-18 {
        return f64::INFINITY;
    }
    focal * num.abs() / denom.sqrt()
}

pub(super) fn decompose_essential(
    e: &FixedMatrix<f64, 3, 3>,
) -> Option<[(FixedMatrix<f64, 3, 3>, Vector3<f64>); 4]> {
    let e_arr = Array2::from_shape_vec([3, 3], e.iter().copied().collect()).ok()?;
    let svd = svd_decompose(&e_arr.view()).ok()?;
    let mut u: FixedMatrix<f64, 3, 3> = FixedMatrix::from_rows(std::array::from_fn(|r| {
        std::array::from_fn(|c| svd.left_singular_vectors[[r, c]])
    }));
    let mut v: FixedMatrix<f64, 3, 3> = FixedMatrix::from_rows(std::array::from_fn(|r| {
        std::array::from_fn(|c| svd.right_singular_vectors[[r, c]])
    }));
    if u.determinant() < 0.0 {
        u = -u;
    }
    if v.determinant() < 0.0 {
        v = -v;
    }
    let w = FixedMatrix::from_rows([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]);
    let r1 = u * w * v.transpose();
    let r2 = u * w.transpose() * v.transpose();
    let t = u.column_vector(2);
    let t_norm = t.norm();
    if !t_norm.is_finite() || t_norm < 1e-12 {
        return None;
    }
    let tu = t / t_norm;
    Some([(r1, tu), (r1, -tu), (r2, tu), (r2, -tu)])
}

/// Output of essential-matrix RANSAC and cheirality selection for the initial camera pair.
#[derive(Clone, Debug)]
pub(super) struct EssentialInit {
    pub cam_b: Camera,
    pub inliers: Vec<(usize, [f64; 3])>,
    pub median_parallax_deg: f64,
    pub median_err_px: f64,
}

/// Estimate relative pose `(I, 0) -> cam_b` and initial triangulated points via
/// deterministic 8-point Essential RANSAC + 4-pose cheirality selection.
pub(super) fn estimate_initial_pair(
    obs_a: &[[f64; 2]],
    obs_b: &[[f64; 2]],
    track_ids: &[usize],
    intr: SimpleRadial,
) -> Option<EssentialInit> {
    let n_raw = obs_a.len();
    if n_raw < 16 || obs_b.len() != n_raw || track_ids.len() != n_raw {
        return None;
    }
    let mut norm_a = Vec::with_capacity(n_raw);
    let mut norm_b = Vec::with_capacity(n_raw);
    let mut valid_idx = Vec::with_capacity(n_raw);
    for i in 0..n_raw {
        if let (Some(ua), Some(ub)) = (
            intr.unproject_normalized(obs_a[i]),
            intr.unproject_normalized(obs_b[i]),
        ) {
            norm_a.push(ua);
            norm_b.push(ub);
            valid_idx.push(i);
        }
    }
    let n = valid_idx.len();
    if n < 16 {
        return None;
    }

    let sampson_thresh_px = 3.0;
    let trials = 320usize;
    let mut best_inliers: Vec<usize> = Vec::new();
    let mut best_err_sum = f64::INFINITY;
    let mut best_e: Option<FixedMatrix<f64, 3, 3>> = None;

    let mut sub_a = [[0.0; 2]; 8];
    let mut sub_b = [[0.0; 2]; 8];
    for trial in 0..trials {
        let mut chosen = [0usize; 8];
        for k in 0..8 {
            let mut idx = (splitmix64((trial as u64) * 17 + k as u64 + 1) as usize) % n;
            while chosen[..k].contains(&idx) {
                idx = (idx + 1) % n;
            }
            chosen[k] = idx;
            sub_a[k] = norm_a[idx];
            sub_b[k] = norm_b[idx];
        }
        let Some(e) = essential_8point(&sub_a, &sub_b) else {
            continue;
        };
        let mut inliers = Vec::new();
        let mut err_sum = 0.0;
        for i in 0..n {
            let err = sampson_error_px(&e, norm_a[i], norm_b[i], intr.focal);
            if err <= sampson_thresh_px {
                inliers.push(i);
                err_sum += err;
            }
        }
        let better = inliers.len() > best_inliers.len()
            || (inliers.len() == best_inliers.len() && err_sum < best_err_sum);
        if better {
            best_inliers = inliers;
            best_err_sum = err_sum;
            best_e = Some(e);
        }
    }

    if best_inliers.len() < 12 {
        return None;
    }
    let refit_a: Vec<[f64; 2]> = best_inliers.iter().map(|&i| norm_a[i]).collect();
    let refit_b: Vec<[f64; 2]> = best_inliers.iter().map(|&i| norm_b[i]).collect();
    let e = essential_8point(&refit_a, &refit_b).or(best_e)?;
    let candidates = decompose_essential(&e)?;
    let cam_a = Camera {
        r: FixedMatrix::identity(),
        t: Vector3::zeros(),
    };

    let mut best_init: Option<EssentialInit> = None;
    for (r, t) in candidates {
        let cam_b = Camera { r, t };
        let mut tri_inliers = Vec::new();
        let mut parallaxes = Vec::new();
        let mut errs = Vec::new();
        for &i in &best_inliers {
            let orig = valid_idx[i];
            let Some(pt) = triangulate_two_view(&cam_a, norm_a[i], &cam_b, norm_b[i]) else {
                continue;
            };
            let (Some(ea), Some(eb)) = (
                intr.reproj_error_px(&cam_a, pt, obs_a[orig]),
                intr.reproj_error_px(&cam_b, pt, obs_b[orig]),
            ) else {
                continue;
            };
            let ang = parallax_angle_deg(&cam_a, &cam_b, pt);
            if ea <= 4.0 && eb <= 4.0 && ang >= 1.5 {
                tri_inliers.push((track_ids[orig], pt));
                parallaxes.push(ang);
                errs.push(0.5 * (ea + eb));
            }
        }
        if tri_inliers.len() < 12 {
            continue;
        }
        parallaxes.sort_by(f64::total_cmp);
        errs.sort_by(f64::total_cmp);
        let med_par = parallaxes[parallaxes.len() / 2];
        let med_err = errs[errs.len() / 2];
        if med_par < 2.0 {
            continue;
        }
        let better = match &best_init {
            None => true,
            Some(prev) => {
                tri_inliers.len() > prev.inliers.len()
                    || (tri_inliers.len() == prev.inliers.len() && med_err < prev.median_err_px)
            }
        };
        if better {
            best_init = Some(EssentialInit {
                cam_b,
                inliers: tri_inliers,
                median_parallax_deg: med_par,
                median_err_px: med_err,
            });
        }
    }
    best_init
}
