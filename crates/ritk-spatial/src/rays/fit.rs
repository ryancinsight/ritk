//! Least-squares and consensus-refit helpers for ray intersection.

use super::{
    dot, forward_ray_error, has_adequate_baseline, norm, vec_add, vec_scale, vec_sub, Hypothesis,
    UnitRay, MAX_REFIT_CANDIDATES, MAX_REFIT_ITERS,
};
use std::cmp::Ordering;

fn solve_linear_3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Option<[f64; 3]> {
    let trace = a[0][0].abs() + a[1][1].abs() + a[2][2].abs();
    if !trace.is_finite() || trace <= 1e-12 {
        return None;
    }
    let pivot_min = 1e-12 * trace;

    for col in 0..3 {
        let mut pivot_row = col;
        let mut pivot_val = a[col][col].abs();
        for row in (col + 1)..3 {
            let v = a[row][col].abs();
            if v > pivot_val {
                pivot_val = v;
                pivot_row = row;
            }
        }
        if !pivot_val.is_finite() || pivot_val < pivot_min {
            return None;
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
            b.swap(col, pivot_row);
        }
        let diag = a[col][col];
        for row in (col + 1)..3 {
            let factor = a[row][col] / diag;
            a[row][col] = 0.0;
            for k in (col + 1)..3 {
                a[row][k] -= factor * a[col][k];
            }
            b[row] -= factor * b[col];
        }
    }

    let mut x = [0.0; 3];
    for row in (0..3).rev() {
        let mut rhs = b[row];
        for k in (row + 1)..3 {
            rhs -= a[row][k] * x[k];
        }
        let val = rhs / a[row][row];
        if !val.is_finite() {
            return None;
        }
        x[row] = val;
    }
    Some(x)
}

fn solve_least_squares(rays: &[UnitRay], inliers: &[usize]) -> Option<[f64; 3]> {
    if inliers.len() < 2 {
        return None;
    }
    let inv_k = 1.0 / inliers.len() as f64;
    let mut mean_o = [0.0; 3];
    for &idx in inliers {
        mean_o = vec_add(mean_o, rays[idx].origin);
    }
    mean_o = vec_scale(mean_o, inv_k);
    if !mean_o.iter().all(|v| v.is_finite()) {
        return None;
    }

    let mut a = [[0.0; 3]; 3];
    let mut b = [0.0; 3];
    for &idx in inliers {
        let ray = &rays[idx];
        let r = vec_sub(ray.origin, mean_o);
        let d = ray.dir;
        let rd = dot(r, d);
        for row in 0..3 {
            for col in 0..3 {
                let eye = if row == col { 1.0 } else { 0.0 };
                a[row][col] += eye - d[row] * d[col];
            }
            b[row] += r[row] - rd * d[row];
        }
    }

    let x_rel = solve_linear_3x3(a, b)?;
    let point = vec_add(mean_o, x_rel);
    point.iter().all(|v| v.is_finite()).then_some(point)
}

pub(super) fn refit_consensus(
    rays: &[UnitRay],
    seed: [f64; 3],
    min_angle_rad: f64,
    max_error: f64,
    required_inliers: usize,
) -> Option<([f64; 3], Vec<usize>, f64)> {
    let mut point = seed;
    let mut prev_inliers: Vec<usize> = Vec::new();

    for _ in 0..MAX_REFIT_ITERS {
        let mut inliers = Vec::new();
        for (idx, ray) in rays.iter().enumerate() {
            if forward_ray_error(ray, point).is_some_and(|err| err <= max_error) {
                inliers.push(idx);
            }
        }
        if inliers.len() < required_inliers || !has_adequate_baseline(rays, &inliers, min_angle_rad)
        {
            return None;
        }
        let next = solve_least_squares(rays, &inliers)?;
        let tol = 1e-12 * (1.0 + norm(point));
        let converged = inliers == prev_inliers && norm(vec_sub(next, point)) <= tol;
        point = next;
        prev_inliers = inliers;
        if converged {
            break;
        }
    }

    let mut final_inliers = Vec::new();
    let mut err_sq_sum = 0.0;
    for (idx, ray) in rays.iter().enumerate() {
        if let Some(err) = forward_ray_error(ray, point)
            && err <= max_error
        {
            final_inliers.push(idx);
            err_sq_sum += err * err;
        }
    }
    if final_inliers.len() < required_inliers
        || !err_sq_sum.is_finite()
        || !has_adequate_baseline(rays, &final_inliers, min_angle_rad)
    {
        return None;
    }
    Some((point, final_inliers, err_sq_sum))
}

pub(super) fn compare_hypothesis(a: &Hypothesis, b: &Hypothesis) -> Ordering {
    match b.score_inliers.cmp(&a.score_inliers) {
        Ordering::Equal => match a.err_sum.total_cmp(&b.err_sum) {
            Ordering::Equal => a.pair_order.cmp(&b.pair_order),
            other => other,
        },
        other => other,
    }
}

pub(super) fn insert_hypothesis(
    candidates: &mut Vec<Hypothesis>,
    cand: Hypothesis,
    dedup_tol: f64,
) {
    if let Some(pos) = candidates
        .iter()
        .position(|existing| norm(vec_sub(existing.point, cand.point)) <= dedup_tol)
    {
        if compare_hypothesis(&cand, &candidates[pos]) == Ordering::Less {
            candidates[pos] = cand;
            candidates.sort_by(compare_hypothesis);
        }
        return;
    }

    candidates.push(cand);
    candidates.sort_by(compare_hypothesis);
    candidates.truncate(MAX_REFIT_CANDIDATES);
}
