//! Deterministic, dependency-free robust forward-ray intersection in 3-D physical coordinates.
//!
//! Uses bounded pairwise ray hypotheses, forward-only orthogonal ray-distance
//! scoring, adequate baseline checks within the inlier set, and origin-centered
//! linear least-squares consensus refitting.

use std::cmp::Ordering;
use std::collections::BTreeSet;
use std::f64::consts::{FRAC_PI_2, PI};

/// Maximum number of rays considered for pairwise hypothesis generation (`<= 496` pairs).
pub(super) const MAX_HYPOTHESIS_RAYS: usize = 32;
/// Maximum number of rays evaluated while scoring candidate hypotheses.
pub(super) const MAX_SCORE_RAYS: usize = 128;
/// Maximum number of distinct top-scoring hypotheses passed to full least-squares refit.
pub(super) const MAX_REFIT_CANDIDATES: usize = 4;
/// Maximum consensus refinement iterations per hypothesis.
pub(super) const MAX_REFIT_ITERS: usize = 6;
/// Inlier count above which baseline verification uses deterministic extremal anchors.
pub(super) const EXACT_BASELINE_LIMIT: usize = 64;

#[derive(Clone, Copy, Debug)]
pub(super) struct UnitRay {
    origin: [f64; 3],
    dir: [f64; 3],
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Hypothesis {
    point: [f64; 3],
    score_inliers: usize,
    err_sum: f64,
    pair_order: usize,
}

#[inline]
pub(super) const fn vec_sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub(super) const fn vec_add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub(super) const fn vec_scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
pub(super) const fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub(super) const fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub(super) fn norm(a: [f64; 3]) -> f64 {
    a[0].hypot(a[1]).hypot(a[2])
}

#[inline]
fn ray_angle_rad(a: [f64; 3], b: [f64; 3]) -> f64 {
    norm(cross(a, b)).atan2(dot(a, b))
}

#[inline]
fn is_adequate_angle(a: [f64; 3], b: [f64; 3], min_angle_rad: f64) -> bool {
    let theta = ray_angle_rad(a, b);
    let anti_limit = if min_angle_rad <= FRAC_PI_2 {
        min_angle_rad
    } else {
        1e-3
    };
    theta.is_finite() && theta >= min_angle_rad && (PI - theta) >= anti_limit
}

fn normalize_rays(rays: &[([f64; 3], [f64; 3])]) -> Option<Vec<UnitRay>> {
    let mut unit = Vec::with_capacity(rays.len());
    for &(origin, direction) in rays {
        if !origin.iter().all(|v| v.is_finite()) || !direction.iter().all(|v| v.is_finite()) {
            return None;
        }
        let len = norm(direction);
        if !len.is_finite() || len <= 1e-12 {
            return None;
        }
        let dir = [direction[0] / len, direction[1] / len, direction[2] / len];
        if !dir.iter().all(|v| v.is_finite()) {
            return None;
        }
        unit.push(UnitRay { origin, dir });
    }
    Some(unit)
}

pub(super) fn forward_ray_error(ray: &UnitRay, point: [f64; 3]) -> Option<f64> {
    let delta = vec_sub(point, ray.origin);
    let t = dot(delta, ray.dir);
    if !t.is_finite() || t <= 0.0 {
        return None;
    }
    let perp = vec_sub(delta, vec_scale(ray.dir, t));
    let err = norm(perp);
    err.is_finite().then_some(err)
}

fn intersect_pair(
    a: &UnitRay,
    b: &UnitRay,
    min_angle_rad: f64,
    max_error: f64,
) -> Option<[f64; 3]> {
    if !is_adequate_angle(a.dir, b.dir, min_angle_rad) {
        return None;
    }
    let c = dot(a.dir, b.dir);
    let denom = 1.0 - c * c;
    if !denom.is_finite() || denom <= 1e-12 {
        return None;
    }
    let w = vec_sub(b.origin, a.origin);
    let wa = dot(w, a.dir);
    let wb = dot(w, b.dir);
    let ta = (wa - c * wb) / denom;
    let tb = (c * wa - wb) / denom;
    if !ta.is_finite() || !tb.is_finite() || ta <= 0.0 || tb <= 0.0 {
        return None;
    }
    let pa = vec_add(a.origin, vec_scale(a.dir, ta));
    let pb = vec_add(b.origin, vec_scale(b.dir, tb));
    let mid = vec_scale(vec_add(pa, pb), 0.5);
    if !mid.iter().all(|v| v.is_finite()) {
        return None;
    }
    let err = 0.5 * norm(vec_sub(pa, pb));
    (err.is_finite() && err <= max_error).then_some(mid)
}

fn select_deterministic_indices(n: usize, cap: usize) -> Vec<usize> {
    if n <= cap {
        return (0..n).collect();
    }
    let mut picked = BTreeSet::new();
    let half = cap / 2;
    if half > 1 {
        for k in 0..half {
            let idx = (k * (n - 1)) / (half - 1);
            picked.insert(idx);
        }
    } else if half == 1 {
        picked.insert(0);
    }

    let seed = tyche_core::Seed::new(0x5241_5953_5041_4952);
    let mut step = 1u64;
    while picked.len() < cap {
        let mixed = tyche_core::Counter::<tyche_core::UserDomain<2>, tyche_core::SplitMix64>::word(
            seed, step, 0,
        ) >> 32;
        let mut idx = (mixed as usize) % n;
        while !picked.insert(idx) {
            idx = (idx + 1) % n;
        }
        step = step.wrapping_add(1);
    }
    picked.into_iter().collect()
}

pub(super) fn has_adequate_baseline(
    rays: &[UnitRay],
    inliers: &[usize],
    min_angle_rad: f64,
) -> bool {
    let k = inliers.len();
    if k < 2 {
        return false;
    }
    if k <= EXACT_BASELINE_LIMIT {
        for i in 0..k {
            let di = rays[inliers[i]].dir;
            for j in (i + 1)..k {
                if is_adequate_angle(di, rays[inliers[j]].dir, min_angle_rad) {
                    return true;
                }
            }
        }
        return false;
    }

    let mut mean = [0.0; 3];
    let mut min_axis = [inliers[0]; 3];
    let mut max_axis = [inliers[0]; 3];
    for &idx in inliers {
        let d = rays[idx].dir;
        mean = vec_add(mean, d);
        for axis in 0..3 {
            if d[axis] < rays[min_axis[axis]].dir[axis] {
                min_axis[axis] = idx;
            }
            if d[axis] > rays[max_axis[axis]].dir[axis] {
                max_axis[axis] = idx;
            }
        }
    }

    let mut anchors = vec![inliers[0]];
    anchors.extend_from_slice(&min_axis);
    anchors.extend_from_slice(&max_axis);

    let mean_len = norm(mean);
    if mean_len.is_finite() && mean_len > 1e-12 {
        let mean_dir = vec_scale(mean, 1.0 / mean_len);
        let mut farthest = inliers[0];
        let mut min_dot = dot(rays[farthest].dir, mean_dir);
        for &idx in inliers.iter().skip(1) {
            let c = dot(rays[idx].dir, mean_dir);
            if c < min_dot {
                min_dot = c;
                farthest = idx;
            }
        }
        anchors.push(farthest);

        let f_dir = rays[farthest].dir;
        let mut opposite = inliers[0];
        let mut max_ang = ray_angle_rad(rays[opposite].dir, f_dir);
        for &idx in inliers.iter().skip(1) {
            let ang = ray_angle_rad(rays[idx].dir, f_dir);
            if ang > max_ang {
                max_ang = ang;
                opposite = idx;
            }
        }
        anchors.push(opposite);
    }

    anchors.sort_unstable();
    anchors.dedup();
    for &a in &anchors {
        let da = rays[a].dir;
        for &b in inliers {
            if a != b && is_adequate_angle(da, rays[b].dir, min_angle_rad) {
                return true;
            }
        }
    }
    false
}

mod fit;
use fit::{insert_hypothesis, refit_consensus};

/// Intersect calibrated 3-D forward rays `(origin, direction)` in the caller's physical units.
///
/// Rejects non-finite coordinates, degenerate/zero directions, parallel or collinear
/// anti-parallel geometry, and invalid thresholds (`min_angle_deg` outside `(0, 180)` or
/// negative `max_error`).
///
/// Uses deterministic bounded-cost pairwise hypotheses followed by origin-centered
/// least-squares consensus refitting over all rays. Returns `Some((point, inlier_indices))`
/// only when at least `ceil(0.6 * rays.len())` rays (and at least 3 rays when
/// `rays.len() >= 3`) lie within `max_error` in front of their origins and contain an
/// adequate baseline angle (`>= min_angle_deg`) among the inliers themselves.
#[must_use]
pub fn intersect_rays(
    rays: &[([f64; 3], [f64; 3])],
    min_angle_deg: f64,
    max_error: f64,
) -> Option<([f64; 3], Vec<usize>)> {
    let n = rays.len();
    if n < 2
        || !min_angle_deg.is_finite()
        || min_angle_deg <= 0.0
        || min_angle_deg >= 180.0
        || !max_error.is_finite()
        || max_error < 0.0
    {
        return None;
    }

    let unit_rays = normalize_rays(rays)?;
    let min_angle_rad = min_angle_deg.to_radians();
    let min_support = (n / 5) * 3 + ((n % 5) * 3).div_ceil(5);
    let required_inliers = if n >= 3 { min_support.max(3) } else { 2 };

    let hyp_indices = select_deterministic_indices(n, MAX_HYPOTHESIS_RAYS);
    let score_indices = select_deterministic_indices(n, MAX_SCORE_RAYS);
    let dedup_tol = 0.25 * max_error.max(1e-6);

    let mut candidates: Vec<Hypothesis> = Vec::with_capacity(MAX_REFIT_CANDIDATES + 1);
    let mut pair_order = 0usize;
    for i in 0..hyp_indices.len() {
        let ra = &unit_rays[hyp_indices[i]];
        for j in (i + 1)..hyp_indices.len() {
            let rb = &unit_rays[hyp_indices[j]];
            let current_order = pair_order;
            pair_order += 1;
            let Some(seed) = intersect_pair(ra, rb, min_angle_rad, max_error) else {
                continue;
            };
            let mut score_inliers = 0usize;
            let mut err_sum = 0.0;
            for &si in &score_indices {
                if let Some(err) = forward_ray_error(&unit_rays[si], seed)
                    && err <= max_error
                {
                    score_inliers += 1;
                    err_sum += err;
                }
            }
            if score_inliers >= 2 && err_sum.is_finite() {
                insert_hypothesis(
                    &mut candidates,
                    Hypothesis {
                        point: seed,
                        score_inliers,
                        err_sum,
                        pair_order: current_order,
                    },
                    dedup_tol,
                );
            }
        }
    }

    let mut best: Option<([f64; 3], Vec<usize>, f64)> = None;
    for cand in candidates {
        let Some((point, inliers, err_sq_sum)) = refit_consensus(
            &unit_rays,
            cand.point,
            min_angle_rad,
            max_error,
            required_inliers,
        ) else {
            continue;
        };
        let is_better = match &best {
            None => true,
            Some((_, best_inliers, best_err_sq)) => match inliers.len().cmp(&best_inliers.len()) {
                Ordering::Greater => true,
                Ordering::Less => false,
                Ordering::Equal => err_sq_sum.total_cmp(best_err_sq) == Ordering::Less,
            },
        };
        if is_better {
            best = Some((point, inliers, err_sq_sum));
        }
    }

    best.map(|(point, inliers, _)| (point, inliers))
}

#[cfg(test)]
mod tests;
