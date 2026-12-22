//! Huber cost evaluation, scale-gauge cost, and outlier trimming for bundle adjustment.

use super::ba::{BaConfig, TrackCache, GAUGE_WEIGHT, NUM_PARTITIONS};
use super::geometry::{camera_center, parallax_angle_deg, SimpleRadial};
use super::Camera;
use moirai_parallel::{map_collect_with, Parallel};

pub(super) struct PartitionAccum {
    pub(super) s: Vec<f64>,
    pub(super) rhs: Vec<f64>,
    pub(super) caches: Vec<TrackCache>,
}

#[inline]
pub(super) fn huber_cost_and_weight(err: f64, delta: f64) -> (f64, f64) {
    if err <= delta || err <= 1e-12 {
        (0.5 * err * err, 1.0)
    } else if err > 5.0 * delta {
        // Gross correspondence errors belong to a competing motion. Limit
        // their influence in the cost and in the normal equations alike.
        (4.5 * delta * delta, 0.0)
    } else {
        (delta * (err - 0.5 * delta), delta / err)
    }
}

pub(super) fn gauge_cost(cameras: &[Option<Camera>], config: &BaConfig) -> f64 {
    let Some((vb, u_ab, target_d)) = config.anchor_b else {
        return 0.0;
    };
    let (Some(ca), Some(cb)) = (
        cameras.get(config.anchor_a).and_then(Option::as_ref),
        cameras.get(vb).and_then(Option::as_ref),
    ) else {
        return 0.0;
    };
    let e = (camera_center(cb) - camera_center(ca)).dot(u_ab) - target_d;
    0.5 * GAUGE_WEIGHT * e * e
}

pub(super) fn eval_total_cost(
    cameras: &[Option<Camera>],
    points: &[Option<[f64; 3]>],
    obs_by_track: &[Vec<(usize, [f64; 2])>],
    active_tracks: &[usize],
    intr: SimpleRadial,
    config: &BaConfig,
) -> f64 {
    let chunk_len = active_tracks.len().div_ceil(NUM_PARTITIONS).max(1);
    let chunks: Vec<&[usize]> = active_tracks.chunks(chunk_len).collect();
    let part_costs: Vec<f64> = map_collect_with::<Parallel, _, _, _>(&chunks, |chunk| {
        let mut sum = 0.0;
        for &ti in *chunk {
            let Some(pt) = points[ti] else { continue };
            for &(vi, obs) in &obs_by_track[ti] {
                let Some(cam) = cameras[vi].as_ref() else {
                    continue;
                };
                if let Some(err) = intr.reproj_error_px(cam, pt, obs) {
                    let (c, _) = huber_cost_and_weight(err, config.huber_px);
                    sum += c;
                } else {
                    sum += 1e6;
                }
            }
        }
        sum
    });
    let mut total = gauge_cost(cameras, config);
    for c in part_costs {
        total += c;
    }
    total
}

/// Trim outlier observations exceeding `max_err_px` or behind cameras, and clear
/// points that drop below 2 valid observations or `min_angle_deg` parallax.
pub(super) fn trim_outliers(
    cameras: &[Option<Camera>],
    points: &mut [Option<[f64; 3]>],
    obs_by_track: &mut [Vec<(usize, [f64; 2])>],
    intr: SimpleRadial,
    max_err_px: f64,
    min_angle_deg: f64,
) -> usize {
    let mut removed = 0usize;
    for (ti, obs_list) in obs_by_track.iter_mut().enumerate() {
        let Some(pt) = points[ti] else { continue };
        let before = obs_list.len();
        obs_list.retain(|&(vi, px)| {
            let Some(cam) = cameras.get(vi).and_then(Option::as_ref) else {
                return true;
            };
            intr.reproj_error_px(cam, pt, px)
                .is_some_and(|e| e <= max_err_px)
        });
        removed += before - obs_list.len();

        let reg_cams: Vec<&Camera> = obs_list
            .iter()
            .filter_map(|&(vi, _)| cameras.get(vi).and_then(Option::as_ref))
            .collect();
        if reg_cams.len() < 2 {
            points[ti] = None;
            continue;
        }
        let mut max_ang = 0.0f64;
        let step = (reg_cams.len() / 12).max(1);
        let sample: Vec<&Camera> = reg_cams.iter().copied().step_by(step).collect();
        for i in 0..sample.len() {
            for j in (i + 1)..sample.len() {
                max_ang = max_ang.max(parallax_angle_deg(sample[i], sample[j], pt));
            }
        }
        if max_ang < min_angle_deg {
            points[ti] = None;
        }
    }
    removed
}
