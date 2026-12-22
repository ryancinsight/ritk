//! Incremental Structure-from-Motion with shared focal length and radial distortion (`k1`).
//!
//! Recovers camera poses and sparse 3-D structure from ordered or unordered
//! multiview pixel tracks using essential-matrix RANSAC initialization,
//! Grunert P3P-RANSAC pose estimation, robust multiview triangulation, view
//! recovery sweeps, and deterministic parallel Schur-complement bundle adjustment.

mod ba;
mod ba_cost;
mod essential;
mod geometry;
mod incremental;
mod p3p;
mod pnp;

use geometry::{triangulate_multiview, SimpleRadial};
use incremental::solve_internal;
use leto::{FixedMatrix, Vector3};
use std::collections::{BTreeMap, BTreeSet};

/// Recovered camera extrinsics mapping world coordinates to camera coordinates
/// (`p_cam = r * p_world + t`).
#[derive(Debug, Clone)]
pub struct Camera {
    pub r: FixedMatrix<f64, 3, 3>,
    pub t: Vector3<f64>,
}

impl Camera {
    /// Construct a camera from `leto` rotation matrix and translation vector.
    pub fn from_leto(r: FixedMatrix<f64, 3, 3>, t: Vector3<f64>) -> Self {
        Self { r, t }
    }

    /// Return the 3×3 rotation matrix as a `leto::FixedMatrix`.
    pub fn rotation_leto(&self) -> FixedMatrix<f64, 3, 3> {
        self.r
    }

    /// Return the translation vector as a `leto::Vector3`.
    pub fn translation_leto(&self) -> Vector3<f64> {
        self.t
    }

    /// Replace rotation and translation from `leto` types.
    pub fn set_leto(&mut self, r: FixedMatrix<f64, 3, 3>, t: Vector3<f64>) {
        self.r = r;
        self.t = t;
    }
}

/// Output of incremental SfM and global bundle adjustment.
#[derive(Debug, Clone)]
pub struct Solution {
    pub cameras: Vec<Option<Camera>>,
    pub points: Vec<Option<[f64; 3]>>,
    pub focal: f64,
    pub k1: f64,
    pub median_px: f64,
}

/// Resection from calibrated image observations and known 3D positions.
pub fn resect(
    points: &[[f64; 3]],
    pixels: &[[f64; 2]],
    center: [f64; 2],
    focal: f64,
    k1: f64,
    max_px: f64,
) -> Option<Camera> {
    if points.len() != pixels.len() || points.len() < 8 {
        return None;
    }
    let intr = SimpleRadial {
        focal,
        k1,
        cx: center[0],
        cy: center[1],
    };
    let p = pnp::estimate_pose_pnp_ransac(points, pixels, intr, &[], max_px, 8)?;
    (p.inliers.len() >= 8 && p.median_err_px <= max_px).then_some(p.camera)
}

pub(super) type TrackObservations = Vec<(usize, [f64; 2])>;
pub(super) type SanitizedTracks = (Vec<TrackObservations>, Vec<Vec<usize>>);
pub(super) type NextViewCandidate = (usize, usize, Vec<[f64; 3]>, Vec<[f64; 2]>);

pub(super) fn sanitize_tracks(tracks: &[TrackObservations], views: usize) -> SanitizedTracks {
    let mut clean = Vec::with_capacity(tracks.len());
    let mut view_to_tracks = vec![Vec::new(); views];
    for (ti, track) in tracks.iter().enumerate() {
        let mut seen = BTreeSet::new();
        let mut kept = Vec::with_capacity(track.len());
        for &(vi, px) in track {
            if vi < views && px[0].is_finite() && px[1].is_finite() && seen.insert(vi) {
                kept.push((vi, px));
            }
        }
        kept.sort_by_key(|&(vi, _)| vi);
        if kept.len() >= 2 {
            for &(vi, _) in &kept {
                view_to_tracks[vi].push(ti);
            }
            clean.push(kept);
        } else {
            clean.push(Vec::new());
        }
    }
    (clean, view_to_tracks)
}

pub(super) fn select_initial_pair_candidates(
    tracks: &[Vec<(usize, [f64; 2])>],
    initial_focal: f64,
) -> Vec<(usize, usize)> {
    let mut pair_counts: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    let mut pair_disp: BTreeMap<(usize, usize), Vec<f64>> = BTreeMap::new();

    for track in tracks {
        if track.len() < 2 {
            continue;
        }
        let step = (track.len() / 10).max(1);
        let sample: Vec<(usize, [f64; 2])> = track.iter().copied().step_by(step).collect();
        for i in 0..sample.len() {
            let (va, pa) = sample[i];
            for &(vb, pb) in &sample[(i + 1)..] {
                if va >= vb {
                    continue;
                }
                let entry = pair_counts.entry((va, vb)).or_insert(0);
                *entry += 1;
                let disp_list = pair_disp.entry((va, vb)).or_default();
                if disp_list.len() < 64 {
                    disp_list.push((pa[0] - pb[0]).hypot(pa[1] - pb[1]));
                }
            }
        }
    }

    let min_disp_px = 0.075 * initial_focal;
    let mut scored: Vec<(bool, usize, f64, usize, usize)> = pair_counts
        .into_iter()
        .filter(|&(_, cnt)| cnt >= 16)
        .map(|((a, b), cnt)| {
            let mut med_disp = 0.0;
            if let Some(ds) = pair_disp.get_mut(&(a, b))
                && !ds.is_empty()
            {
                ds.sort_by(f64::total_cmp);
                med_disp = ds[ds.len() / 2];
            }
            let good_flow = med_disp >= min_disp_px;
            (good_flow, cnt, med_disp, a, b)
        })
        .collect();

    scored.sort_by(|x, y| {
        y.0.cmp(&x.0)
            .then_with(|| y.1.cmp(&x.1))
            .then_with(|| y.2.total_cmp(&x.2))
            .then_with(|| x.3.cmp(&y.3))
            .then_with(|| x.4.cmp(&y.4))
    });

    // Favor diverse starting views while retaining up to 16 strong pairs.
    let mut chosen = Vec::with_capacity(16);
    let mut view_hits = BTreeMap::<usize, usize>::new();
    for &(_, _, _, a, b) in &scored {
        let ha = *view_hits.get(&a).unwrap_or(&0);
        let hb = *view_hits.get(&b).unwrap_or(&0);
        if ha >= 3 && hb >= 3 {
            continue;
        }
        chosen.push((a, b));
        *view_hits.entry(a).or_insert(0) += 1;
        *view_hits.entry(b).or_insert(0) += 1;
        if chosen.len() >= 16 {
            break;
        }
    }
    if chosen.is_empty() {
        for &(_, _, _, a, b) in scored.iter().take(16) {
            chosen.push((a, b));
        }
    }
    chosen
}

pub(super) fn gather_shared_pair_obs(
    tracks: &[Vec<(usize, [f64; 2])>],
    view_to_tracks: &[Vec<usize>],
    va: usize,
    vb: usize,
) -> (Vec<[f64; 2]>, Vec<[f64; 2]>, Vec<usize>) {
    let mut obs_a = Vec::new();
    let mut obs_b = Vec::new();
    let mut ids = Vec::new();
    let list = if view_to_tracks[va].len() <= view_to_tracks[vb].len() {
        &view_to_tracks[va]
    } else {
        &view_to_tracks[vb]
    };
    for &ti in list {
        let mut pa = None;
        let mut pb = None;
        for &(vi, px) in &tracks[ti] {
            if vi == va {
                pa = Some(px);
            } else if vi == vb {
                pb = Some(px);
            }
        }
        if let (Some(a), Some(b)) = (pa, pb) {
            obs_a.push(a);
            obs_b.push(b);
            ids.push(ti);
        }
    }
    (obs_a, obs_b, ids)
}

fn triangulate_for_views(
    views_to_check: &[usize],
    view_to_tracks: &[Vec<usize>],
    tracks: &[Vec<(usize, [f64; 2])>],
    cameras: &[Option<Camera>],
    points: &mut [Option<[f64; 3]>],
    intr: SimpleRadial,
    min_angle_deg: f64,
    max_err_px: f64,
) -> usize {
    let mut visited = BTreeSet::new();
    let mut added = 0usize;
    for &vi in views_to_check {
        for &ti in &view_to_tracks[vi] {
            if points[ti].is_some() || !visited.insert(ti) {
                continue;
            }
            let mut cams = Vec::new();
            let mut obs = Vec::new();
            for &(v, px) in &tracks[ti] {
                if let Some(cam) = cameras[v].as_ref() {
                    cams.push(cam);
                    obs.push(px);
                }
            }
            if cams.len() < 2 {
                continue;
            }
            if let Some((pt, _inliers)) =
                triangulate_multiview(&cams, &obs, intr, min_angle_deg, max_err_px)
            {
                points[ti] = Some(pt);
                added += 1;
            }
        }
    }
    added
}

pub(super) fn gather_2d3d_for_view(
    vi: usize,
    view_to_tracks: &[Vec<usize>],
    tracks: &[Vec<(usize, [f64; 2])>],
    points: &[Option<[f64; 3]>],
) -> (Vec<[f64; 3]>, Vec<[f64; 2]>) {
    let mut pts_3d = Vec::new();
    let mut obs_px = Vec::new();
    for &ti in &view_to_tracks[vi] {
        let Some(pt) = points[ti] else { continue };
        if let Some(&(_, px)) = tracks[ti].iter().find(|&&(v, _)| v == vi) {
            pts_3d.push(pt);
            obs_px.push(px);
        }
    }
    (pts_3d, obs_px)
}

pub(super) fn spatial_coverage_score(obs_px: &[[f64; 2]], center: [f64; 2]) -> usize {
    let half_w = center[0].max(1.0);
    let half_h = center[1].max(1.0);
    let mut cells = 0u64;
    for &[x, y] in obs_px {
        let gx = ((x / (2.0 * half_w)) * 8.0).clamp(0.0, 7.0) as u32;
        let gy = ((y / (2.0 * half_h)) * 8.0).clamp(0.0, 7.0) as u32;
        cells |= 1u64 << (gy * 8 + gx);
    }
    cells.count_ones() as usize * 4 + obs_px.len()
}

pub(super) fn neighbor_seed_cameras(
    vi: usize,
    cameras: &[Option<Camera>],
    radius: usize,
) -> Vec<Camera> {
    let mut seeds = Vec::new();
    for d in 1..=radius {
        if let Some(prev) = vi.checked_sub(d)
            && let Some(cam) = cameras[prev].as_ref()
        {
            seeds.push(cam.clone());
        }
        let next = vi + d;
        if next < cameras.len()
            && let Some(cam) = cameras[next].as_ref()
        {
            seeds.push(cam.clone());
        }
    }
    seeds
}

pub(super) fn local_covisible_views(
    focus: usize,
    view_to_tracks: &[Vec<usize>],
    tracks: &[Vec<(usize, [f64; 2])>],
    cameras: &[Option<Camera>],
    points: &[Option<[f64; 3]>],
    max_views: usize,
) -> Vec<usize> {
    let mut counts = BTreeMap::<usize, usize>::new();
    for &ti in &view_to_tracks[focus] {
        if points[ti].is_none() {
            continue;
        }
        for &(vi, _) in &tracks[ti] {
            if vi != focus && cameras[vi].is_some() {
                *counts.entry(vi).or_insert(0) += 1;
            }
        }
    }
    let mut ranked: Vec<(usize, usize)> = counts.into_iter().collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut out = vec![focus];
    for (vi, _) in ranked.into_iter().take(max_views.saturating_sub(1)) {
        out.push(vi);
    }
    out.sort_unstable();
    out
}

pub(super) fn registered_indices(cameras: &[Option<Camera>]) -> Vec<usize> {
    cameras
        .iter()
        .enumerate()
        .filter_map(|(i, c)| c.as_ref().map(|_| i))
        .collect()
}

fn compute_median_reproj_px(
    cameras: &[Option<Camera>],
    points: &[Option<[f64; 3]>],
    tracks: &[Vec<(usize, [f64; 2])>],
    intr: SimpleRadial,
) -> f64 {
    let mut errs = Vec::new();
    for (ti, obs_list) in tracks.iter().enumerate() {
        let Some(pt) = points[ti] else { continue };
        for &(vi, px) in obs_list {
            let Some(cam) = cameras.get(vi).and_then(Option::as_ref) else {
                continue;
            };
            if let Some(err) = intr.reproj_error_px(cam, pt, px) {
                errs.push(err);
            }
        }
    }
    if errs.is_empty() {
        return f64::INFINITY;
    }
    errs.sort_by(f64::total_cmp);
    errs[errs.len() / 2]
}

/// Solve incremental Structure-from-Motion and global bundle adjustment over multiview pixel tracks.
///
/// Uses a shared pinhole focal length `f` and single radial distortion coefficient `k1`
/// centered at `center = [cx, cy]`. Does not assume a closed camera loop.
pub fn solve(
    tracks: &[Vec<(usize, [f64; 2])>],
    views: usize,
    center: [f64; 2],
    initial_focal: f64,
    cancel: &dyn Fn() -> bool,
    progress: &dyn Fn(&str),
) -> Result<Solution, String> {
    solve_internal(tracks, views, center, initial_focal, None, cancel, progress)
}

/// Extend a calibrated rig without allowing uncertain correspondences to
/// move the metric anchors or change the lens model.
pub fn extend(
    tracks: &[Vec<(usize, [f64; 2])>],
    anchors: &[Option<Camera>],
    center: [f64; 2],
    focal: f64,
    k1: f64,
    cancel: &dyn Fn() -> bool,
    progress: &dyn Fn(&str),
) -> Result<Solution, String> {
    solve_internal(
        tracks,
        anchors.len(),
        center,
        focal,
        Some((anchors, k1)),
        cancel,
        progress,
    )
}

#[cfg(test)]
mod tests;
