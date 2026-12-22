//! Incremental SfM reconstruction loop (initialization, registration, BA, recovery).

use super::ba::{run_bundle_adjustment, trim_outliers, BaConfig};
use super::geometry::{camera_center, estimate_initial_pair, EssentialInit, SimpleRadial};
use super::pnp::estimate_pose_pnp_ransac;
use super::{
    compute_median_reproj_px, gather_2d3d_for_view, gather_shared_pair_obs, local_covisible_views,
    neighbor_seed_cameras, registered_indices, sanitize_tracks, select_initial_pair_candidates,
    spatial_coverage_score, triangulate_for_views, Camera, NextViewCandidate, Solution,
};
use leto::{FixedMatrix, Vector3};

pub(super) fn solve_internal(
    tracks: &[Vec<(usize, [f64; 2])>],
    views: usize,
    center: [f64; 2],
    initial_focal: f64,
    seed: Option<(&[Option<Camera>], f64)>,
    cancel: &dyn Fn() -> bool,
    progress: &dyn Fn(&str),
) -> Result<Solution, String> {
    if cancel() {
        return Err("cancelled".into());
    }
    if views < 2 {
        return Err("SfM requires at least 2 views".into());
    }
    if !initial_focal.is_finite() || initial_focal <= 1.0 {
        return Err("initial_focal must be finite and > 1.0 px".into());
    }
    if !center[0].is_finite() || !center[1].is_finite() {
        return Err("principal point center must be finite".into());
    }
    if tracks.is_empty() {
        return Err("SfM requires non-empty feature tracks".into());
    }

    progress("Sanitizing multiview tracks");
    let (mut clean_tracks, view_to_tracks) = sanitize_tracks(tracks, views);
    let valid_track_count = clean_tracks.iter().filter(|t| t.len() >= 2).count();
    if valid_track_count < 16 {
        return Err(format!(
            "Insufficient valid multiview tracks ({valid_track_count})"
        ));
    }

    let mut intr = SimpleRadial {
        focal: initial_focal,
        k1: 0.0,
        cx: center[0],
        cy: center[1],
    };

    let (mut cameras, mut points, anchor_a, anchor_b) = if let Some((anchors, k)) = seed {
        let known = registered_indices(anchors);
        if known.len() < 2 || !k.is_finite() {
            return Err("Need two calibrated anchor views".into());
        }
        intr.k1 = k;
        let mut points = vec![None; clean_tracks.len()];
        triangulate_for_views(
            &known,
            &view_to_tracks,
            &clean_tracks,
            anchors,
            &mut points,
            intr,
            2.,
            3.,
        );
        (anchors.to_vec(), points, known[0], None)
    } else {
        progress("Selecting initial camera pair");
        let pair_cands = select_initial_pair_candidates(&clean_tracks, initial_focal);
        if pair_cands.is_empty() {
            return Err("No overlapping camera pair with sufficient tracks found".into());
        }

        let mut best_seed: Option<(usize, usize, EssentialInit)> = None;
        for (va, vb) in pair_cands {
            if cancel() {
                return Err("cancelled".into());
            }
            let (obs_a, obs_b, ids) =
                gather_shared_pair_obs(&clean_tracks, &view_to_tracks, va, vb);
            if ids.len() < 16 {
                continue;
            }
            let Some(init) = estimate_initial_pair(&obs_a, &obs_b, &ids, intr) else {
                continue;
            };
            let good_enough = init.inliers.len() >= 80 && init.median_parallax_deg >= 6.0;
            let better = match &best_seed {
                None => true,
                Some((_, _, prev)) => {
                    init.inliers.len() > prev.inliers.len()
                        || (init.inliers.len() == prev.inliers.len()
                            && init.median_parallax_deg > prev.median_parallax_deg)
                }
            };
            if better {
                best_seed = Some((va, vb, init));
            }
            if good_enough {
                break;
            }
        }

        let Some((anchor_a, anchor_b_view, init)) = best_seed else {
            return Err(
                "Failed to initialize a valid two-view essential geometry with parallax".into(),
            );
        };

        progress(&format!(
            "Starting at views {} and {} with {:.1} degrees parallax",
            anchor_a + 1,
            anchor_b_view + 1,
            init.median_parallax_deg
        ));
        let mut cameras = vec![None; views];
        let mut points = vec![None; clean_tracks.len()];
        cameras[anchor_a] = Some(Camera {
            r: FixedMatrix::identity(),
            t: Vector3::zeros(),
        });
        let cb_center = camera_center(&init.cam_b);
        let base_len = cb_center.norm();
        let anchor_b = (base_len.is_finite() && base_len > 1e-9).then_some((
            anchor_b_view,
            cb_center / base_len,
            base_len,
        ));
        cameras[anchor_b_view] = Some(init.cam_b);
        for (ti, pt) in init.inliers {
            points[ti] = Some(pt);
        }

        // Quick initial 2-view BA to stabilize seed structure before incremental growth.
        let init_cfg = BaConfig {
            refine_intrinsics: false,
            max_iters: 10,
            huber_px: 2.5,
            initial_focal,
            anchor_a,
            anchor_b,
        };
        run_bundle_adjustment(
            &mut cameras,
            &mut points,
            &clean_tracks,
            &[anchor_a, anchor_b_view],
            &mut intr,
            &init_cfg,
            cancel,
        )?;

        (cameras, points, anchor_a, anchor_b)
    };
    let variable = |ids: &[usize]| {
        ids.iter()
            .copied()
            .filter(|&i| seed.is_none_or(|(a, _)| a[i].is_none()))
            .collect::<Vec<_>>()
    };
    let mut failed_attempts = vec![0u8; views];
    let mut last_global_reg = registered_indices(&cameras).len();
    let mut reg_since_local = 0usize;

    progress("Registering cameras incrementally");
    loop {
        if cancel() {
            return Err("cancelled".into());
        }
        let mut best_next: Option<NextViewCandidate> = None;
        for vi in 0..views {
            if cameras[vi].is_some() || failed_attempts[vi] >= 3 {
                continue;
            }
            let (pts_3d, obs_px) =
                gather_2d3d_for_view(vi, &view_to_tracks, &clean_tracks, &points);
            if pts_3d.len() < 12 {
                continue;
            }
            let score = spatial_coverage_score(&obs_px, center);
            let better = match &best_next {
                None => true,
                Some((_, bs, _, _)) => score > *bs,
            };
            if better {
                best_next = Some((vi, score, pts_3d, obs_px));
            }
        }
        let Some((vi, _, pts_3d, obs_px)) = best_next else {
            break;
        };

        let seeds = neighbor_seed_cameras(vi, &cameras, 2);
        let Some(pnp) = estimate_pose_pnp_ransac(&pts_3d, &obs_px, intr, &seeds, 4.0, 12) else {
            failed_attempts[vi] = failed_attempts[vi].saturating_add(1);
            continue;
        };
        cameras[vi] = Some(pnp.camera);
        triangulate_for_views(
            &[vi],
            &view_to_tracks,
            &clean_tracks,
            &cameras,
            &mut points,
            intr,
            2.0,
            4.0,
        );

        let reg_views = registered_indices(&cameras);
        let n_reg = reg_views.len();
        reg_since_local += 1;

        if n_reg >= 3 && (n_reg <= 12 || reg_since_local >= 2) {
            reg_since_local = 0;
            let local =
                local_covisible_views(vi, &view_to_tracks, &clean_tracks, &cameras, &points, 12);
            let local_cfg = BaConfig {
                refine_intrinsics: false,
                max_iters: 8,
                huber_px: 2.5,
                initial_focal,
                anchor_a,
                anchor_b,
            };
            run_bundle_adjustment(
                &mut cameras,
                &mut points,
                &clean_tracks,
                &variable(&local),
                &mut intr,
                &local_cfg,
                cancel,
            )?;
        }

        let next_global_at = (last_global_reg * 135 / 100).max(last_global_reg + 3);
        if n_reg >= next_global_at {
            progress("Running global bundle adjustment");
            let g_cfg = BaConfig {
                refine_intrinsics: seed.is_none() && n_reg >= 6,
                max_iters: 12,
                huber_px: 2.5,
                initial_focal,
                anchor_a,
                anchor_b,
            };
            run_bundle_adjustment(
                &mut cameras,
                &mut points,
                &clean_tracks,
                &variable(&reg_views),
                &mut intr,
                &g_cfg,
                cancel,
            )?;
            trim_outliers(&cameras, &mut points, &mut clean_tracks, intr, 4.0, 1.5);
            triangulate_for_views(
                &reg_views,
                &view_to_tracks,
                &clean_tracks,
                &cameras,
                &mut points,
                intr,
                1.5,
                4.0,
            );
            last_global_reg = n_reg;
        }
    }

    // View recovery sweeps for previously skipped or initially low-overlap cameras.
    for _sweep in 0..3 {
        if cancel() {
            return Err("cancelled".into());
        }
        let mut recovered = Vec::new();
        for vi in 0..views {
            if cameras[vi].is_some() {
                continue;
            }
            let (pts_3d, obs_px) =
                gather_2d3d_for_view(vi, &view_to_tracks, &clean_tracks, &points);
            if pts_3d.len() < 8 {
                continue;
            }
            let seeds = neighbor_seed_cameras(vi, &cameras, 3);
            if let Some(pnp) = estimate_pose_pnp_ransac(&pts_3d, &obs_px, intr, &seeds, 4.5, 8) {
                cameras[vi] = Some(pnp.camera);
                recovered.push(vi);
            }
        }
        if recovered.is_empty() {
            break;
        }
        progress("Recovering remaining camera views");
        triangulate_for_views(
            &recovered,
            &view_to_tracks,
            &clean_tracks,
            &cameras,
            &mut points,
            intr,
            1.5,
            4.0,
        );
        let reg_views = registered_indices(&cameras);
        let r_cfg = BaConfig {
            refine_intrinsics: seed.is_none() && reg_views.len() >= 6,
            max_iters: 12,
            huber_px: 2.5,
            initial_focal,
            anchor_a,
            anchor_b,
        };
        run_bundle_adjustment(
            &mut cameras,
            &mut points,
            &clean_tracks,
            &variable(&reg_views),
            &mut intr,
            &r_cfg,
            cancel,
        )?;
        trim_outliers(&cameras, &mut points, &mut clean_tracks, intr, 3.5, 1.5);
    }

    // Final global BA, tight outlier trimming, re-triangulation, and polish.
    progress("Finalizing global bundle adjustment");
    let reg_views = registered_indices(&cameras);
    let final_cfg1 = BaConfig {
        refine_intrinsics: seed.is_none() && reg_views.len() >= 6,
        max_iters: 20,
        huber_px: 2.0,
        initial_focal,
        anchor_a,
        anchor_b,
    };
    run_bundle_adjustment(
        &mut cameras,
        &mut points,
        &clean_tracks,
        &variable(&reg_views),
        &mut intr,
        &final_cfg1,
        cancel,
    )?;
    trim_outliers(&cameras, &mut points, &mut clean_tracks, intr, 2.5, 1.5);
    triangulate_for_views(
        &reg_views,
        &view_to_tracks,
        &clean_tracks,
        &cameras,
        &mut points,
        intr,
        1.5,
        2.5,
    );
    let final_cfg2 = BaConfig {
        refine_intrinsics: seed.is_none() && reg_views.len() >= 6,
        max_iters: 15,
        huber_px: 2.0,
        initial_focal,
        anchor_a,
        anchor_b,
    };
    run_bundle_adjustment(
        &mut cameras,
        &mut points,
        &clean_tracks,
        &variable(&reg_views),
        &mut intr,
        &final_cfg2,
        cancel,
    )?;

    // Drop cameras with insufficient valid inlier observations after trimming.
    let mut cam_obs_counts = vec![0usize; views];
    for (ti, obs_list) in clean_tracks.iter().enumerate() {
        let Some(pt) = points[ti] else { continue };
        for &(vi, px) in obs_list {
            if let Some(cam) = cameras[vi].as_ref()
                && intr.reproj_error_px(cam, pt, px).is_some_and(|e| e <= 2.5)
            {
                cam_obs_counts[vi] += 1;
            }
        }
    }
    for vi in 0..views {
        if cameras[vi].is_some()
            && cam_obs_counts[vi] < 6
            && seed.is_none_or(|(a, _)| a[vi].is_none())
        {
            cameras[vi] = None;
        }
    }

    let n_cams = cameras.iter().filter(|c| c.is_some()).count();
    let n_pts = points.iter().filter(|p| p.is_some()).count();
    if n_cams < 2 || n_pts < 6 {
        return Err(format!(
            "SfM converged with insufficient support ({n_cams} cameras, {n_pts} points)"
        ));
    }

    let median_px = compute_median_reproj_px(&cameras, &points, &clean_tracks, intr);
    if !median_px.is_finite() {
        return Err("SfM produced non-finite reprojection error".into());
    }

    Ok(Solution {
        cameras,
        points,
        focal: intr.focal,
        k1: intr.k1,
        median_px,
    })
}
