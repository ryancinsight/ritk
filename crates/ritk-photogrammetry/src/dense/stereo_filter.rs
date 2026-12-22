//! Cross-view geometric consistency filtering for multi-view depth maps.

use super::stereo::{in_subject_mask, DepthMap, WorkView};
use moirai_parallel::{map_collect_index_with, Parallel};

/// Filter estimated depth maps by geometric consistency across calibrated stereo neighbors.
pub(super) fn filter_consistent_depths(
    views: &[WorkView],
    neighbors: &[Vec<usize>],
    raw: &[DepthMap],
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
            let dm = &raw[vi];
            let mut out_z = vec![0.0f32; w * h];
            let mut out_c = vec![0.0f32; w * h];
            let nbs = &neighbors[vi];
            if nbs.is_empty() {
                return Ok(DepthMap {
                    width: w,
                    height: h,
                    depth_z: out_z,
                    conf: out_c,
                });
            }
            let min_agree = 2.min(nbs.len());
            let r_t = view.r.transpose();

            for y in 0..h {
                let py = y as f64 + 0.5;
                for x in 0..w {
                    let idx = y * w + x;
                    let zi = dm.depth_z[idx] as f64;
                    if zi <= 0.0 {
                        continue;
                    }
                    let px = x as f64 + 0.5;
                    let Some(ray_i) = view.intr.unproject_ray_cam([px, py]) else {
                        continue;
                    };
                    let x_w = view.center + (r_t * ray_i) * zi;
                    let tol_mm = (0.025 * zi).max(4.0);
                    let mut agree = 0usize;

                    for &ni in nbs {
                        let nb = &views[ni];
                        let n_dm = &raw[ni];
                        let p_nb = nb.r * x_w + nb.t;
                        let Some(uv_nb) = nb.intr.project(p_nb) else {
                            continue;
                        };
                        if !in_subject_mask(uv_nb[0], uv_nb[1], nb.width as f64, nb.height as f64) {
                            continue;
                        }
                        let nx_c = (uv_nb[0] - 0.5).round() as isize;
                        let ny_c = (uv_nb[1] - 0.5).round() as isize;
                        let mut best_match = None::<f64>;
                        for dy in -1isize..=1 {
                            for dx in -1isize..=1 {
                                let sx = nx_c + dx;
                                let sy = ny_c + dy;
                                if sx < 0
                                    || sy < 0
                                    || sx as usize >= nb.width
                                    || sy as usize >= nb.height
                                {
                                    continue;
                                }
                                let zj = n_dm.depth_z[sy as usize * nb.width + sx as usize] as f64;
                                if zj <= 0.0 {
                                    continue;
                                }
                                let diff = (zj - p_nb.z).abs();
                                if best_match.is_none_or(|b| diff < b) {
                                    best_match = Some(diff);
                                    if let Some(ray_j) = nb
                                        .intr
                                        .unproject_ray_cam([sx as f64 + 0.5, sy as f64 + 0.5])
                                    {
                                        let x_j = nb.center + (nb.r.transpose() * ray_j) * zj;
                                        if (x_j - x_w).norm() <= tol_mm
                                            && let Some(reproj) =
                                                view.intr.project(view.r * x_j + view.t)
                                            && (reproj[0] - px).hypot(reproj[1] - py) <= 2.0
                                        {
                                            agree += 1;
                                            best_match = Some(-1.0);
                                        }
                                    }
                                }
                                if best_match == Some(-1.0) {
                                    break;
                                }
                            }
                            if best_match == Some(-1.0) {
                                break;
                            }
                        }
                        if agree >= min_agree {
                            break;
                        }
                    }

                    if agree >= min_agree {
                        out_z[idx] = dm.depth_z[idx];
                        out_c[idx] = dm.conf[idx];
                    }
                }
            }

            Ok(DepthMap {
                width: w,
                height: h,
                depth_z: out_z,
                conf: out_c,
            })
        });

    results.into_iter().collect()
}
