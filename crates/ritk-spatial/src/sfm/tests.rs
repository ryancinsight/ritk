use super::geometry::{
    camera_center, camera_from_center, estimate_initial_pair, so3_exp, splitmix64,
};
use super::pnp::{p3p_grunert, solve_quartic_real};
use super::*;

fn rand01(seed: u64) -> f64 {
    ((splitmix64(seed) >> 11) as f64) / ((1u64 << 53) as f64)
}

fn look_at_camera(eye: Vector3<f64>, target: Vector3<f64>) -> Camera {
    let z = (target - eye).normalize();
    let up_hint = Vector3::new(0.0, 0.0, 1.0);
    let x = z.cross(up_hint).normalize();
    let y = z.cross(x).normalize();
    let r = FixedMatrix::from_rows([x.into_array(), y.into_array(), z.into_array()]);
    camera_from_center(r, eye)
}

fn synthetic_orbit_scene(
    num_views: usize,
    arc_deg: f64,
    focal: f64,
    k1: f64,
    noise_px: f64,
    outlier_frac: f64,
) -> (Vec<Camera>, Vec<[f64; 3]>, Vec<TrackObservations>) {
    let intr = SimpleRadial {
        focal,
        k1,
        cx: 576.0,
        cy: 432.0,
    };
    let mut cams = Vec::with_capacity(num_views);
    for i in 0..num_views {
        let t = if num_views > 1 {
            i as f64 / (num_views - 1) as f64
        } else {
            0.0
        };
        let az = (-0.5 * arc_deg + t * arc_deg).to_radians();
        let el = (12.0 * (t * std::f64::consts::PI).sin() - 4.0).to_radians();
        let rad = 320.0;
        let eye = Vector3::new(
            rad * el.cos() * az.cos(),
            rad * el.cos() * az.sin(),
            rad * el.sin(),
        );
        cams.push(look_at_camera(eye, Vector3::zeros()));
    }

    let mut pts = Vec::new();
    for i in 0..160u64 {
        let x = (rand01(i * 5 + 1) - 0.5) * 140.0;
        let y = (rand01(i * 5 + 2) - 0.5) * 140.0;
        let z = (rand01(i * 5 + 3) - 0.5) * 120.0;
        pts.push([x, y, z]);
    }

    let mut tracks = Vec::with_capacity(pts.len());
    for (pi, &pt) in pts.iter().enumerate() {
        let mut tr = Vec::new();
        for (vi, cam) in cams.iter().enumerate() {
            let pc = cam.r * Vector3::from(pt) + cam.t;
            let Some(mut uv) = intr.project(pc) else {
                continue;
            };
            if uv[0] < 20.0 || uv[0] > 1132.0 || uv[1] < 20.0 || uv[1] > 844.0 {
                continue;
            }
            let s = (pi as u64) * 97 + (vi as u64) * 13 + 7;
            if rand01(s) < outlier_frac {
                uv[0] += (rand01(s + 1) - 0.5) * 60.0 + 18.0;
                uv[1] += (rand01(s + 2) - 0.5) * 60.0 - 15.0;
            } else {
                uv[0] += (rand01(s + 1) - 0.5) * 2.0 * noise_px;
                uv[1] += (rand01(s + 2) - 0.5) * 2.0 * noise_px;
            }
            tr.push((vi, uv));
        }
        tracks.push(tr);
    }
    (cams, pts, tracks)
}

#[test]
fn analytic_jacobians_match_finite_differences() {
    let intr = SimpleRadial {
        focal: 850.0,
        k1: -0.12,
        cx: 576.0,
        cy: 432.0,
    };
    let cam = look_at_camera(Vector3::new(220.0, -180.0, 90.0), Vector3::zeros());
    let x = [25.0, -18.0, 32.0];
    let Some(jac) = intr.project_jacobians(&cam, x) else {
        panic!("expected valid Jacobian");
    };
    let eps = 1e-6;
    let c0 = camera_center(&cam);

    for k in 0..3 {
        let mut xp = x;
        let mut xm = x;
        xp[k] += eps;
        xm[k] -= eps;
        let (Some(pp), Some(pm)) = (
            intr.project(cam.r * Vector3::from(xp) + cam.t),
            intr.project(cam.r * Vector3::from(xm) + cam.t),
        ) else {
            panic!("expected valid projection");
        };
        let du = (pp[0] - pm[0]) / (2.0 * eps);
        let dv = (pp[1] - pm[1]) / (2.0 * eps);
        assert!((du - jac.j_x[(0, k)]).abs() < 1e-4);
        assert!((dv - jac.j_x[(1, k)]).abs() < 1e-4);
    }

    for k in 0..3 {
        let mut dc = [0.0; 3];
        dc[k] = eps;
        let dc = Vector3::<f64>::from(dc);
        let cp = camera_from_center(cam.r, c0 + dc);
        let cm = camera_from_center(cam.r, c0 - dc);
        let (Some(pp), Some(pm)) = (
            intr.project(cp.r * Vector3::from(x) + cp.t),
            intr.project(cm.r * Vector3::from(x) + cm.t),
        ) else {
            panic!("expected valid projection");
        };
        let du = (pp[0] - pm[0]) / (2.0 * eps);
        let dv = (pp[1] - pm[1]) / (2.0 * eps);
        assert!((du - jac.j_c[(0, k)]).abs() < 1e-4);
        assert!((dv - jac.j_c[(1, k)]).abs() < 1e-4);
    }

    for k in 0..3 {
        let mut dw = [0.0; 3];
        dw[k] = eps;
        let dw = Vector3::<f64>::from(dw);
        let rp = Camera {
            r: so3_exp(dw) * cam.r,
            t: so3_exp(dw) * cam.t,
        };
        let rm = Camera {
            r: so3_exp(-dw) * cam.r,
            t: so3_exp(-dw) * cam.t,
        };
        let (Some(pp), Some(pm)) = (
            intr.project(rp.r * Vector3::from(x) + rp.t),
            intr.project(rm.r * Vector3::from(x) + rm.t),
        ) else {
            panic!("expected valid projection");
        };
        let du = (pp[0] - pm[0]) / (2.0 * eps);
        let dv = (pp[1] - pm[1]) / (2.0 * eps);
        assert!((du - jac.j_w[(0, k)]).abs() < 1e-3);
        assert!((dv - jac.j_w[(1, k)]).abs() < 1e-3);
    }

    let intr_fp = SimpleRadial {
        focal: intr.focal + eps,
        ..intr
    };
    let intr_fm = SimpleRadial {
        focal: intr.focal - eps,
        ..intr
    };
    let (Some(pfp), Some(pfm)) = (
        intr_fp.project(cam.r * Vector3::from(x) + cam.t),
        intr_fm.project(cam.r * Vector3::from(x) + cam.t),
    ) else {
        panic!("expected valid focal projection");
    };
    assert!(((pfp[0] - pfm[0]) / (2.0 * eps) - jac.j_f.x).abs() < 1e-5);
    assert!(((pfp[1] - pfm[1]) / (2.0 * eps) - jac.j_f.y).abs() < 1e-5);

    let intr_kp = SimpleRadial {
        k1: intr.k1 + eps,
        ..intr
    };
    let intr_km = SimpleRadial {
        k1: intr.k1 - eps,
        ..intr
    };
    let (Some(pkp), Some(pkm)) = (
        intr_kp.project(cam.r * Vector3::from(x) + cam.t),
        intr_km.project(cam.r * Vector3::from(x) + cam.t),
    ) else {
        panic!("expected valid k1 projection");
    };
    assert!(((pkp[0] - pkm[0]) / (2.0 * eps) - jac.j_k1.x).abs() < 1e-3);
    assert!(((pkp[1] - pkm[1]) / (2.0 * eps) - jac.j_k1.y).abs() < 1e-3);
}

#[test]
fn quartic_and_p3p_recover_exact_pose() {
    // (x - 1)(x - 2)(x + 3)(x - 4) = x^4 - 4 x^3 - 7 x^2 + 34 x - 24
    let mut roots = solve_quartic_real(1.0, -4.0, -7.0, 34.0, -24.0);
    roots.sort_by(f64::total_cmp);
    assert_eq!(roots.len(), 4);
    for (got, exp) in roots.iter().zip([-3.0, 1.0, 2.0, 4.0]) {
        assert!((got - exp).abs() < 1e-7);
    }

    let true_cam = look_at_camera(Vector3::new(120.0, -250.0, 60.0), Vector3::zeros());
    let world = [
        [-50.0, -40.0, 10.0],
        [60.0, -30.0, -20.0],
        [5.0, 55.0, 35.0],
    ];
    let bearings = [
        (true_cam.r * Vector3::from(world[0]) + true_cam.t).normalize(),
        (true_cam.r * Vector3::from(world[1]) + true_cam.t).normalize(),
        (true_cam.r * Vector3::from(world[2]) + true_cam.t).normalize(),
    ];
    let poses = p3p_grunert(world, bearings);
    let found = poses.iter().any(|c| {
        let r_err = (c.r.transpose() * true_cam.r - FixedMatrix::identity()).frobenius_norm();
        let t_err = (c.t - true_cam.t).norm();
        r_err < 1e-5 && t_err < 1e-4
    });
    assert!(
        found,
        "expected exact P3P pose among {} candidates",
        poses.len()
    );
}

#[test]
fn essential_ransac_recovers_relative_pose_with_outliers() {
    let intr = SimpleRadial {
        focal: 900.0,
        k1: 0.0,
        cx: 576.0,
        cy: 432.0,
    };
    let cam_a = Camera {
        r: FixedMatrix::identity(),
        t: Vector3::zeros(),
    };
    let cam_b = look_at_camera(
        Vector3::new(100.0, 0.0, 20.0),
        Vector3::new(0.0, 0.0, 300.0),
    );
    let mut obs_a = Vec::new();
    let mut obs_b = Vec::new();
    let mut ids = Vec::new();
    for i in 0..80u64 {
        let pt = Vector3::new(
            (rand01(i * 7 + 1) - 0.5) * 140.0,
            (rand01(i * 7 + 2) - 0.5) * 120.0,
            260.0 + rand01(i * 7 + 3) * 120.0,
        );
        let (Some(ua), Some(mut ub)) = (
            intr.project(cam_a.r * pt + cam_a.t),
            intr.project(cam_b.r * pt + cam_b.t),
        ) else {
            continue;
        };
        if i < 12 {
            ub[0] += 80.0;
            ub[1] -= 55.0;
        }
        obs_a.push(ua);
        obs_b.push(ub);
        ids.push(i as usize);
    }

    let Some(init) = estimate_initial_pair(&obs_a, &obs_b, &ids, intr) else {
        panic!("expected valid essential matrix init");
    };
    assert!(init.inliers.len() >= 55);
    assert!(init.median_parallax_deg >= 5.0);
    let r_err = (init.cam_b.r.transpose() * cam_b.r - FixedMatrix::identity()).frobenius_norm();
    assert!(r_err < 0.05);
}

#[test]
fn solves_open_arc_orbit_with_noise_outliers_and_radial_distortion() {
    let (_cams, _pts, tracks) = synthetic_orbit_scene(12, 110.0, 900.0, -0.08, 0.35, 0.05);
    let Some(sol) = solve(&tracks, 12, [576.0, 432.0], 860.0, &|| false, &|_| {}).ok() else {
        panic!("expected open-arc SfM solution");
    };
    let n_cams = sol.cameras.iter().filter(|c| c.is_some()).count();
    let n_pts = sol.points.iter().filter(|p| p.is_some()).count();
    assert!(n_cams >= 10, "expected >=10 cameras, got {n_cams}");
    assert!(n_pts >= 90, "expected >=90 points, got {n_pts}");
    assert!(sol.median_px < 1.5, "median_px={}", sol.median_px);
    assert!((sol.focal - 900.0).abs() < 80.0, "focal={}", sol.focal);
    assert!((sol.k1 - (-0.08)).abs() < 0.12, "k1={}", sol.k1);
}

#[test]
fn rejects_invalid_inputs_and_respects_cancellation() {
    let empty: Vec<Vec<(usize, [f64; 2])>> = Vec::new();
    assert!(solve(&empty, 4, [576.0, 432.0], 900.0, &|| false, &|_| {}).is_err());
    assert!(solve(&empty, 1, [576.0, 432.0], 900.0, &|| false, &|_| {}).is_err());
    assert!(solve(&empty, 4, [576.0, 432.0], 0.0, &|| false, &|_| {}).is_err());
    let tracks = vec![vec![(0, [100.0, 100.0]), (1, [120.0, 100.0])]; 20];
    assert!(solve(&tracks, 4, [576.0, 432.0], 900.0, &|| true, &|_| {}).is_err());
}

#[test]
fn deterministic_across_repeated_runs() {
    let (_cams, _pts, tracks) = synthetic_orbit_scene(8, 70.0, 900.0, -0.05, 0.25, 0.0);
    let (Ok(a), Ok(b)) = (
        solve(&tracks, 8, [576.0, 432.0], 900.0, &|| false, &|_| {}),
        solve(&tracks, 8, [576.0, 432.0], 900.0, &|| false, &|_| {}),
    ) else {
        panic!("expected deterministic SfM solutions");
    };
    assert_eq!(a.focal.to_bits(), b.focal.to_bits());
    assert_eq!(a.k1.to_bits(), b.k1.to_bits());
    assert_eq!(a.median_px.to_bits(), b.median_px.to_bits());
    for (ca, cb) in a.cameras.iter().zip(b.cameras.iter()) {
        assert_eq!(ca.is_some(), cb.is_some());
        if let (Some(x), Some(y)) = (ca, cb) {
            assert_eq!(x.t, y.t);
            assert_eq!(x.r, y.r);
        }
    }
}
