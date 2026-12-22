use super::*;
use std::f64::consts::PI;

fn make_ray(origin: [f64; 3], target: [f64; 3], scale: f64) -> ([f64; 3], [f64; 3]) {
    (origin, vec_scale(vec_sub(target, origin), scale))
}

#[test]
fn exact_intersection_with_unnormalized_directions_and_physical_scale() {
    let target = [12.5, -34.0, 210.0];
    let rays = [
        make_ray([-120.0, -34.0, 50.0], target, 3.7),
        make_ray([140.0, -34.0, 40.0], target, 0.015),
        make_ray([12.5, 95.0, 60.0], target, 12.0),
        make_ray([12.5, -180.0, 80.0], target, 0.25),
    ];

    let Some((pt, inliers)) = intersect_rays(&rays, 5.0, 1e-6) else {
        panic!("expected exact intersection");
    };
    assert_eq!(inliers, vec![0, 1, 2, 3]);
    assert!(norm(vec_sub(pt, target)) < 1e-9);

    for unit_scale in [1e-3, 1e3] {
        let scaled_target = vec_scale(target, unit_scale);
        let scaled_rays: Vec<_> = rays
            .iter()
            .map(|&(o, d)| (vec_scale(o, unit_scale), d))
            .collect();
        let Some((spt, sinliers)) = intersect_rays(&scaled_rays, 5.0, 1e-6 * unit_scale) else {
            panic!("expected scaled intersection for unit_scale={unit_scale}");
        };
        assert_eq!(sinliers, vec![0, 1, 2, 3]);
        assert!(norm(vec_sub(spt, scaled_target)) < 1e-9 * unit_scale);
    }
}

#[test]
fn rejects_parallel_and_antiparallel_rays() {
    let parallel = [
        ([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
        ([10.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
        ([20.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
    ];
    assert!(intersect_rays(&parallel, 5.0, 1.0).is_none());

    let one_deg = 1.0f64.to_radians();
    let target = [0.0, 0.0, 100.0];
    let narrow = [
        make_ray([0.0, 0.0, 0.0], target, 1.0),
        make_ray([100.0 * one_deg.tan(), 0.0, 0.0], target, 1.0),
        make_ray([-100.0 * one_deg.tan(), 0.0, 0.0], target, 1.0),
    ];
    assert!(intersect_rays(&narrow, 5.0, 1.0).is_none());

    let antiparallel = [
        ([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
        ([100.0, 0.0, 0.0], [-1.0, 0.0, 0.0]),
    ];
    assert!(intersect_rays(&antiparallel, 5.0, 1.0).is_none());
}

#[test]
fn rejects_points_behind_rays() {
    let target = [0.0, 0.0, 50.0];
    let all_behind = [
        make_ray([40.0, 0.0, 0.0], target, -1.0),
        make_ray([-40.0, 0.0, 0.0], target, -1.0),
        make_ray([0.0, 40.0, 0.0], target, -1.0),
    ];
    assert!(intersect_rays(&all_behind, 5.0, 1.0).is_none());

    let three_forward_two_behind = [
        make_ray([40.0, 0.0, 0.0], target, 1.0),
        make_ray([-40.0, 0.0, 0.0], target, 1.0),
        make_ray([0.0, 40.0, 0.0], target, 1.0),
        make_ray([0.0, -40.0, 0.0], target, -1.0),
        make_ray([30.0, 30.0, 0.0], target, -1.0),
    ];
    let Some((pt, inliers)) = intersect_rays(&three_forward_two_behind, 5.0, 1.0) else {
        panic!("expected 3 forward rays to satisfy 60% support");
    };
    assert_eq!(inliers, vec![0, 1, 2]);
    assert!(norm(vec_sub(pt, target)) < 1e-9);

    let two_forward_three_behind = [
        make_ray([40.0, 0.0, 0.0], target, 1.0),
        make_ray([-40.0, 0.0, 0.0], target, 1.0),
        make_ray([0.0, 40.0, 0.0], target, -1.0),
        make_ray([0.0, -40.0, 0.0], target, -1.0),
        make_ray([30.0, 30.0, 0.0], target, -1.0),
    ];
    assert!(intersect_rays(&two_forward_three_behind, 5.0, 1.0).is_none());
}

#[test]
fn rejects_missing_nonfinite_and_degenerate_inputs() {
    let target = [0.0, 0.0, 100.0];
    let r0 = make_ray([50.0, 0.0, 0.0], target, 1.0);
    let r1 = make_ray([-50.0, 0.0, 0.0], target, 1.0);

    assert!(intersect_rays(&[], 5.0, 1.0).is_none());
    assert!(intersect_rays(&[r0], 5.0, 1.0).is_none());
    assert!(intersect_rays(&[r0, r1], 0.0, 1.0).is_none());
    assert!(intersect_rays(&[r0, r1], -5.0, 1.0).is_none());
    assert!(intersect_rays(&[r0, r1], 180.0, 1.0).is_none());
    assert!(intersect_rays(&[r0, r1], f64::NAN, 1.0).is_none());
    assert!(intersect_rays(&[r0, r1], 5.0, -0.1).is_none());
    assert!(intersect_rays(&[r0, r1], 5.0, f64::INFINITY).is_none());

    assert!(intersect_rays(&[r0, r1, ([f64::NAN, 0.0, 0.0], [0.0, 0.0, 1.0])], 5.0, 1.0).is_none());
    assert!(intersect_rays(
        &[r0, r1, ([0.0, 0.0, 0.0], [f64::INFINITY, 0.0, 1.0])],
        5.0,
        1.0
    )
    .is_none());
    assert!(intersect_rays(&[r0, r1, ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])], 5.0, 1.0).is_none());
}

#[test]
fn recovers_point_with_outliers_and_enforces_support_gates() {
    let target = [5.0, -10.0, 120.0];

    // 2 exact rays succeed when n == 2.
    let pair = [
        make_ray([-60.0, -10.0, 0.0], target, 1.0),
        make_ray([70.0, -10.0, 0.0], target, 1.0),
    ];
    let Some((pt_pair, inliers_pair)) = intersect_rays(&pair, 5.0, 0.5) else {
        panic!("expected 2-ray exact intersection");
    };
    assert_eq!(inliers_pair, vec![0, 1]);
    assert!(norm(vec_sub(pt_pair, target)) < 1e-9);

    // 3 rays with 1 outlier fails the >= 3 inlier requirement for n >= 3.
    let three_with_outlier = [pair[0], pair[1], ([0.0, 100.0, 0.0], [0.0, 1.0, 0.2])];
    assert!(intersect_rays(&three_with_outlier, 5.0, 0.5).is_none());

    // 5 rays: 3 good + 2 gross outliers = exact 60% support.
    let five_ok = [
        pair[0],
        pair[1],
        make_ray([5.0, 75.0, 10.0], target, 1.0),
        ([200.0, 200.0, 0.0], [0.3, -0.2, 1.0]),
        ([-200.0, -150.0, 0.0], [-0.4, 0.5, 1.0]),
    ];
    let Some((pt5, inliers5)) = intersect_rays(&five_ok, 5.0, 0.5) else {
        panic!("expected 3/5 consensus");
    };
    assert_eq!(inliers5, vec![0, 1, 2]);
    assert!(norm(vec_sub(pt5, target)) < 1e-9);

    // 5 rays: 2 good + 3 gross outliers = 40% support -> rejected.
    let five_fail = [
        pair[0],
        pair[1],
        ([200.0, 200.0, 0.0], [0.3, -0.2, 1.0]),
        ([-200.0, -150.0, 0.0], [-0.4, 0.5, 1.0]),
        ([0.0, 300.0, -20.0], [0.2, 0.8, 1.0]),
    ];
    assert!(intersect_rays(&five_fail, 5.0, 0.5).is_none());

    // 3 near-parallel rays meet at target while 2 wide-angle rays are outliers:
    // inliers themselves lack adequate baseline, so must be rejected.
    let narrow_inliers = [
        make_ray([-1.0, -10.0, 0.0], target, 1.0),
        make_ray([5.0, -10.0, 0.0], target, 1.0),
        make_ray([11.0, -10.0, 0.0], target, 1.0),
        ([180.0, 0.0, 0.0], [0.1, 0.9, 0.3]),
        ([-180.0, 0.0, 0.0], [-0.1, -0.9, 0.3]),
    ];
    assert!(intersect_rays(&narrow_inliers, 10.0, 0.5).is_none());
}

#[test]
fn accepts_wide_orbit_angle_over_90_degrees() {
    let target = [0.0, 0.0, 0.0];
    let rays: Vec<_> = (0..3)
        .map(|k| {
            let ang = k as f64 * (2.0 * PI / 3.0);
            make_ray([200.0 * ang.cos(), 200.0 * ang.sin(), 0.0], target, 1.0)
        })
        .collect();
    let Some((pt, inliers)) = intersect_rays(&rays, 10.0, 0.5) else {
        panic!("expected 120-degree orbit intersection");
    };
    assert_eq!(inliers, vec![0, 1, 2]);
    assert!(norm(vec_sub(pt, target)) < 1e-9);
}

#[test]
fn large_input_is_bounded_and_deterministic() {
    let target = [18.0, -22.0, 160.0];
    let mut rays = Vec::with_capacity(1500);
    let mut expected_inliers = Vec::with_capacity(1000);

    for i in 0..1000usize {
        let ang = (i as f64) * (2.0 * PI / 1000.0);
        let z = -20.0 + ((i % 25) as f64) * 3.0;
        let origin = [
            target[0] + 150.0 * ang.cos(),
            target[1] + 150.0 * ang.sin(),
            z,
        ];
        // Small deterministic sub-millimeter target perturbation.
        let perturbed = [
            target[0] + 0.05 * (i as f64 * 1.7).sin(),
            target[1] + 0.05 * (i as f64 * 2.3).cos(),
            target[2] + 0.05 * (i as f64 * 1.1).sin(),
        ];
        rays.push(make_ray(origin, perturbed, 1.0));
        expected_inliers.push(i);
    }
    for i in 0..500usize {
        let ang = (i as f64) * (2.0 * PI / 500.0);
        let origin = [400.0 * ang.cos(), 400.0 * ang.sin(), -100.0];
        let miss = [
            target[0] + 120.0 + 40.0 * ang.sin(),
            target[1] - 110.0 + 40.0 * ang.cos(),
            target[2] + 90.0,
        ];
        rays.push(make_ray(origin, miss, 1.0));
    }

    let Some((pt_a, inliers_a)) = intersect_rays(&rays, 8.0, 0.5) else {
        panic!("expected large consensus");
    };
    assert_eq!(inliers_a, expected_inliers);
    assert!(norm(vec_sub(pt_a, target)) < 0.2);

    let mut rotated = rays.clone();
    rotated.rotate_left(373);
    let Some((pt_b, inliers_b)) = intersect_rays(&rotated, 8.0, 0.5) else {
        panic!("expected large consensus on rotated input");
    };
    assert_eq!(inliers_b.len(), 1000);
    assert!(norm(vec_sub(pt_a, pt_b)) < 1e-9);
}
