//! Independent offline pose oracle for RITK #1646, with no patient data.
//!
//! The fixture is a finite set of irregular physical surface samples of a
//! synthetic rigid fixture. It is deliberately not a dense head mesh. No
//! correspondence labels, pose, orientation cue or held-out landmarks enter
//! the registration API. Perturbations model small sample-position changes.

use ritk_registration::classical::surface_registration::{
    register_surface_samples, SurfaceRegistration, SurfaceRegistrationConfig,
    SurfaceRegistrationError, SurfaceScale,
};
use ritk_registration::AffineTransform;

type Point = [f64; 3];

const CONFIRMED: SurfaceScale = SurfaceScale::ConfirmedMillimetres;

// Irregular samples distributed across different faces/features of a fixture.
// In the partial-view experiment the far (negative-x) region is not observed.
const REFERENCE: [Point; 20] = [
    [-39.0, -12.0, 4.0],
    [-37.0, 15.0, 19.0],
    [-35.0, 2.0, -13.0],
    [-31.0, 30.0, -4.0],
    [-25.0, -26.0, 21.0],
    [-21.0, -5.0, 30.0],
    [-15.0, 20.0, 32.0],
    [-8.0, -30.0, -17.0],
    [-3.0, 7.0, -28.0],
    [1.0, 35.0, 9.0],
    [7.0, -35.0, 15.0],
    [12.0, -17.0, -24.0],
    [13.0, 21.0, 34.0],
    [17.0, 5.0, 38.0],
    [23.0, 27.0, -9.0],
    [28.0, -4.0, -29.0],
    [30.0, -25.0, 5.0],
    [36.0, 11.0, 19.0],
    [41.0, -10.0, 4.0],
    [43.0, 16.0, -15.0],
];

// These coordinates are not present in either input cloud, even in complete
// acquisition, and are not used for sample selection or acceptance.
const HELD_OUT: [Point; 6] = [
    [0.0, 0.0, 0.0],
    [3.0, -7.0, 6.0],
    [-37.0, 2.0, 12.0],
    [30.0, 20.0, -5.0],
    [5.0, 0.0, 45.0],
    [47.0, -20.0, -12.0],
];

#[derive(Clone, Copy)]
struct OraclePose {
    axis: Point,
    angle_deg: f64,
    translation: Point,
}

impl OraclePose {
    // Rodrigues' formula, with no RITK, Gaia or Kabsch fitting routines.
    fn rotate(self, p: Point, inverse: bool) -> Point {
        let axis_norm = norm(self.axis);
        let u = self.axis.map(|x| x / axis_norm);
        let a = if inverse {
            -self.angle_deg
        } else {
            self.angle_deg
        };
        let (s, c) = a.to_radians().sin_cos();
        let cross = [
            u[1] * p[2] - u[2] * p[1],
            u[2] * p[0] - u[0] * p[2],
            u[0] * p[1] - u[1] * p[0],
        ];
        let dot = u.into_iter().zip(p).map(|(x, y)| x * y).sum::<f64>();
        std::array::from_fn(|i| c * p[i] + s * cross[i] + (1.0 - c) * dot * u[i])
    }

    fn forward(self, p: Point) -> Point {
        let r = self.rotate(p, false);
        std::array::from_fn(|i| r[i] + self.translation[i])
    }

    fn inverse(self, p: Point) -> Point {
        self.rotate(std::array::from_fn(|i| p[i] - self.translation[i]), true)
    }
}

const POSE: OraclePose = OraclePose {
    axis: [2.0, -3.0, 1.0],
    angle_deg: 71.0,
    translation: [32.0, -51.0, 19.0],
};

const SECOND_POSE: OraclePose = OraclePose {
    axis: [-1.0, 2.0, 4.0],
    angle_deg: -127.0,
    translation: [-34.0, 25.0, -17.0],
};

fn config() -> SurfaceRegistrationConfig {
    SurfaceRegistrationConfig {
        match_radius_mm: 0.35,
        min_scan_overlap: 0.70,
        min_reference_overlap: 0.55,
        max_rms_mm: 0.12,
        ambiguity_translation_mm: 0.5,
        ambiguity_rotation_deg: 0.5,
        ambiguity_rms_mm: 0.02,
        ambiguity_overlap_count: 0,
        max_hypotheses: 50_000,
        max_refinement_iterations: 10,
    }
}

fn norm(p: Point) -> f64 {
    p.into_iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn distance(p: Point, q: Point) -> f64 {
    norm(std::array::from_fn(|i| p[i] - q[i]))
}

fn apply(t: &AffineTransform, p: Point) -> Point {
    let m = t.as_array();
    std::array::from_fn(|i| {
        m[4 * i] * p[0] + m[4 * i + 1] * p[1] + m[4 * i + 2] * p[2] + m[4 * i + 3]
    })
}

// Compute the geodesic on SO(3) using atan2 of skew magnitude and trace,
// avoiding acos cancellation at zero. Extract oracle columns by applying
// independent Rodrigues rotation to the Cartesian basis.
fn rotation_error_deg(t: &AffineTransform, pose: OraclePose, inverse: bool) -> f64 {
    let expected_columns = [
        pose.rotate([1.0, 0.0, 0.0], inverse),
        pose.rotate([0.0, 1.0, 0.0], inverse),
        pose.rotate([0.0, 0.0, 1.0], inverse),
    ];
    let m = t.as_array();
    let relative: [[f64; 3]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|j| (0..3).map(|k| expected_columns[i][k] * m[4 * k + j]).sum())
    });
    let skew = [
        relative[2][1] - relative[1][2],
        relative[0][2] - relative[2][0],
        relative[1][0] - relative[0][1],
    ];
    let trace = relative[0][0] + relative[1][1] + relative[2][2];
    (0.5 * norm(skew)).atan2(0.5 * (trace - 1.0)).to_degrees()
}

#[expect(clippy::print_stdout, reason = "emit synthetic held-out pose evidence")]
fn assert_pose(
    name: &str,
    result: &SurfaceRegistration,
    pose: OraclePose,
    inverse: bool,
    translation_gate_mm: f64,
    rotation_gate_deg: f64,
    tre_gate_mm: f64,
) {
    let t = &result.scan_to_reference;
    let map = |p| {
        if inverse {
            pose.inverse(p)
        } else {
            pose.forward(p)
        }
    };
    let translation_error = distance(apply(t, [0.0; 3]), map([0.0; 3]));
    let rotation_error = rotation_error_deg(t, pose, inverse);
    let errors = HELD_OUT.map(|p| {
        // HELD_OUT is expressed in the reference geometry. For a forward
        // (scan -> reference) test, move each held-out landmark into the scan
        // frame with the oracle only, never the fitted pose.
        let input = if inverse { p } else { pose.inverse(p) };
        distance(apply(t, input), map(input))
    });
    let tre_max = errors.into_iter().fold(0.0, f64::max);
    let tre_rms = (errors.into_iter().map(|e| e * e).sum::<f64>() / errors.len() as f64).sqrt();
    println!(
        "{name}: translation_error_mm={translation_error:.9} rotation_error_deg={rotation_error:.9} \
         held_out_max_tre_mm={tre_max:.9} held_out_rms_tre_mm={tre_rms:.9} \
         fit_rms_mm={:.9} scan_overlap={:.6} reference_overlap={:.6} inliers={} hypotheses={}",
        result.inlier_rms_mm,
        result.scan_overlap,
        result.reference_overlap,
        result.inlier_count,
        result.evaluated_hypotheses,
    );
    assert!(
        translation_error <= translation_gate_mm,
        "{name}: translation error"
    );
    assert!(
        rotation_error <= rotation_gate_deg,
        "{name}: rotation error"
    );
    assert!(tre_max <= tre_gate_mm, "{name}: held-out target error");
    assert_eq!(&t.as_array()[12..], &[0.0, 0.0, 0.0, 1.0]);
    // Full proper rigid pose, not merely a low residual, scale fit, or cue.
    let m = t.as_array();
    for i in 0..3 {
        for j in 0..3 {
            let dot = (0..3).map(|k| m[4 * k + i] * m[4 * k + j]).sum::<f64>();
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!((dot - expected).abs() <= 1.0e-8, "{name}: not orthonormal");
        }
    }
    let det = m[0] * (m[5] * m[10] - m[6] * m[9]) - m[1] * (m[4] * m[10] - m[6] * m[8])
        + m[2] * (m[4] * m[9] - m[5] * m[8]);
    assert!((det - 1.0).abs() <= 1.0e-8, "{name}: not a proper rotation");
}

fn make_scan(points: &[Point], pose: OraclePose, perturb: bool) -> Vec<Point> {
    let mut scan: Vec<_> = points
        .iter()
        .enumerate()
        .map(|(index, p)| {
            let mut q = pose.inverse(*p);
            if perturb {
                for (axis, coordinate) in q.iter_mut().enumerate() {
                    // Nonzero deterministic component perturbations bounded
                    // by 0.05 mm, independent of the fit.
                    *coordinate += 0.05 * ((index * 7 + axis * 5 + 1) as f64).sin();
                }
            }
            q
        })
        .collect();
    scan.rotate_left(3);
    scan.reverse();
    scan
}

fn fit(
    scan: &[Point],
    reference: &[Point],
    cfg: &SurfaceRegistrationConfig,
) -> SurfaceRegistration {
    register_surface_samples(scan, reference, CONFIRMED, CONFIRMED, cfg)
        .expect("unique synthetic rigid pose")
}

#[test]
fn unordered_complete_pose_and_reversed_frames() {
    let cfg = config();
    let scan = make_scan(&REFERENCE, POSE, false);
    let direct = fit(&scan, &REFERENCE, &cfg);
    assert_pose(
        "complete_forward",
        &direct,
        POSE,
        false,
        1.0e-6,
        1.0e-5,
        1.0e-6,
    );
    assert_eq!(direct.inlier_count, REFERENCE.len());
    assert!((direct.scan_overlap - 1.0).abs() < 1.0e-12);
    assert!((direct.reference_overlap - 1.0).abs() < 1.0e-12);
    assert!(direct.inlier_rms_mm <= 1.0e-6);

    let reverse = fit(&REFERENCE, &scan, &cfg);
    assert_pose(
        "complete_reverse",
        &reverse,
        POSE,
        true,
        1.0e-6,
        1.0e-5,
        1.0e-6,
    );
    for p in HELD_OUT {
        assert!(
            distance(
                apply(
                    &direct.scan_to_reference,
                    apply(&reverse.scan_to_reference, p)
                ),
                p,
            ) < 2.0e-6
        );
    }
}

#[test]
fn unordered_partial_noisy_scan_clutter_and_permutation() {
    let cfg = config();
    // Omit the seven back-region samples; introduce three clutter samples
    // with no match in the intact fixture (81.25% observed-scan support,
    // 65% reference coverage at the true pose).
    let mut scan = make_scan(&REFERENCE[7..], SECOND_POSE, true);
    scan.extend([
        [170.0, 100.0, -200.0],
        [-110.0, -150.0, 210.0],
        [230.0, 130.0, 50.0],
    ]);
    scan.rotate_left(7);
    let result = fit(&scan, &REFERENCE, &cfg);
    assert_pose(
        "partial_noisy_clutter",
        &result,
        SECOND_POSE,
        false,
        0.2,
        0.25,
        0.35,
    );
    assert_eq!(result.inlier_count, 13);
    assert!((result.scan_overlap - 13.0 / 16.0).abs() < 1.0e-12);
    assert!((result.reference_overlap - 13.0 / 20.0).abs() < 1.0e-12);
    assert!(result.inlier_rms_mm <= 0.12);

    scan.reverse();
    let mut reference = REFERENCE;
    reference.rotate_left(9);
    reference.reverse();
    let reordered = fit(&scan, &reference, &cfg);
    assert_pose(
        "partial_permuted",
        &reordered,
        SECOND_POSE,
        false,
        0.2,
        0.25,
        0.35,
    );
    for p in HELD_OUT {
        let p_scan = SECOND_POSE.inverse(p);
        assert!(
            distance(
                apply(&result.scan_to_reference, p_scan),
                apply(&reordered.scan_to_reference, p_scan),
            ) < 1.0e-6
        );
    }
    assert_eq!(reordered.inlier_count, result.inlier_count);
}
