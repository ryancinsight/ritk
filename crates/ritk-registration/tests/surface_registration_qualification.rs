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

#[test]
fn rejects_exact_rotational_symmetry() {
    // C3 symmetry: non-coplanar sets generated by an independent analytic
    // 120-degree rotation; excludes the special pi branch in SO(3).
    let seeds = [
        [12.0, 3.0, -16.0],
        [24.0, -4.0, 11.0],
        [8.0, 13.0, 18.0],
        [17.0, -20.0, -5.0],
        [32.0, 2.0, 4.0],
    ];
    let reference: Vec<_> = (0..3)
        .flat_map(|k| {
            let rotation = OraclePose {
                axis: [0.0, 0.0, 1.0],
                angle_deg: 120.0 * f64::from(k),
                translation: [0.0; 3],
            };
            seeds.map(|p| rotation.forward(p))
        })
        .collect();
    let scan = make_scan(&reference, POSE, false);
    let result = register_surface_samples(&scan, &reference, CONFIRMED, CONFIRMED, &config());
    assert!(
        matches!(result, Err(SurfaceRegistrationError::Ambiguous)),
        "{result:?}"
    );
}

#[test]
fn rejects_repeated_partial_patch_ambiguity() {
    let patch = &REFERENCE[7..17];
    let mut reference = patch.to_vec();
    reference.extend(
        patch
            .iter()
            .map(|p| [p[0] + 120.0, p[1] - 31.0, p[2] + 14.0]),
    );
    let scan = make_scan(patch, SECOND_POSE, false);
    let cfg = SurfaceRegistrationConfig {
        min_reference_overlap: 0.45,
        ..config()
    };
    let result = register_surface_samples(&scan, &reference, CONFIRMED, CONFIRMED, &cfg);
    assert!(
        matches!(result, Err(SurfaceRegistrationError::Ambiguous)),
        "{result:?}"
    );
}

#[test]
fn rejects_unconfirmed_and_inconsistent_metric_scale() {
    let scan = make_scan(&REFERENCE, POSE, false);
    for (scan_scale, reference_scale) in [
        (SurfaceScale::Unconfirmed, CONFIRMED),
        (CONFIRMED, SurfaceScale::Unconfirmed),
    ] {
        let result =
            register_surface_samples(&scan, &REFERENCE, scan_scale, reference_scale, &config());
        assert!(
            matches!(result, Err(SurfaceRegistrationError::UnconfirmedScale)),
            "{result:?}"
        );
    }
    for (scan_scale, reference_scale) in [
        (SurfaceScale::KnownMismatch, CONFIRMED),
        (CONFIRMED, SurfaceScale::KnownMismatch),
    ] {
        let result =
            register_surface_samples(&scan, &REFERENCE, scan_scale, reference_scale, &config());
        assert!(
            matches!(result, Err(SurfaceRegistrationError::ScaleMismatch)),
            "{result:?}"
        );
    }

    // A falsely confirmed 25% scale discrepancy must not be absorbed as a
    // rigid pose. Geometry alone need not diagnose why the match failed.
    let scaled: Vec<_> = scan.iter().map(|p| p.map(|v| 1.25 * v)).collect();
    let result = register_surface_samples(&scaled, &REFERENCE, CONFIRMED, CONFIRMED, &config());
    assert!(
        matches!(
            result,
            Err(SurfaceRegistrationError::InsufficientOverlap
                | SurfaceRegistrationError::ScaleMismatch)
        ),
        "{result:?}"
    );
}

#[test]
fn rejects_reflected_and_degenerate_geometry() {
    let scan = make_scan(&REFERENCE, POSE, false);
    let reflected: Vec<_> = scan.iter().map(|p| [-p[0], p[1], p[2]]).collect();
    let result = register_surface_samples(&reflected, &REFERENCE, CONFIRMED, CONFIRMED, &config());
    assert!(
        matches!(result, Err(SurfaceRegistrationError::InsufficientOverlap)),
        "{result:?}"
    );

    let line: Vec<_> = (0..12).map(|i| [f64::from(i), 0.0, 0.0]).collect();
    let line_scan = make_scan(&line, POSE, false);
    let result = register_surface_samples(&line_scan, &line, CONFIRMED, CONFIRMED, &config());
    assert!(
        matches!(
            result,
            Err(SurfaceRegistrationError::InvalidInput
                | SurfaceRegistrationError::Ambiguous
                | SurfaceRegistrationError::InsufficientOverlap)
        ),
        "{result:?}"
    );
}

#[test]
fn rejects_insufficient_overlap_and_incomplete_hypothesis_search() {
    let cfg = config();
    let mut scan = make_scan(&REFERENCE[14..], POSE, false);
    scan.extend((0..10).map(|i| {
        let x = f64::from(i);
        [200.0 + 4.0 * x, -400.0 + x * x * 2.0, 370.0 - x * 11.0]
    }));
    let result = register_surface_samples(&scan, &REFERENCE, CONFIRMED, CONFIRMED, &cfg);
    assert!(
        matches!(result, Err(SurfaceRegistrationError::InsufficientOverlap)),
        "{result:?}"
    );

    let scan = make_scan(&REFERENCE, POSE, false);
    let bounded = SurfaceRegistrationConfig {
        max_hypotheses: 1,
        ..cfg
    };
    let result = register_surface_samples(&scan, &REFERENCE, CONFIRMED, CONFIRMED, &bounded);
    assert!(
        matches!(result, Err(SurfaceRegistrationError::SearchExhausted)),
        "{result:?}"
    );
}

#[test]
fn absolute_half_turn_and_duplicate_samples() {
    // The existing symmetric LTS log-mean rejects the principal-log branch
    // at pi; the shared direct rigid estimator must still recover a unique
    // absolute half turn. Duplicated acquisition samples are not independent
    // evidence and cannot inflate overlap or support.
    let pose = OraclePose {
        axis: [1.0, 3.0, -2.0],
        angle_deg: 180.0,
        translation: [16.0, -23.0, 35.0],
    };
    let mut scan = make_scan(&REFERENCE, pose, false);
    scan.extend_from_within(0..3);
    let mut reference = REFERENCE.to_vec();
    reference.extend_from_within(7..11);
    let result = fit(&scan, &reference, &config());
    assert_pose(
        "half_turn_duplicates",
        &result,
        pose,
        false,
        1.0e-6,
        1.0e-5,
        1.0e-6,
    );
    assert_eq!(result.inlier_count, REFERENCE.len());
    assert!((result.scan_overlap - 1.0).abs() < 1.0e-12);
    assert!((result.reference_overlap - 1.0).abs() < 1.0e-12);
}

#[test]
fn invalid_numerical_input_cannot_produce_pose() {
    let mut scan = make_scan(&REFERENCE, POSE, false);
    scan[0][1] = f64::NAN;
    let result = register_surface_samples(&scan, &REFERENCE, CONFIRMED, CONFIRMED, &config());
    assert!(
        matches!(result, Err(SurfaceRegistrationError::InvalidInput)),
        "{result:?}"
    );

    let scan = make_scan(&REFERENCE, POSE, false);
    let invalid = SurfaceRegistrationConfig {
        match_radius_mm: 0.0,
        ..config()
    };
    let result = register_surface_samples(&scan, &REFERENCE, CONFIRMED, CONFIRMED, &invalid);
    assert!(
        matches!(result, Err(SurfaceRegistrationError::InvalidInput)),
        "{result:?}"
    );

    // Three distinct points can seed a fit but cannot independently confirm
    // it; duplicating those three does not satisfy the admission threshold.
    let tiny = vec![scan[0], scan[1], scan[2], scan[0], scan[1], scan[2]];
    let result = register_surface_samples(&tiny, &REFERENCE, CONFIRMED, CONFIRMED, &config());
    assert!(
        matches!(result, Err(SurfaceRegistrationError::InsufficientOverlap)),
        "{result:?}"
    );
}

#[test]
fn near_ambiguity_cannot_be_hidden_by_one_more_match() {
    // Two congruent partial views, with one additional sample on the first
    // motif. The strict overlap-ranking policy distinguishes them; allowing
    // a one-match support deficit must surface the competing pose.
    let patch = &REFERENCE[7..18];
    let mut reference = patch.to_vec();
    reference.extend(
        patch[..10]
            .iter()
            .map(|p| [p[0] + 120.0, p[1] - 31.0, p[2] + 14.0]),
    );
    let scan = make_scan(patch, SECOND_POSE, false);
    let strict = SurfaceRegistrationConfig {
        min_reference_overlap: 0.45,
        ..config()
    };
    let result = fit(&scan, &reference, &strict);
    assert_pose(
        "near_ambiguity_strict",
        &result,
        SECOND_POSE,
        false,
        1.0e-6,
        1.0e-5,
        1.0e-6,
    );
    assert_eq!(result.inlier_count, 11);

    let conservative = SurfaceRegistrationConfig {
        ambiguity_overlap_count: 1,
        ..strict
    };
    let result = register_surface_samples(&scan, &reference, CONFIRMED, CONFIRMED, &conservative);
    assert!(
        matches!(result, Err(SurfaceRegistrationError::Ambiguous)),
        "{result:?}"
    );
}

#[test]
fn independently_staggered_samples_of_physical_facets() {
    // A scalene tetrahedral phantom: independently generated sample positions
    // on its physical facets, not transformed copies of point coordinates.
    // The scan omits one entire facet and uses small independent barycentric
    // offsets on the other three. This qualifies nearby, sparse acquisition
    // patterns, not arbitrary mesh tessellation or continuous distances.
    let vertices = [
        [-42.0, -22.0, -18.0],
        [49.0, -12.0, -8.0],
        [-21.0, 38.0, -4.0],
        [-5.0, 5.0, 57.0],
    ];
    let faces = [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]];
    let positions = [[0.13, 0.24], [0.59, 0.16], [0.24, 0.61], [0.32, 0.31]];
    let point_on_face = |face: [usize; 3], u: f64, v: f64| -> Point {
        std::array::from_fn(|i| {
            (1.0 - u - v) * vertices[face[0]][i]
                + u * vertices[face[1]][i]
                + v * vertices[face[2]][i]
        })
    };
    let mut reference = Vec::new();
    let mut scan = Vec::new();
    for (face_number, face) in faces.into_iter().enumerate() {
        for (index, [u, v]) in positions.into_iter().enumerate() {
            reference.push(point_on_face(face, u, v));
            if face_number != 0 {
                let phase = (face_number * 11 + index * 7 + 1) as f64;
                let p = point_on_face(face, u + 0.0007 * phase.sin(), v + 0.0006 * phase.cos());
                scan.push(SECOND_POSE.inverse(p));
            }
        }
    }
    scan.reverse();
    scan.rotate_left(7);
    reference.rotate_left(5);
    let result = fit(&scan, &reference, &config());
    assert_pose(
        "staggered_facets_partial",
        &result,
        SECOND_POSE,
        false,
        0.2,
        0.25,
        0.35,
    );
    assert_eq!(result.inlier_count, 12);
    assert!((result.scan_overlap - 1.0).abs() < 1.0e-12);
    assert!((result.reference_overlap - 0.75).abs() < 1.0e-12);
    assert!(result.inlier_rms_mm <= 0.12);
}
