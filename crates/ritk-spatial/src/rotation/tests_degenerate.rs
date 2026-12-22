//! Regression tests for #1464: repeated singular values.
//!
//! An equal in-plane scale (`diag(s, s, 1)`) is what an eddy-current or motion
//! fit with isotropic in-plane voxels produces. Before the fix the eigen route
//! returned `Ok` with a rank-one or arbitrary matrix for every such case whose
//! repeated singular value was the largest.

use super::*;

type Matrix = [[f64; 3]; 3];

const IDENTITY: Matrix = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

fn multiply(left: Matrix, right: Matrix) -> Matrix {
    let mut product = [[0.0; 3]; 3];
    for (row, entries) in product.iter_mut().enumerate() {
        for (column, entry) in entries.iter_mut().enumerate() {
            *entry = (0..3).map(|k| left[row][k] * right[k][column]).sum();
        }
    }
    product
}

fn transpose(matrix: Matrix) -> Matrix {
    let mut result = [[0.0; 3]; 3];
    for (row, entries) in result.iter_mut().enumerate() {
        for (column, entry) in entries.iter_mut().enumerate() {
            *entry = matrix[column][row];
        }
    }
    result
}

fn diagonal(values: [f64; 3]) -> Matrix {
    [
        [values[0], 0.0, 0.0],
        [0.0, values[1], 0.0],
        [0.0, 0.0, values[2]],
    ]
}

fn max_difference(left: Matrix, right: Matrix) -> f64 {
    (0..3)
        .flat_map(|row| (0..3).map(move |column| (left[row][column] - right[row][column]).abs()))
        .fold(0.0, f64::max)
}

/// Rodrigues rotation about the unit `axis` by `angle`.
fn rotation(axis: [f64; 3], angle: f64) -> Matrix {
    let (sin, cos) = angle.sin_cos();
    let skew = [
        [0.0, -axis[2], axis[1]],
        [axis[2], 0.0, -axis[0]],
        [-axis[1], axis[0], 0.0],
    ];
    let mut result = [[0.0; 3]; 3];
    for (row, entries) in result.iter_mut().enumerate() {
        for (column, entry) in entries.iter_mut().enumerate() {
            *entry = cos * IDENTITY[row][column]
                + sin * skew[row][column]
                + (1.0 - cos) * axis[row] * axis[column];
        }
    }
    result
}

/// Deterministic uniform samples in `[0, 1)` (64-bit LCG, Knuth MMIX).
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    fn axis(&mut self) -> [f64; 3] {
        let z = 2.0 * self.next() - 1.0;
        let azimuth = 2.0 * std::f64::consts::PI * self.next();
        let planar = (1.0 - z * z).sqrt();
        [planar * azimuth.cos(), planar * azimuth.sin(), z]
    }
}

#[test]
fn equal_in_plane_scale_extracts_to_identity() {
    // #1464: diag(2, 2, 1) returned Ok([[2,0,0],[0,0,0],[0,0,0]]).
    for values in [
        [2.0, 2.0, 1.0],
        [2.0, 1.0, 2.0],
        [1.0, 3.0, 3.0],
        [0.9, 0.9, 3.0],
    ] {
        let extracted = rotation_from_linear(diagonal(values)).expect("invertible");
        assert!(
            max_difference(extracted, IDENTITY) < 1e-14,
            "diag{values:?} must extract to I, got {extracted:?}"
        );
    }
}

#[test]
fn quarter_turn_with_equal_in_plane_scale_is_recovered() {
    // #1464: Rz(90°)·diag(2,2,1) returned Ok([[0,0,0],[2,0,0],[0,0,0]]).
    let quarter = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
    let extracted =
        rotation_from_linear(multiply(quarter, diagonal([2.0, 2.0, 1.0]))).expect("invertible");
    assert!(
        max_difference(extracted, quarter) < 1e-14,
        "got {extracted:?}"
    );
}

#[test]
fn rotation_times_spd_with_repeated_singular_values_is_recovered() {
    // A = R₀·S with S = Qᵀ diag(·) Q and s ≥ 1: singular values {s, s, 1}
    // (repeated largest, which failed 973/1000 times in #1464),
    // {1/s, 1/s, 1} (repeated smallest) and {s, s, s} (isotropic).
    let mut random = Lcg(1464);
    for trial in 0..1000 {
        let truth = rotation(random.axis(), 0.3 * random.next());
        let frame = rotation(random.axis(), 3.0 * random.next());
        let s = 1.0 + 0.05 * random.next();
        for values in [[s, s, 1.0], [1.0 / s, 1.0 / s, 1.0], [s, s, s]] {
            let stretch = multiply(multiply(transpose(frame), diagonal(values)), frame);
            let linear = multiply(truth, stretch);
            let extracted = rotation_from_linear(linear).expect("invertible, proper");
            let error = max_difference(extracted, truth);
            assert!(
                error < 1e-12,
                "trial {trial}, singular values {values:?}: |R − R₀| = {error:e}"
            );
        }
    }
}

#[test]
fn a_non_rotation_fails_the_post_condition() {
    // The old `refine` passed a singular candidate through unchanged. Both a
    // rank-one matrix and a scaled orthogonal one must now be refused.
    for candidate in [
        [[2.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        diagonal([1.0, 1.0, 1.0 + 1e-9]),
    ] {
        assert!(
            matches!(
                check_rotation(to_fixed(candidate)),
                Err(RotationExtractionError::NotARotation { .. })
            ),
            "{candidate:?} must fail the post-condition"
        );
    }
    assert_eq!(check_rotation(to_fixed(IDENTITY)), Ok(()));
}

#[test]
fn polishing_a_singular_candidate_returns_it_for_rejection() {
    let rank_one = to_fixed([[2.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]);
    let polished = polish(rank_one);
    assert!(matches!(
        check_rotation(polished),
        Err(RotationExtractionError::NotARotation { determinant, .. }) if determinant == 0.0
    ));
}

#[test]
fn ill_conditioned_and_extreme_scale_inputs_meet_the_post_condition() {
    // Every Ok result carries the post-condition; spot-check it across
    // conditioning and scale, where the rank tolerance still admits A and
    // AᵀA stays representable.
    let truth = rotation([0.0, 0.6, 0.8], 0.7);
    for values in [
        [1e6, 1e6, 1.0],
        [1.0, 1e-6, 1e-6],
        [1e-100, 1e-100, 3e-100],
        [1e100, 2e100, 2e100],
    ] {
        let extracted = rotation_from_linear(multiply(truth, diagonal(values))).expect("full rank");
        let product = multiply(transpose(extracted), extracted);
        assert!(
            max_difference(product, IDENTITY) <= ORTHONORMALITY_TOLERANCE,
            "{values:?}: RᵀR deviates from I"
        );
        assert!(
            max_difference(extracted, truth) < 1e-9,
            "{values:?}: rotation not recovered"
        );
    }
}
