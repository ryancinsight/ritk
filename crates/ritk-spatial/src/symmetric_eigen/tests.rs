//! The solver's contract is checked on the spectra that break a
//! per-eigenvalue solver: identity, `{λ, λ, μ}` with the repeated pair largest
//! or smallest, rank one, and those shapes under arbitrary rotation (ritk
//! #1464, #1465; leto#491).

use super::*;

type Matrix = [[f64; 3]; 3];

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

    /// A rotation about a random axis by up to π (Rodrigues' formula).
    fn rotation(&mut self) -> Matrix {
        let z = 2.0 * self.next() - 1.0;
        let azimuth = 2.0 * std::f64::consts::PI * self.next();
        let planar = (1.0 - z * z).sqrt();
        let axis = [planar * azimuth.cos(), planar * azimuth.sin(), z];
        let (sin, cos) = (std::f64::consts::PI * self.next()).sin_cos();
        let mut rotation = [[0.0; 3]; 3];
        for (row, entries) in rotation.iter_mut().enumerate() {
            for (column, entry) in entries.iter_mut().enumerate() {
                let kronecker = if row == column { 1.0 } else { 0.0 };
                let skew = match (row, column) {
                    (0, 1) => -axis[2],
                    (0, 2) => axis[1],
                    (1, 0) => axis[2],
                    (1, 2) => -axis[0],
                    (2, 0) => -axis[1],
                    (2, 1) => axis[0],
                    _ => 0.0,
                };
                *entry = cos * kronecker + sin * skew + (1.0 - cos) * axis[row] * axis[column];
            }
        }
        rotation
    }
}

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

/// `Q diag(values) Qᵀ`.
fn conjugate(rotation: Matrix, values: [f64; 3]) -> Matrix {
    multiply(multiply(rotation, diagonal(values)), transpose(rotation))
}

fn max_abs(matrix: Matrix) -> f64 {
    matrix
        .iter()
        .flatten()
        .fold(0.0, |largest: f64, value| largest.max(value.abs()))
}

/// Asserts the full contract: ascending values, orthonormal right-handed
/// vectors, `Mv = λv` and `V Λ Vᵀ = M`, all relative to `‖M‖`.
fn assert_contract(matrix: Matrix, tolerance: f64, context: &str) {
    let eigen = symmetric_eigen_3x3(matrix);
    let norm = max_abs(matrix).max(f64::MIN_POSITIVE);
    let [v0, v1, v2] = eigen.vectors;

    assert!(
        eigen.values[0] <= eigen.values[1] && eigen.values[1] <= eigen.values[2],
        "{context}: values not ascending: {:?}",
        eigen.values
    );

    let gram = multiply(eigen.vectors, transpose(eigen.vectors));
    let orthonormality = max_abs([
        [gram[0][0] - 1.0, gram[0][1], gram[0][2]],
        [gram[1][0], gram[1][1] - 1.0, gram[1][2]],
        [gram[2][0], gram[2][1], gram[2][2] - 1.0],
    ]);
    assert!(
        orthonormality < tolerance,
        "{context}: |VVᵀ − I| = {orthonormality:e}"
    );

    let handed = cross(v0, v1);
    let handedness = (0..3)
        .map(|i| (handed[i] - v2[i]).abs())
        .fold(0.0, f64::max);
    assert!(
        handedness < tolerance,
        "{context}: v0 × v1 ≠ v2 ({handedness:e})"
    );

    for (value, vector) in eigen.values.iter().zip(eigen.vectors) {
        let image = apply(matrix, vector);
        let residual = (0..3)
            .map(|i| (image[i] - value * vector[i]).abs())
            .fold(0.0, f64::max);
        assert!(
            residual < tolerance * norm,
            "{context}: |Mv − λv| = {residual:e} for λ = {value}"
        );
    }

    let reconstructed = multiply(
        multiply(transpose(eigen.vectors), diagonal(eigen.values)),
        eigen.vectors,
    );
    let mut difference = [[0.0; 3]; 3];
    for row in 0..3 {
        for column in 0..3 {
            difference[row][column] = reconstructed[row][column] - matrix[row][column];
        }
    }
    let error = max_abs(difference);
    assert!(
        error < tolerance * norm,
        "{context}: |VᵀΛV − M| = {error:e}"
    );
}

#[test]
fn identity_and_zero_give_the_canonical_basis() {
    let identity = symmetric_eigen_3x3(diagonal([1.0; 3]));
    assert_eq!(identity.values, [1.0; 3]);
    assert_eq!(identity.vectors, diagonal([1.0; 3]));

    let zero = symmetric_eigen_3x3([[0.0; 3]; 3]);
    assert_eq!(zero.values, [0.0; 3]);
    assert_eq!(zero.vectors, diagonal([1.0; 3]));
}

#[test]
fn axis_aligned_repeated_spectra_are_exact() {
    // diag(2, 2, 1) is the Gram matrix of #1464's diag(2,2,1) case up to
    // squaring; diag(4, 1, 1) repeats the smallest pair.
    for values in [
        [2.0, 2.0, 1.0],
        [4.0, 1.0, 1.0],
        [1.0, 3.0, 1.0],
        [0.0, 0.0, 2.0],
    ] {
        assert_contract(diagonal(values), 1e-15, &format!("diag{values:?}"));
    }
    let eigen = symmetric_eigen_3x3(diagonal([2.0, 2.0, 1.0]));
    assert_eq!(eigen.values, [1.0, 2.0, 2.0]);
}

#[test]
fn rotated_repeated_spectra_stay_orthonormal() {
    // The shapes the issues report as 99 % non-orthonormal under the old
    // per-eigenvalue solvers: {4,4,1}, {4,1,1}, rank-one 2·ggᵀ and the
    // Gram matrix of R·diag(s,s,1).
    let mut random = Lcg(0x1464_1465);
    for trial in 0..2000 {
        let rotation = random.rotation();
        let s = 1.0 + 0.05 * random.next();
        // {-1, 1, 1} is a Householder reflection I − 2nnᵀ.
        for values in [
            [4.0, 4.0, 1.0],
            [4.0, 1.0, 1.0],
            [0.0, 0.0, 2.0],
            [s * s, s * s, 1.0],
            [-1.0, 1.0, 1.0],
        ] {
            assert_contract(
                conjugate(rotation, values),
                1e-13,
                &format!("trial {trial}, spectrum {values:?}"),
            );
        }
    }
}

#[test]
fn rotated_distinct_and_nearly_degenerate_spectra_are_accurate() {
    let mut random = Lcg(7);
    for trial in 0..500 {
        let rotation = random.rotation();
        for values in [
            [-3.0, 0.5, 2.0],
            [1.0, 1.0 + 1e-9, 5.0],
            [1.0, 1.0 + 1e-6, 1.0 + 2e-6],
            [-1.0, 0.0, 1.0],
        ] {
            let matrix = conjugate(rotation, values);
            assert_contract(matrix, 1e-13, &format!("trial {trial}, {values:?}"));
            let eigen = symmetric_eigen_3x3(matrix);
            for (computed, expected) in eigen.values.iter().zip(values) {
                assert!(
                    (computed - expected).abs() < 1e-14 * 5.0,
                    "trial {trial}: eigenvalue {computed} vs {expected}"
                );
            }
        }
    }
}

#[test]
fn extreme_scales_neither_overflow_nor_underflow() {
    let rotation = Lcg(3).rotation();
    for magnitude in [1e-300, 1e-150, 1e150, 1e300] {
        let values = [magnitude, magnitude, 0.25 * magnitude];
        assert_contract(
            conjugate(rotation, values),
            1e-13,
            &format!("scale {magnitude:e}"),
        );
    }
}

#[test]
fn single_precision_degenerate_input_stays_orthonormal() {
    // The solver is generic over the float type; f32 must keep the same
    // contract at its own precision.
    let rotation = Lcg(11).rotation();
    let matrix = conjugate(rotation, [4.0, 4.0, 1.0]).map(|row| row.map(|value| value as f32));
    let eigen = symmetric_eigen_3x3(matrix);
    for i in 0..3 {
        for j in 0..3 {
            let product: f32 = (0..3)
                .map(|k| eigen.vectors[i][k] * eigen.vectors[j][k])
                .sum();
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!(
                (product - expected).abs() < 1e-5,
                "f32 v{i}·v{j} = {product}"
            );
        }
    }
    assert!((eigen.values[0] - 1.0).abs() < 1e-5);
    assert!((eigen.values[2] - 4.0).abs() < 1e-5);
}

#[test]
fn non_finite_input_yields_non_finite_output() {
    let eigen = symmetric_eigen_3x3([[f64::NAN, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    assert!(eigen.values.iter().all(|value| value.is_nan()));
}
