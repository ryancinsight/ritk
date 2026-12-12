//! Regression tests for #1465: degenerate structure tensors.
//!
//! Edges and ramps give a rank-one structure tensor (`λ₁ = λ₂ = 0`) and tubes
//! give `λ₂ = λ₃`; both are the generic case, not corner cases. Before the
//! fix, randomly oriented versions produced non-orthonormal eigenvectors and a
//! diffusion tensor that leaked across edges and depended on the arbitrary
//! basis of the degenerate eigenspace.

use super::tensor::{diffusion_tensor, eigen_3x3_symmetric};

type Matrix = [[f64; 3]; 3];

const ALPHA: f64 = 0.001;
const CONTRAST: f64 = 1.0;
const IDENTITY: Matrix = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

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

    fn unit(&mut self) -> [f64; 3] {
        let z = 2.0 * self.next() - 1.0;
        let azimuth = 2.0 * std::f64::consts::PI * self.next();
        let planar = (1.0 - z * z).sqrt();
        [planar * azimuth.cos(), planar * azimuth.sin(), z]
    }

    /// A rotation about a random axis by up to π (Rodrigues' formula).
    fn rotation(&mut self) -> Matrix {
        let axis = self.unit();
        let (sin, cos) = (std::f64::consts::PI * self.next()).sin_cos();
        let skew = [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ];
        let mut result = [[0.0; 3]; 3];
        for (row, entries) in result.iter_mut().enumerate() {
            for (column, entry) in entries.iter_mut().enumerate() {
                let kronecker = if row == column { 1.0 } else { 0.0 };
                *entry = cos * kronecker
                    + sin * skew[row][column]
                    + (1.0 - cos) * axis[row] * axis[column];
            }
        }
        result
    }
}

fn pack(m: Matrix) -> [f64; 6] {
    [m[0][0], m[0][1], m[0][2], m[1][1], m[1][2], m[2][2]]
}

fn unpack(h: [f64; 6]) -> Matrix {
    [[h[0], h[1], h[2]], [h[1], h[3], h[4]], [h[2], h[4], h[5]]]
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

fn transpose(m: Matrix) -> Matrix {
    let mut result = [[0.0; 3]; 3];
    for (row, entries) in result.iter_mut().enumerate() {
        for (column, entry) in entries.iter_mut().enumerate() {
            *entry = m[column][row];
        }
    }
    result
}

/// `Q diag(values) Qᵀ`.
fn conjugate(rotation: Matrix, values: [f64; 3]) -> Matrix {
    let diagonal = [
        [values[0], 0.0, 0.0],
        [0.0, values[1], 0.0],
        [0.0, 0.0, values[2]],
    ];
    multiply(multiply(rotation, diagonal), transpose(rotation))
}

fn max_difference(left: Matrix, right: Matrix) -> f64 {
    (0..3)
        .flat_map(|row| (0..3).map(move |column| (left[row][column] - right[row][column]).abs()))
        .fold(0.0, f64::max)
}

#[test]
fn eigenvectors_are_orthonormal_eigenpairs_for_repeated_eigenvalues() {
    // The issue measured 1991/2000 and 1985/2000 non-orthonormal results for
    // rotated {4,4,1} and {4,1,1}; {−1,1,1} is a Householder reflection and
    // {0,0,2} the rank-one tensor of an edge.
    let mut random = Lcg(1465);
    for trial in 0..2000 {
        let rotation = random.rotation();
        for values in [
            [4.0, 4.0, 1.0],
            [4.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0],
            [0.0, 0.0, 2.0],
            [3.0, 3.0, 3.0],
        ] {
            let matrix = conjugate(rotation, values);
            let decomp = eigen_3x3_symmetric(pack(matrix));
            let gram = multiply(decomp.eigenvecs, transpose(decomp.eigenvecs));
            assert!(
                max_difference(gram, IDENTITY) < 1e-12,
                "trial {trial}, {values:?}: VVᵀ ≠ I"
            );
            for (lambda, v) in decomp.eigenvalues.iter().zip(decomp.eigenvecs) {
                let residual = (0..3)
                    .map(|i| {
                        let mv: f64 = (0..3).map(|k| matrix[i][k] * v[k]).sum();
                        (mv - lambda * v[i]).abs()
                    })
                    .fold(0.0, f64::max);
                assert!(
                    residual < 1e-12,
                    "trial {trial}, {values:?}: |Mv − λv| = {residual:e}"
                );
            }
        }
    }
}

#[test]
fn cross_edge_diffusivity_is_alpha_for_every_edge_orientation() {
    // J = 2·ggᵀ for an edge with unit normal g: gᵀDg must be α. The issue
    // measured 757/2000 orientations off, worst 0.307 (300 × α).
    let mut random = Lcg(42);
    for trial in 0..2000 {
        let g = random.unit();
        let mut structure = [[0.0; 3]; 3];
        for (row, entries) in structure.iter_mut().enumerate() {
            for (column, entry) in entries.iter_mut().enumerate() {
                *entry = 2.0 * g[row] * g[column];
            }
        }
        let d = unpack(diffusion_tensor(pack(structure), ALPHA, CONTRAST));
        let across: f64 = (0..3)
            .map(|i| (0..3).map(|k| g[i] * d[i][k] * g[k]).sum::<f64>())
            .sum();
        assert!(
            (across - ALPHA).abs() < 1e-12,
            "trial {trial}: gᵀDg = {across}, expected {ALPHA}"
        );
    }
}

#[test]
fn degenerate_eigenspaces_get_equal_diffusivities() {
    // Edge (λ₁ = λ₂ = 0): the tangent plane is isotropic and the normal gets α.
    // The old map gave D = diag(α, 0.632, α) for J = diag(2, 0, 0).
    let enhanced = ALPHA + (1.0 - ALPHA) * (1.0 - (-CONTRAST).exp());
    let edge = diffusion_tensor([2.0, 0.0, 0.0, 0.0, 0.0, 0.0], ALPHA, CONTRAST);
    let expected_edge = [ALPHA, 0.0, 0.0, enhanced, 0.0, enhanced];
    // Tube (λ₂ = λ₃): only the axis diffuses; the cross-section gets α.
    let tube = diffusion_tensor([0.0, 0.0, 0.0, 2.0, 0.0, 2.0], ALPHA, CONTRAST);
    let expected_tube = [enhanced, 0.0, 0.0, ALPHA, 0.0, ALPHA];
    for (actual, expected, name) in [(edge, expected_edge, "edge"), (tube, expected_tube, "tube")] {
        for (a, e) in actual.iter().zip(expected) {
            assert!(
                (a - e).abs() < 1e-14,
                "{name}: D = {actual:?}, expected {expected:?}"
            );
        }
    }
}

#[test]
fn diffusion_tensor_is_rotation_equivariant_for_repeated_spectra() {
    // D(Q J Qᵀ) = Q D(J) Qᵀ: D is a function of J, not of the eigenbasis the
    // solver happens to pick inside a degenerate eigenspace.
    let mut random = Lcg(9);
    for trial in 0..500 {
        let rotation = random.rotation();
        for values in [
            [0.0, 0.0, 2.0],
            [1.0, 1.0, 5.0],
            [0.5, 3.0, 3.0],
            [0.3, 1.2, 4.0],
        ] {
            let reference = unpack(diffusion_tensor(
                pack(conjugate(IDENTITY, values)),
                ALPHA,
                CONTRAST,
            ));
            let rotated = unpack(diffusion_tensor(
                pack(conjugate(rotation, values)),
                ALPHA,
                CONTRAST,
            ));
            let expected = multiply(multiply(rotation, reference), transpose(rotation));
            assert!(
                max_difference(rotated, expected) < 1e-12,
                "trial {trial}, {values:?}: D not equivariant"
            );
        }
    }
}
