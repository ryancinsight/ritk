//! Affine (12-DOF) perturbation generation and application.
//!
//! Perturbation vector layout:
//! `[dθ_x, dθ_y, dθ_z, dt_x, dt_y, dt_z, ds_x, ds_y, ds_z, dsh_xy, dsh_xz, dsh_yz]`.

use leto::{FixedMatrix, FixedVector};

use super::{EULER_STEP, SCALE_STEP, SHEAR_STEP, TRANSLATION_STEP};
use crate::types::AffineTransform;

type Matrix3 = FixedMatrix<f64, 3, 3>;
type Vector3 = FixedVector<f64, 3>;

/// Generate the 24 canonical ±1-step 12-DOF affine perturbations.
pub(crate) fn generate_affine_perturbations() -> [[f64; 12]; 24] {
    let steps = [
        EULER_STEP,
        EULER_STEP,
        EULER_STEP,
        TRANSLATION_STEP,
        TRANSLATION_STEP,
        TRANSLATION_STEP,
        SCALE_STEP,
        SCALE_STEP,
        SCALE_STEP,
        SHEAR_STEP,
        SHEAR_STEP,
        SHEAR_STEP,
    ];
    let mut perturbations = [[0.0; 12]; 24];
    for (axis, &step) in steps.iter().enumerate() {
        perturbations[axis * 2][axis] = step;
        perturbations[axis * 2 + 1][axis] = -step;
    }
    perturbations
}

/// Apply a 12-DOF affine perturbation to a 4×4 homogeneous matrix.
///
/// Composition: `R_new = R_current · H(dsh) · S(ds) · R_x(dθ_x) · R_y(dθ_y) · R_z(dθ_z)`
/// where `H` is upper-triangular unit shear and `S = diag(1+ds_x, 1+ds_y, 1+ds_z)`.
/// Translation: `t_new = t_current + [dt_x, dt_y, dt_z]`.
pub(crate) fn apply_affine_perturbation(
    current: &AffineTransform,
    perturbation: &[f64; 12],
) -> AffineTransform {
    let [dtheta_x, dtheta_y, dtheta_z, dtx, dty, dtz, dsx, dsy, dsz, dsh_xy, dsh_xz, dsh_yz] =
        *perturbation;
    let c = &current.0;

    let r = Matrix3::from_rows([[c[0], c[1], c[2]], [c[4], c[5], c[6]], [c[8], c[9], c[10]]]);
    let t = Vector3::new([c[3], c[7], c[11]]);

    let h = Matrix3::from_rows([[1.0, dsh_xy, dsh_xz], [0.0, 1.0, dsh_yz], [0.0, 0.0, 1.0]]);

    let s = Matrix3::from_rows([
        [1.0 + dsx, 0.0, 0.0],
        [0.0, 1.0 + dsy, 0.0],
        [0.0, 0.0, 1.0 + dsz],
    ]);

    let rx = Matrix3::from_rows([
        [1.0, 0.0, 0.0],
        [0.0, dtheta_x.cos(), -dtheta_x.sin()],
        [0.0, dtheta_x.sin(), dtheta_x.cos()],
    ]);
    let ry = Matrix3::from_rows([
        [dtheta_y.cos(), 0.0, dtheta_y.sin()],
        [0.0, 1.0, 0.0],
        [-dtheta_y.sin(), 0.0, dtheta_y.cos()],
    ]);
    let rz = Matrix3::from_rows([
        [dtheta_z.cos(), -dtheta_z.sin(), 0.0],
        [dtheta_z.sin(), dtheta_z.cos(), 0.0],
        [0.0, 0.0, 1.0],
    ]);

    let new_r = r * h * s * rx * ry * rz;
    let new_t = t + Vector3::new([dtx, dty, dtz]);

    AffineTransform([
        new_r[(0, 0)],
        new_r[(0, 1)],
        new_r[(0, 2)],
        new_t[0],
        new_r[(1, 0)],
        new_r[(1, 1)],
        new_r[(1, 2)],
        new_t[1],
        new_r[(2, 0)],
        new_r[(2, 1)],
        new_r[(2, 2)],
        new_t[2],
        0.0,
        0.0,
        0.0,
        1.0,
    ])
}
