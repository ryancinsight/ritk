//! Mean-kurtosis quadrature verification (#1216) against closed-form and
//! 1-D reference integrals.

use super::compute_mk;
use super::tests::single_fibre_truth;

/// Regression for #1216: isotropic kurtosis `W_ijkl = K₀/3·(δδ + δδ + δδ)`
/// has `K(g) ≡ K₀`, so its mean kurtosis is exactly `K₀`.
#[test]
fn mean_kurtosis_of_isotropic_kurtosis_is_k0() {
    let k0 = 0.8;
    let d = [1.0e-3, 1.0e-3, 1.0e-3, 0.0, 0.0, 0.0];
    let mut w = [0.0; 15];
    w[0] = k0; // W_xxxx
    w[1] = k0; // W_yyyy
    w[2] = k0; // W_zzzz
    w[9] = k0 / 3.0; // W_xxyy
    w[10] = k0 / 3.0; // W_xxzz
    w[11] = k0 / 3.0; // W_yyzz
    let mk = compute_mk(&d, &w, 1.0e-3);
    assert!((mk - k0).abs() < 1e-9, "MK = {mk}, expected K0 = {k0}");
}

/// Regression for #1216: MK is rotation-invariant — the same fibre along z
/// and along x has the same mean kurtosis.
#[test]
fn mean_kurtosis_is_orientation_independent() {
    let (d_z, w_z) = single_fibre_truth();
    let md = (d_z[0] + d_z[1] + d_z[2]) / 3.0;
    let mk_z = compute_mk(&d_z, &w_z, md);
    // Swap the x and z axes: Dxx <-> Dzz, W_zzzz -> W_xxxx.
    let d_x = [d_z[2], d_z[1], d_z[0], 0.0, 0.0, 0.0];
    let mut w_x = [0.0; 15];
    w_x[0] = w_z[2];
    let mk_x = compute_mk(&d_x, &w_x, md);
    assert!(mk_z > 0.0);
    assert!(
        (mk_z - mk_x).abs() < 1e-5 * mk_z,
        "MK must not depend on fibre orientation: z {mk_z}, x {mk_x}"
    );
    // Independent check: for a fibre along z, K depends only on z = cos θ, so
    // MK = ½∫₋₁¹ K(z) dz; evaluate that 1-D integral with a fine midpoint rule.
    let (ad, rd) = (d_z[2], d_z[0]);
    let steps = 200_000;
    let reference: f64 = (0..steps)
        .map(|i| {
            let z = -1.0 + (2.0 * i as f64 + 1.0) / steps as f64;
            let d_app = rd + (ad - rd) * z * z;
            (md / d_app).powi(2) * w_z[2] * z.powi(4)
        })
        .sum::<f64>()
        / steps as f64;
    assert!(
        (mk_z - reference).abs() < 1e-5 * reference,
        "MK {mk_z} vs 1-D reference {reference}"
    );
}
