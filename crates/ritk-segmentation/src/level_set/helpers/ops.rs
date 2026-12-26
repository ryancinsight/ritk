use super::indexing::idx_clamped;

/// Return sanitized positive finite physical spacing `[sz, sy, sx]`,
/// falling back to `1.0` for any non-positive or non-finite axis.
#[inline]
pub(crate) fn safe_spacing(spacing: [f64; 3]) -> [f64; 3] {
    [
        if spacing[0].is_finite() && spacing[0] > 0.0 {
            spacing[0]
        } else {
            1.0
        },
        if spacing[1].is_finite() && spacing[1] > 0.0 {
            spacing[1]
        } else {
            1.0
        },
        if spacing[2].is_finite() && spacing[2] > 0.0 {
            spacing[2]
        } else {
            1.0
        },
    ]
}

/// Osher–Sethian / Godunov upwind gradient magnitudes `(∇⁺, ∇⁻)` at one voxel
/// in physical units (`1/mm`).
///
/// For `φ_t = -F·|∇φ|`:
/// - `expand` (`∇⁺`) is used when `F > 0` (expanding front, `φ` decreasing).
/// - `contract` (`∇⁻`) is used when `F < 0` (contracting front, `φ` increasing).
#[inline]
pub(crate) fn godunov_grad_mag_pair(
    phi: &[f64],
    idx: usize,
    z: isize,
    y: isize,
    x: isize,
    dims: [usize; 3],
    inv_spacing: [f64; 3],
) -> (f64, f64) {
    let [nz, ny, nx] = dims;
    let [inv_z, inv_y, inv_x] = inv_spacing;
    let c = phi[idx];

    let dm_z = (c - phi[idx_clamped(z - 1, y, x, nz, ny, nx)]) * inv_z;
    let dp_z = (phi[idx_clamped(z + 1, y, x, nz, ny, nx)] - c) * inv_z;
    let dm_y = (c - phi[idx_clamped(z, y - 1, x, nz, ny, nx)]) * inv_y;
    let dp_y = (phi[idx_clamped(z, y + 1, x, nz, ny, nx)] - c) * inv_y;
    let dm_x = (c - phi[idx_clamped(z, y, x - 1, nz, ny, nx)]) * inv_x;
    let dp_x = (phi[idx_clamped(z, y, x + 1, nz, ny, nx)] - c) * inv_x;

    let expand_sq = dm_z.max(0.0).powi(2)
        + dp_z.min(0.0).powi(2)
        + dm_y.max(0.0).powi(2)
        + dp_y.min(0.0).powi(2)
        + dm_x.max(0.0).powi(2)
        + dp_x.min(0.0).powi(2);

    let contract_sq = dm_z.min(0.0).powi(2)
        + dp_z.max(0.0).powi(2)
        + dm_y.min(0.0).powi(2)
        + dp_y.max(0.0).powi(2)
        + dm_x.min(0.0).powi(2)
        + dp_x.max(0.0).powi(2);

    (expand_sq.sqrt(), contract_sq.sqrt())
}

// ── Curvature ──────────────────────────────────────────────────────────────────────

/// Compute mean curvature κ = div(∇φ / |∇φ|) in physical units into a
/// pre-allocated buffer.
///
/// Uses second-order central finite differences scaled by `spacing = [sz, sy, sx]`
/// with clamped (Neumann) boundary conditions.
///
/// # Formula
///
/// ```text
/// num = φ_xx·(φ_y² + φ_z²)
///     + φ_yy·(φ_x² + φ_z²)
///     + φ_zz·(φ_x² + φ_y²)
///     − 2·φ_x·φ_y·φ_xy
///     − 2·φ_x·φ_z·φ_xz
///     − 2·φ_y·φ_z·φ_yz
///
/// grad_sq      = φ_x² + φ_y² + φ_z²
/// grad_sq_safe = grad_sq + 1e-10
/// grad_mag     = sqrt(grad_sq_safe)
///
/// κ = num / (grad_sq_safe · grad_mag)
/// ```
///
/// The ε = 1e-10 additive term prevents division by zero in flat regions
/// and makes `κ → 0` as `|∇φ| → 0`.
pub(crate) fn compute_curvature_into(
    phi: &[f64],
    dims: [usize; 3],
    spacing: [f64; 3],
    kappa: &mut [f64],
) {
    let [nz, ny, nx] = dims;
    let [sz, sy, sx] = safe_spacing(spacing);
    let inv_2z = 0.5 / sz;
    let inv_2y = 0.5 / sy;
    let inv_2x = 0.5 / sx;
    let inv_z2 = 1.0 / (sz * sz);
    let inv_y2 = 1.0 / (sy * sy);
    let inv_x2 = 1.0 / (sx * sx);
    let inv_4yx = 0.25 / (sy * sx);
    let inv_4zx = 0.25 / (sz * sx);
    let inv_4zy = 0.25 / (sz * sy);
    let n = nz * ny * nx;
    debug_assert_eq!(phi.len(), n, "phi length mismatch: {} vs {}", phi.len(), n);
    debug_assert_eq!(
        kappa.len(),
        n,
        "kappa length mismatch: {} vs {}",
        kappa.len(),
        n
    );

    let slice_len = ny * nx;
    moirai::for_each_chunk_mut_enumerated_with::<moirai::Adaptive, _, _>(
        kappa,
        slice_len,
        |iz, k_slice| {
            let base = iz * slice_len;
            let zz = iz as isize;
            for iy in 0..ny {
                for ix in 0..nx {
                    let local = iy * nx + ix;
                    let i = base + local;
                    let yy = iy as isize;
                    let xx = ix as isize;

                    // Neighbour values (clamped).
                    let phi_xp = phi[idx_clamped(zz, yy, xx + 1, nz, ny, nx)];
                    let phi_xm = phi[idx_clamped(zz, yy, xx - 1, nz, ny, nx)];
                    let phi_yp = phi[idx_clamped(zz, yy + 1, xx, nz, ny, nx)];
                    let phi_ym = phi[idx_clamped(zz, yy - 1, xx, nz, ny, nx)];
                    let phi_zp = phi[idx_clamped(zz + 1, yy, xx, nz, ny, nx)];
                    let phi_zm = phi[idx_clamped(zz - 1, yy, xx, nz, ny, nx)];

                    // First derivatives (central, physical units).
                    let phi_x = (phi_xp - phi_xm) * inv_2x;
                    let phi_y = (phi_yp - phi_ym) * inv_2y;
                    let phi_z = (phi_zp - phi_zm) * inv_2z;

                    // Second derivatives (physical units).
                    let phi_c = phi[i];
                    let phi_xx = (phi_xp - 2.0 * phi_c + phi_xm) * inv_x2;
                    let phi_yy = (phi_yp - 2.0 * phi_c + phi_ym) * inv_y2;
                    let phi_zz = (phi_zp - 2.0 * phi_c + phi_zm) * inv_z2;

                    // Cross derivatives (physical units).
                    let phi_xy = (phi[idx_clamped(zz, yy + 1, xx + 1, nz, ny, nx)]
                        - phi[idx_clamped(zz, yy + 1, xx - 1, nz, ny, nx)]
                        - phi[idx_clamped(zz, yy - 1, xx + 1, nz, ny, nx)]
                        + phi[idx_clamped(zz, yy - 1, xx - 1, nz, ny, nx)])
                        * inv_4yx;

                    let phi_xz = (phi[idx_clamped(zz + 1, yy, xx + 1, nz, ny, nx)]
                        - phi[idx_clamped(zz + 1, yy, xx - 1, nz, ny, nx)]
                        - phi[idx_clamped(zz - 1, yy, xx + 1, nz, ny, nx)]
                        + phi[idx_clamped(zz - 1, yy, xx - 1, nz, ny, nx)])
                        * inv_4zx;

                    let phi_yz = (phi[idx_clamped(zz + 1, yy + 1, xx, nz, ny, nx)]
                        - phi[idx_clamped(zz + 1, yy - 1, xx, nz, ny, nx)]
                        - phi[idx_clamped(zz - 1, yy + 1, xx, nz, ny, nx)]
                        + phi[idx_clamped(zz - 1, yy - 1, xx, nz, ny, nx)])
                        * inv_4zy;

                    let grad_sq = phi_x * phi_x + phi_y * phi_y + phi_z * phi_z;
                    let grad_sq_safe = grad_sq + 1e-10;
                    let grad_mag = grad_sq_safe.sqrt();

                    let numerator = phi_xx * (phi_y * phi_y + phi_z * phi_z)
                        + phi_yy * (phi_x * phi_x + phi_z * phi_z)
                        + phi_zz * (phi_x * phi_x + phi_y * phi_y)
                        - 2.0 * phi_x * phi_y * phi_xy
                        - 2.0 * phi_x * phi_z * phi_xz
                        - 2.0 * phi_y * phi_z * phi_yz;

                    k_slice[local] = numerator / (grad_sq_safe * grad_mag);
                }
            }
        },
    );
}
