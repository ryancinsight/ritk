//! Inverse-consistent diffeomorphic Demons registration engine.

use super::super::inverse::invert_velocity_field_into;
use super::super::thirion::thirion_forces_into;
use super::ic_residual::compute_ic_residual;
use super::types::{InverseConsistentDemonsConfig, InverseConsistentDemonsResult};
use crate::deformable_field_ops::{
    compute_gradient, compute_mse_inplace, scaling_and_squaring_into, validate_image_pair,
    warp_image_into, CpuFieldSmoother, FieldSmoother, VectorField, VectorFieldMut,
};
use crate::error::RegistrationError;

/// Inverse-consistent diffeomorphic Demons registration.
///
/// Maintains φ_fwd = exp(v) and φ_inv = exp(−v) simultaneously.
/// Uses a symmetric bilateral force: (1−w)·forward + w·(−backward).
///
/// # Bilateral Objective
///
/// E(v) = (1−w)·—–F − M∘exp(v)—–² + w·—–M − F∘exp(−v)—–²
///
/// # Update Rule (first-order BCH)
///
/// v ← v + (1−w)·u_fwd − w·u_bwd
/// v ← G_{σ_diff} ∗ v
#[derive(Debug, Clone)]
pub struct InverseConsistentDiffeomorphicDemonsRegistration {
    pub config: InverseConsistentDemonsConfig,
}

impl InverseConsistentDiffeomorphicDemonsRegistration {
    pub fn new(config: InverseConsistentDemonsConfig) -> Self {
        Self { config }
    }

    /// Register moving onto fixed with CPU Gaussian field smoothing.
    ///
    /// Convenience wrapper.  Prefer [`register_with`](Self::register_with)
    /// when a GPU backend is available.
    pub fn register(
        &self,
        fixed: &[f32],
        moving: &[f32],
        dims: [usize; 3],
        spacing: [f64; 3],
    ) -> Result<InverseConsistentDemonsResult, RegistrationError> {
        let sigma = self
            .config
            .demons
            .sigma_diffusion
            .map(|s| s.get())
            .unwrap_or(0.0);
        let mut smoother = CpuFieldSmoother::new(dims, sigma);
        self.register_with(fixed, moving, dims, spacing, &mut smoother)
    }

    /// Register moving onto fixed with a pluggable [`FieldSmoother`] backend.
    ///
    /// # Errors
    /// Returns [`RegistrationError::DimensionMismatch`] on shape mismatch.
    pub fn register_with(
        &self,
        fixed: &[f32],
        moving: &[f32],
        dims: [usize; 3],
        spacing: [f64; 3],
        smoother: &mut impl FieldSmoother,
    ) -> Result<InverseConsistentDemonsResult, RegistrationError> {
        let [nz, ny, nx] = dims;
        let n = nz * ny * nx;

        validate_image_pair(fixed, moving, dims)?;

        let w = self.config.inverse_consistency_weight.clamp(0.0, 1.0);
        let cfg = &self.config.demons;
        let n_sq = self.config.n_squarings;

        // Compute gradients in voxel-index units so forces match the voxel-unit
        // velocity field, `max_step_length`, and S&S / warp kernels (#1177).
        let _ = spacing;
        let gf = compute_gradient(fixed, dims.into(), [1.0, 1.0, 1.0]);
        let gm = compute_gradient(moving, dims.into(), [1.0, 1.0, 1.0]);

        let mut vel_z = vec![0.0_f32; n];
        let mut vel_y = vec![0.0_f32; n];
        let mut vel_x = vec![0.0_f32; n];
        let mut fz_fwd = vec![0.0_f32; n];
        let mut fy_fwd = vec![0.0_f32; n];
        let mut fx_fwd = vec![0.0_f32; n];
        let mut fz_bwd = vec![0.0_f32; n];
        let mut fy_bwd = vec![0.0_f32; n];
        let mut fx_bwd = vec![0.0_f32; n];

        // Pre-allocated scratch (zero alloc inside the iteration loop).
        let mut phi_z = vec![0.0_f32; n];
        let mut phi_y = vec![0.0_f32; n];
        let mut phi_x = vec![0.0_f32; n];
        let mut psi_z = vec![0.0_f32; n];
        let mut psi_y = vec![0.0_f32; n];
        let mut psi_x = vec![0.0_f32; n];
        let mut inv_vel_z = vec![0.0_f32; n];
        let mut inv_vel_y = vec![0.0_f32; n];
        let mut inv_vel_x = vec![0.0_f32; n];
        let mut scratch_ss_z = vec![0.0_f32; n];
        let mut scratch_ss_y = vec![0.0_f32; n];
        let mut scratch_ss_x = vec![0.0_f32; n];

        // m_warped is the iter's working warped buffer for `moving`, f_warped
        // for `fixed`.  Both initialised to identity-warp (== source image) so
        // iter 0's bilateral forces see the unwarped images.  Each subsequent
        // iter re-uses m_warped from the previous iter's post-update re-warp,
        // eliminating the redundant top warp of m_warped per iter.  f_warped
        // must be re-warped every iter because `psi` changes per iteration.
        let mut m_warped = moving.to_vec();
        let mut f_warped = fixed.to_vec();
        let mut final_mse: f64 = compute_mse_inplace(fixed, &m_warped);
        let mut iter = 0usize;

        for it in 0..cfg.max_iterations {
            iter = it + 1;

            // m_warped is at the iter's starting phi: identity (== moving) at
            // iter 0, or the previous iter's post-update re-warp for iter ≥ 1.
            // We therefore skip the top S&S phi + top warp m_warped here,
            // saving one `scaling_and_squaring_into` + one `warp_image_into`
            // per iteration — the dominant cost of the previous top-warp path
            // on 256³ fields.
            //
            // f_warped must be re-warped every iter because `psi` changes per
            // iteration (it depends on the current velocity).

            invert_velocity_field_into(
                &vel_z,
                &vel_y,
                &vel_x,
                &mut inv_vel_z,
                &mut inv_vel_y,
                &mut inv_vel_x,
            );
            scaling_and_squaring_into(
                &inv_vel_z,
                &inv_vel_y,
                &inv_vel_x,
                dims.into(),
                n_sq,
                &mut psi_z,
                &mut psi_y,
                &mut psi_x,
                &mut scratch_ss_z,
                &mut scratch_ss_y,
                &mut scratch_ss_x,
            );
            warp_image_into(fixed, dims.into(), &psi_z, &psi_y, &psi_x, &mut f_warped);

            thirion_forces_into(
                fixed,
                &m_warped,
                VectorField {
                    z: &gf.z,
                    y: &gf.y,
                    x: &gf.x,
                },
                cfg.max_step_length,
                VectorFieldMut {
                    z: &mut fz_fwd,
                    y: &mut fy_fwd,
                    x: &mut fx_fwd,
                },
                dims,
            );
            thirion_forces_into(
                moving,
                &f_warped,
                VectorField {
                    z: &gm.z,
                    y: &gm.y,
                    x: &gm.x,
                },
                cfg.max_step_length,
                VectorFieldMut {
                    z: &mut fz_bwd,
                    y: &mut fy_bwd,
                    x: &mut fx_bwd,
                },
                dims,
            );

            let w_fwd = (1.0 - w) as f32;
            let w_bwd = w as f32;
            for i in 0..n {
                vel_z[i] += w_fwd * fz_fwd[i] - w_bwd * fz_bwd[i];
                vel_y[i] += w_fwd * fy_fwd[i] - w_bwd * fy_bwd[i];
                vel_x[i] += w_fwd * fx_fwd[i] - w_bwd * fx_bwd[i];
            }

            // Diffusion regularisation — dispatched via FieldSmoother trait
            if cfg.sigma_diffusion.is_some() {
                smoother.smooth_field(&mut vel_z, &mut vel_y, &mut vel_x);
            }

            // BOTTOM S&S phi (with the post-update velocity) + re-warp
            // m_warped so the next iter's forces and this iter's final_mse
            // see the post-update state — matching the previous code's
            // semantics — without a streaming-warp inside compute_mse_streaming.
            scaling_and_squaring_into(
                &vel_z,
                &vel_y,
                &vel_x,
                dims.into(),
                n_sq,
                &mut phi_z,
                &mut phi_y,
                &mut phi_x,
                &mut scratch_ss_z,
                &mut scratch_ss_y,
                &mut scratch_ss_x,
            );
            warp_image_into(moving, dims.into(), &phi_z, &phi_y, &phi_x, &mut m_warped);
            final_mse = compute_mse_inplace(fixed, &m_warped);
        }

        // phi_z/y/x already holds exp(vel) from the final MSE step of the loop.
        warp_image_into(moving, dims.into(), &phi_z, &phi_y, &phi_x, &mut m_warped);
        invert_velocity_field_into(
            &vel_z,
            &vel_y,
            &vel_x,
            &mut inv_vel_z,
            &mut inv_vel_y,
            &mut inv_vel_x,
        );
        scaling_and_squaring_into(
            &inv_vel_z,
            &inv_vel_y,
            &inv_vel_x,
            dims.into(),
            n_sq,
            &mut psi_z,
            &mut psi_y,
            &mut psi_x,
            &mut scratch_ss_z,
            &mut scratch_ss_y,
            &mut scratch_ss_x,
        );

        let ic_residual = compute_ic_residual(&phi_z, &phi_y, &phi_x, &psi_z, &psi_y, &psi_x, dims);

        Ok(InverseConsistentDemonsResult {
            warped: m_warped,
            disp_z: phi_z,
            disp_y: phi_y,
            disp_x: phi_x,
            inv_disp_z: psi_z,
            inv_disp_y: psi_y,
            inv_disp_x: psi_x,
            vel_z,
            vel_y,
            vel_x,
            final_mse,
            num_iterations: iter,
            inverse_consistency_residual: ic_residual,
        })
    }
}
