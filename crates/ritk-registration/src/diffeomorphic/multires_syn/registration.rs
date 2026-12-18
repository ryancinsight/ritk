use std::borrow::Cow;
use std::collections::VecDeque;

use crate::deformable_field_ops::{
    cc_converged, checked_field_sigma, compose_fields_into, compute_gradient_into,
    normalize_forces_into, scaling_and_squaring, scaling_and_squaring_into, validate_image_pair,
    warp_image, warp_image_into, CpuFieldSmoother, FieldSmoother, VectorField, VectorFieldMut,
    VelocityField, WarpInterpolation,
};
use crate::diffeomorphic::SyNResult;
use crate::error::RegistrationError;

use super::pyramid::{downsample, upsample_field};
use super::InverseConsistency;
use crate::diffeomorphic::local_cc::{bidirectional_cc_from_sats_into, CcSats};

/// The forward and inverse velocity fields of one resolution level, flattened
/// into their `z, y, x` components in that order: `(v₁z, v₁y, v₁x, v₂z, v₂y,
/// v₂x)`. The components stay separate rather than nesting into two
/// [`VelocityField`]s because they are consumed component-wise by the
/// in-place field kernels.
type VelocityFieldPair = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

/// Velocity fields and dimensions carried between resolution levels.
struct PrevLevelState {
    /// Forward velocity field v₁ (fixed→midpoint) from the previous level.
    forward: VelocityField,
    /// Inverse velocity field v₂ (moving→midpoint) from the previous level.
    inverse: VelocityField,
    /// Image dimensions `[nz, ny, nx]` at the previous level.
    dims: [usize; 3],
}

impl super::MultiResSyNRegistration {
    pub fn new(config: super::MultiResSyNConfig) -> Self {
        Self { config }
    }

    /// Register `moving` to `fixed` using multi-resolution SyN with local CC.
    ///
    /// Convenience wrapper that constructs a [`CpuFieldSmoother`] per resolution
    /// level and delegates to [`register_with`](Self::register_with).
    pub fn register(
        &self,
        fixed: &[f32],
        moving: &[f32],
        dims: [usize; 3],
        spacing: [f64; 3],
    ) -> Result<SyNResult, RegistrationError> {
        let sigma = checked_field_sigma(
            "multi-resolution SyN sigma_smooth",
            self.config.sigma_smooth,
        )?
        .map_or(0.0, |sigma| sigma.get());
        let mut factory = |ld: [usize; 3]| CpuFieldSmoother::new(ld, sigma);
        self.register_with(fixed, moving, dims, spacing, &mut factory)
    }

    /// Register `moving` to `fixed` using multi-resolution SyN with a
    /// user-provided [`FieldSmoother`] factory.
    ///
    /// The factory's return type is a generic parameter rather than a selection
    /// enum, so any implementor is admissible and the choice still costs no
    /// allocation and no indirect call.
    ///
    /// A fresh smoother is constructed per resolution level (because
    /// dimensions change). The smoother is a generic parameter, so
    /// selecting the smoother costs no allocation and no indirect call; the
    /// smoothing itself allocates whatever the chosen path requires.
    pub fn register_with<S: FieldSmoother>(
        &self,
        fixed: &[f32],
        moving: &[f32],
        dims: [usize; 3],
        spacing: [f64; 3],
        smoother_factory: &mut impl FnMut([usize; 3]) -> S,
    ) -> Result<SyNResult, RegistrationError> {
        let [nz, ny, nx] = dims;
        validate_image_pair(fixed, moving, dims)?;
        let smooth = checked_field_sigma(
            "multi-resolution SyN sigma_smooth",
            self.config.sigma_smooth,
        )?
        .is_some();
        if self.config.iterations_per_level.len() != self.config.num_levels {
            return Err(RegistrationError::InvalidConfiguration(format!(
                "iterations_per_level length {} != num_levels {}",
                self.config.iterations_per_level.len(),
                self.config.num_levels
            )));
        }
        if self.config.num_levels == 0 {
            return Err(RegistrationError::InvalidConfiguration(
                "num_levels must be >= 1".into(),
            ));
        }

        let mut prev: Option<PrevLevelState> = None;
        let mut final_cc = 0.0_f64;
        let mut total_iter = 0usize;

        for level in 0..self.config.num_levels {
            let factor = 1usize << (self.config.num_levels - level - 1);
            let ld = [
                (nz / factor).max(1),
                (ny / factor).max(1),
                (nx / factor).max(1),
            ];
            let ls = [
                spacing[0] * factor as f64,
                spacing[1] * factor as f64,
                spacing[2] * factor as f64,
            ];
            let ln = ld[0] * ld[1] * ld[2];
            let mut u1z = vec![0.0_f32; ln];
            let mut u1y = vec![0.0_f32; ln];
            let mut u1x = vec![0.0_f32; ln];
            let mut u2z = vec![0.0_f32; ln];
            let mut u2y = vec![0.0_f32; ln];
            let mut u2x = vec![0.0_f32; ln];
            let mut c1z = vec![0.0_f32; ln];
            let mut c1y = vec![0.0_f32; ln];
            let mut c1x = vec![0.0_f32; ln];
            let mut c2z = vec![0.0_f32; ln];
            let mut c2y = vec![0.0_f32; ln];
            let mut c2x = vec![0.0_f32; ln];

            let f_ds: Cow<'_, [f32]> = if factor > 1 {
                Cow::Owned(downsample(fixed, dims, factor))
            } else {
                Cow::Borrowed(fixed)
            };
            let m_ds: Cow<'_, [f32]> = if factor > 1 {
                Cow::Owned(downsample(moving, dims, factor))
            } else {
                Cow::Borrowed(moving)
            };

            let (mut v1z, mut v1y, mut v1x, mut v2z, mut v2y, mut v2x): VelocityFieldPair =
                if let Some(PrevLevelState {
                    forward: fwd,
                    inverse: inv,
                    dims: pd,
                }) = prev.take()
                {
                    (
                        upsample_field(&fwd.z, pd, ld, 0),
                        upsample_field(&fwd.y, pd, ld, 1),
                        upsample_field(&fwd.x, pd, ld, 2),
                        upsample_field(&inv.z, pd, ld, 0),
                        upsample_field(&inv.y, pd, ld, 1),
                        upsample_field(&inv.x, pd, ld, 2),
                    )
                } else {
                    (
                        vec![0.0_f32; ln],
                        vec![0.0_f32; ln],
                        vec![0.0_f32; ln],
                        vec![0.0_f32; ln],
                        vec![0.0_f32; ln],
                        vec![0.0_f32; ln],
                    )
                };

            let mut cc_hist: VecDeque<f64> = VecDeque::new();
            let r = self.config.cc_window_radius;

            // ── Per-level smoother (dimensions change each level) ─────────
            let mut smoother = smoother_factory(ld);

            // ── Per-level scratch (zero alloc inside the inner loop) ─────────
            let mut p1z = vec![0.0_f32; ln];
            let mut p1y = vec![0.0_f32; ln];
            let mut p1x = vec![0.0_f32; ln];
            let mut p2z = vec![0.0_f32; ln];
            let mut p2y = vec![0.0_f32; ln];
            let mut p2x = vec![0.0_f32; ln];
            let mut i_w_buf = vec![0.0_f32; ln];
            let mut j_w_buf = vec![0.0_f32; ln];
            let mut giz = vec![0.0_f32; ln];
            let mut giy = vec![0.0_f32; ln];
            let mut gix = vec![0.0_f32; ln];
            let mut gjz = vec![0.0_f32; ln];
            let mut gjy = vec![0.0_f32; ln];
            let mut gjx = vec![0.0_f32; ln];
            let mut cc_slices = vec![(0.0_f64, 0usize); ld[0]];
            let mut cc_sats = CcSats::new(ld, r);
            let mut scratch_ss_z = vec![0.0_f32; ln];
            let mut scratch_ss_y = vec![0.0_f32; ln];
            let mut scratch_ss_x = vec![0.0_f32; ln];

            for _ in 0..self.config.iterations_per_level[level] {
                total_iter += 1;
                scaling_and_squaring_into(
                    &v1z,
                    &v1y,
                    &v1x,
                    ld.into(),
                    self.config.n_squarings,
                    &mut p1z,
                    &mut p1y,
                    &mut p1x,
                    &mut scratch_ss_z,
                    &mut scratch_ss_y,
                    &mut scratch_ss_x,
                );
                scaling_and_squaring_into(
                    &v2z,
                    &v2y,
                    &v2x,
                    ld.into(),
                    self.config.n_squarings,
                    &mut p2z,
                    &mut p2y,
                    &mut p2x,
                    &mut scratch_ss_z,
                    &mut scratch_ss_y,
                    &mut scratch_ss_x,
                );
                warp_image_into(&f_ds, ld.into(), &p1z, &p1y, &p1x, &mut i_w_buf);
                warp_image_into(&m_ds, ld.into(), &p2z, &p2y, &p2x, &mut j_w_buf);
                compute_gradient_into(&i_w_buf, ld.into(), ls, &mut giz, &mut giy, &mut gix);
                compute_gradient_into(&j_w_buf, ld.into(), ls, &mut gjz, &mut gjy, &mut gjx);
                cc_sats.rebuild(&i_w_buf, &j_w_buf, ld);
                final_cc = bidirectional_cc_from_sats_into(
                    &i_w_buf,
                    &j_w_buf,
                    VectorField {
                        z: &giz,
                        y: &giy,
                        x: &gix,
                    },
                    VectorField {
                        z: &gjz,
                        y: &gjy,
                        x: &gjx,
                    },
                    ld,
                    &cc_sats,
                    VectorFieldMut {
                        z: &mut u1z,
                        y: &mut u1y,
                        x: &mut u1x,
                    },
                    VectorFieldMut {
                        z: &mut u2z,
                        y: &mut u2y,
                        x: &mut u2x,
                    },
                    &mut cc_slices,
                );

                normalize_forces_into(
                    &mut u1z,
                    &mut u1y,
                    &mut u1x,
                    &mut u2z,
                    &mut u2y,
                    &mut u2x,
                    self.config.gradient_step,
                );

                for i in 0..ln {
                    v1z[i] += u1z[i];
                    v1y[i] += u1y[i];
                    v1x[i] += u1x[i];
                    v2z[i] += u2z[i];
                    v2y[i] += u2y[i];
                    v2x[i] += u2x[i];
                }
                if smooth {
                    smoother.smooth_field(&mut v1z, &mut v1y, &mut v1x);
                    smoother.smooth_field(&mut v2z, &mut v2y, &mut v2x);
                }
                if self.config.enforce_inverse_consistency == InverseConsistency::Enforced {
                    compose_fields_into(
                        VectorField {
                            z: &v1z,
                            y: &v1y,
                            x: &v1x,
                        },
                        VectorField {
                            z: &v2z,
                            y: &v2y,
                            x: &v2x,
                        },
                        ld.into(),
                        VectorFieldMut {
                            z: &mut c1z,
                            y: &mut c1y,
                            x: &mut c1x,
                        },
                    );
                    compose_fields_into(
                        VectorField {
                            z: &v2z,
                            y: &v2y,
                            x: &v2x,
                        },
                        VectorField {
                            z: &v1z,
                            y: &v1y,
                            x: &v1x,
                        },
                        ld.into(),
                        VectorFieldMut {
                            z: &mut c2z,
                            y: &mut c2y,
                            x: &mut c2x,
                        },
                    );
                    for i in 0..ln {
                        v1z[i] = (v1z[i] - c1z[i]) * 0.5;
                        v1y[i] = (v1y[i] - c1y[i]) * 0.5;
                        v1x[i] = (v1x[i] - c1x[i]) * 0.5;
                        v2z[i] = (v2z[i] - c2z[i]) * 0.5;
                        v2y[i] = (v2y[i] - c2y[i]) * 0.5;
                        v2x[i] = (v2x[i] - c2x[i]) * 0.5;
                    }
                }
                if cc_converged(
                    &mut cc_hist,
                    final_cc,
                    self.config.convergence_window,
                    self.config.convergence_threshold,
                ) {
                    break;
                }
            }
            prev = Some(PrevLevelState {
                forward: VelocityField::new(v1z, v1y, v1x),
                inverse: VelocityField::new(v2z, v2y, v2x),
                dims: ld,
            });
        }

        let PrevLevelState {
            forward: fwd,
            inverse: inv,
            ..
        } = prev.expect("at least one resolution level must succeed in multires SyN");
        let p1 = scaling_and_squaring(&fwd.z, &fwd.y, &fwd.x, dims.into(), self.config.n_squarings);
        let p2 = scaling_and_squaring(&inv.z, &inv.y, &inv.x, dims.into(), self.config.n_squarings);
        Ok(SyNResult {
            forward_field: fwd,
            inverse_field: inv,
            warped_fixed: warp_image(
                fixed,
                dims.into(),
                &p1.z,
                &p1.y,
                &p1.x,
                WarpInterpolation::Trilinear,
            ),
            warped_moving: warp_image(
                moving,
                dims.into(),
                &p2.z,
                &p2.y,
                &p2.x,
                WarpInterpolation::Trilinear,
            ),
            final_cc,
            num_iterations: total_iter,
        })
    }
}
