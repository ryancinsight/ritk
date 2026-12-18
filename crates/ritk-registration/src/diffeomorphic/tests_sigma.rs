//! `sigma_smooth` validation shared by every SyN engine (#1618).
//!
//! Each engine used to gate field smoothing with `sigma_smooth > 0.0`, which is
//! false for `NaN`, so `NaN` silently disabled regularisation and a negative σ
//! was accepted. All of them now route σ through
//! `GaussianSigma::try_optional`: `±0` disables smoothing, anything negative or
//! not finite is `InvalidConfiguration`.

use super::multires_syn::InverseConsistency;
use super::{
    BSplineSyNConfig, BSplineSyNRegistration, MultiResSyNConfig, MultiResSyNRegistration,
    SyNConfig, SyNRegistration,
};
use crate::atlas::{AtlasConfig, AtlasRegistration};
use crate::deformable_field_ops::CpuFieldSmoother;
use crate::error::RegistrationError;

const DIMS: [usize; 3] = [4, 4, 4];
const INVALID: [f64; 4] = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0];

fn image() -> Vec<f32> {
    (0..64).map(|i| (i % 7) as f32).collect()
}

fn is_sigma_error<T>(result: Result<T, RegistrationError>) -> bool {
    matches!(result, Err(RegistrationError::InvalidConfiguration(ref m)) if m.contains("sigma_smooth"))
}

fn syn(sigma: f64) -> SyNRegistration {
    SyNRegistration::new(SyNConfig {
        max_iterations: 1,
        sigma_smooth: sigma,
        cc_window_radius: 1,
        ..Default::default()
    })
}

fn multires(sigma: f64) -> MultiResSyNConfig {
    MultiResSyNConfig {
        num_levels: 1,
        iterations_per_level: vec![1],
        sigma_smooth: sigma,
        convergence_threshold: 1e-6,
        convergence_window: 3,
        n_squarings: 2,
        cc_window_radius: 1,
        enforce_inverse_consistency: InverseConsistency::Relaxed,
        gradient_step: 0.25,
    }
}

fn bspline(sigma: f64) -> BSplineSyNRegistration {
    BSplineSyNRegistration::new(BSplineSyNConfig {
        max_iterations: 1,
        control_spacing: [2, 2, 2],
        sigma_smooth: sigma,
        convergence_threshold: 1e-6,
        convergence_window: 3,
        n_squarings: 2,
        cc_window_radius: 1,
        regularization_weight: 0.01,
        gradient_step: 0.25,
    })
}

#[test]
fn greedy_syn_rejects_invalid_sigma_smooth() {
    let img = image();
    for sigma in INVALID {
        assert!(
            is_sigma_error(syn(sigma).register(&img, &img, DIMS, [1.0; 3])),
            "{sigma}"
        );
        let mut smoother = CpuFieldSmoother::new(DIMS, 1.0);
        let with = syn(sigma).register_with(&img, &img, DIMS, [1.0; 3], &mut smoother);
        assert!(is_sigma_error(with), "register_with {sigma}");
    }
    for sigma in [0.0, -0.0] {
        assert!(
            syn(sigma).register(&img, &img, DIMS, [1.0; 3]).is_ok(),
            "{sigma}"
        );
    }
}

#[test]
fn multires_syn_rejects_invalid_sigma_smooth() {
    let img = image();
    for sigma in INVALID {
        let reg = MultiResSyNRegistration::new(multires(sigma));
        assert!(
            is_sigma_error(reg.register(&img, &img, DIMS, [1.0; 3])),
            "{sigma}"
        );
        let mut factory = |dims: [usize; 3]| CpuFieldSmoother::new(dims, 1.0);
        let with = reg.register_with(&img, &img, DIMS, [1.0; 3], &mut factory);
        assert!(is_sigma_error(with), "register_with {sigma}");
    }
    let reg = MultiResSyNRegistration::new(multires(0.0));
    assert!(reg.register(&img, &img, DIMS, [1.0; 3]).is_ok());
}

#[test]
fn bspline_syn_rejects_invalid_sigma_smooth() {
    let img = image();
    for sigma in INVALID {
        assert!(
            is_sigma_error(bspline(sigma).register(&img, &img, DIMS, [1.0; 3])),
            "{sigma}"
        );
    }
    assert!(bspline(0.0).register(&img, &img, DIMS, [1.0; 3]).is_ok());
}

#[test]
fn atlas_rejects_invalid_syn_sigma_smooth() {
    let img = image();
    for sigma in INVALID {
        let atlas = AtlasRegistration::new(AtlasConfig {
            max_iterations: 1,
            convergence_threshold: 1e-3,
            syn_config: multires(sigma),
        });
        let result = atlas.build_atlas(&[img.as_slice(), img.as_slice()], DIMS, [1.0; 3]);
        assert!(is_sigma_error(result), "{sigma}");
    }
}
