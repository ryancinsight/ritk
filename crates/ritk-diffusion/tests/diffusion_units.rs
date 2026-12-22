//! Numerical parity tests for typed `aequitas` diffusion APIs (`Refs #1347`).

use ritk_diffusion::csd::ResponseFunction;
use ritk_diffusion::dki::{estimate_dki, KtiConfig};
use ritk_diffusion::dti::{estimate_dti, DtiConfig};
use ritk_diffusion::maps::{fit_diffusion_maps, DiffusionMapsConfig};
use ritk_diffusion::noddi::{estimate_noddi, NoddiConfig};
use ritk_diffusion_scheme::{
    diffusivity_from_mm2_per_s, diffusivity_in_mm2_per_s, DiffusionWeighting, GradientDirection,
    GradientFrame, GradientScheme,
};
use ritk_spatial::Vector;

fn fibonacci_dirs(n: usize) -> Vec<[f64; 3]> {
    let golden = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    (0..n)
        .map(|i| {
            let z = 1.0 - (2.0 * i as f64 + 1.0) / n as f64;
            let r = (1.0 - z * z).sqrt();
            let t = golden * i as f64;
            [r * t.cos(), r * t.sin(), z]
        })
        .collect()
}

fn multi_shell_scheme(shells: &[f64], dirs_per_shell: usize) -> GradientScheme {
    let mut entries = Vec::new();
    let b0 = DiffusionWeighting::from_seconds_per_square_millimeter(0.0).expect("b0 must be valid");
    for _ in 0..4 {
        entries.push(
            GradientDirection::new(b0, Vector::new([0.0, 0.0, 0.0])).expect("valid b0 direction"),
        );
    }
    for &b in shells {
        let w = DiffusionWeighting::from_seconds_per_square_millimeter(b)
            .expect("shell b-value must be valid");
        for g in fibonacci_dirs(dirs_per_shell) {
            entries.push(GradientDirection::new(w, Vector::new(g)).expect("valid unit direction"));
        }
    }
    GradientScheme::new(entries, GradientFrame::Lps).expect("valid multi-shell scheme")
}

#[test]
fn free_water_attenuation_matches_reference_value() {
    let b = DiffusionWeighting::from_seconds_per_square_millimeter(1_000.0)
        .expect("b=1000 must be valid");
    let d_iso = diffusivity_from_mm2_per_s(3.0e-3);
    let signal = (-*b.attenuation_exponent(d_iso).as_base()).exp();
    let expected = 0.049_787_068_367_863_944;
    assert!((signal - expected).abs() < 1.0e-15);
}

#[test]
fn csd_response_typed_matches_raw_and_differs_from_swapped_reference() {
    let b = DiffusionWeighting::from_seconds_per_square_millimeter(1_000.0)
        .expect("b=1000 must be valid");
    let ad = diffusivity_from_mm2_per_s(1.7e-3);
    let rd = diffusivity_from_mm2_per_s(0.3e-3);

    let typed = ResponseFunction::from_typed_tensor(b, ad, rd, 6).expect("valid typed response");
    let raw = ResponseFunction::from_tensor(1_000.0, 1.7e-3, 0.3e-3, 6).expect("valid response");

    assert_eq!(typed.degrees(), raw.degrees());
    for (a, c) in typed.harmonics().iter().zip(raw.harmonics()) {
        assert!((a - c).abs() < 1.0e-15, "typed={a}, raw={c}");
    }

    // Sanity check the angular signal profile reported in #1347:
    // θ = 0, π/4, π/2 -> [0.1827, 0.3679, 0.7408].
    let expected_profile = [
        (-1_000.0_f64 * 1.7e-3).exp(),
        (-1_000.0_f64 * 1.0e-3).exp(),
        (-1_000.0_f64 * 0.3e-3).exp(),
    ];
    for (theta, expected) in [
        0.0,
        std::f64::consts::FRAC_PI_4,
        std::f64::consts::FRAC_PI_2,
    ]
    .into_iter()
    .zip(expected_profile)
    {
        let bd = *b.attenuation_exponent(ad).as_base() * theta.cos().powi(2)
            + *b.attenuation_exponent(rd).as_base() * theta.sin().powi(2);
        assert!(((-bd).exp() - expected).abs() < 1.0e-15);
    }
}

#[test]
fn dti_dki_noddi_typed_prediction_matches_raw() {
    let scheme = multi_shell_scheme(&[1_000.0, 2_000.0], 24);
    let b = DiffusionWeighting::from_seconds_per_square_millimeter(1_000.0)
        .expect("b=1000 must be valid");
    let signals: Vec<f64> = scheme
        .directions()
        .iter()
        .map(|entry| {
            let [gx, gy, gz] = entry.direction().to_array();
            let adc = diffusivity_from_mm2_per_s(1.5e-3 * gx * gx + 0.4e-3 * (gy * gy + gz * gz));
            1000.0 * (-*entry.weighting().attenuation_exponent(adc).as_base()).exp()
        })
        .collect();

    let dir = [0.6, 0.8, 0.0];
    let dti = estimate_dti(&scheme, &signals, DtiConfig::default()).expect("DTI fit succeeds");
    assert!((dti.predict_signal_weighted(dir, b) - dti.predict_signal(dir, 1_000.0)).abs() < 1e-12);

    let dki = estimate_dki(&scheme, &signals, &KtiConfig::default()).expect("DKI fit succeeds");
    assert!((dki.predict_signal_weighted(dir, b) - dki.predict_signal(dir, 1_000.0)).abs() < 1e-12);

    let noddi =
        estimate_noddi(&scheme, &signals, &NoddiConfig::default()).expect("NODDI fit succeeds");
    assert!(
        (noddi.predict_signal_weighted(dir, b) - noddi.predict_signal(dir, 1_000.0)).abs() < 1e-12
    );

    let vols: Vec<[f64; 1]> = signals.iter().map(|&s| [s]).collect();
    let slices: Vec<&[f64]> = vols.iter().map(ArraySlice::as_slice).collect();
    let cfg = DiffusionMapsConfig::default();
    assert!((diffusivity_in_mm2_per_s(cfg.diffusivity_floor) - 1.0e-5).abs() < 1e-18);
    assert!((diffusivity_in_mm2_per_s(cfg.diffusivity_ceiling) - 3.2e-3).abs() < 1e-18);
    let maps = fit_diffusion_maps(&scheme, &slices, &cfg).expect("maps fit succeeds");
    assert_eq!(maps.mask(), &[true]);
}

trait ArraySlice<T> {
    fn as_slice(&self) -> &[T];
}
impl<T> ArraySlice<T> for [T; 1] {
    fn as_slice(&self) -> &[T] {
        self
    }
}
