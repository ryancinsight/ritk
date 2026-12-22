//! Unit-typing and SI attenuation parity tests for `DiffusionWeighting`.

use aequitas::systems::si::quantities::MassDiffusivity;

use crate::{diffusivity_from_mm2_per_s, diffusivity_in_mm2_per_s, DiffusionWeighting};

#[test]
fn attenuation_exponent_matches_reference_isotropic_signal() {
    let b = DiffusionWeighting::from_seconds_per_square_millimeter(1_000.0)
        .expect("finite nonnegative b-value");
    let d_iso: MassDiffusivity<f64> = diffusivity_from_mm2_per_s(3.0e-3);

    let bd = *b.attenuation_exponent(d_iso).as_base();
    assert!((bd - 3.0).abs() < 1.0e-15, "b*D = {bd}");

    let signal = (-bd).exp();
    let expected = 0.049_787_068_367_863_944;
    assert!(
        (signal - expected).abs() < 1.0e-15,
        "got {signal}, expected {expected}"
    );
}

#[test]
fn diffusivity_mm2_per_s_round_trips_through_si_base() {
    for value in [0.0, 1.0e-5, 3.0e-4, 1.7e-3, 3.0e-3, 3.2e-3] {
        let d = diffusivity_from_mm2_per_s(value);
        assert!(
            (*d.as_base() - value * 1.0e-6).abs() <= 1.0e-21,
            "SI base mismatch for {value}: {}",
            d.as_base()
        );
        let round_tripped = diffusivity_in_mm2_per_s(d);
        assert!(
            (round_tripped - value).abs() <= 1.0e-18,
            "round-trip mismatch for {value}: {round_tripped}"
        );
    }
}
