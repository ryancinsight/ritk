//! Cubic B-spline tap weights against the centred kernel (#1632).
//!
//! `axis_taps` takes its weights from the shared
//! `ritk_statistics::information::parzen::cubic_bspline_weights`; these tests
//! pin them to `β³(c − tap)` written out independently.

/// Centred cubic B-spline `β³(x)` written out piecewise (Unser 1999), the
/// reference the shared tap kernel must reproduce.
fn centred_cubic_bspline(x: f64) -> f64 {
    let a = x.abs();
    if a < 1.0 {
        2.0 / 3.0 - a * a + 0.5 * a * a * a
    } else if a < 2.0 {
        (2.0 - a).powi(3) / 6.0
    } else {
        0.0
    }
}

/// `axis_taps` weights equal `β³(c − tap)` for taps `floor(c) − 1 ..= floor(c) + 2`,
/// across negative, integer and fractional coordinates.
#[test]
fn test_bspline_axis_taps_match_centred_kernel() {
    for c in [-2.75_f32, -1.0, -0.25, 0.0, 0.3, 1.5, 2.0, 3.999, 7.125] {
        let (offsets, weights) = super::flat::axis_taps(c, 8, 1);
        let first = c.floor() as i64 - 1;
        for (k, &w) in weights.iter().enumerate() {
            let tap = first + k as i64;
            let expected = centred_cubic_bspline(f64::from(c) - tap as f64);
            assert!(
                (f64::from(w) - expected).abs() < 1e-6,
                "c = {c}, tap {tap}: weight {w}, expected {expected}"
            );
        }
        assert!(
            offsets.iter().all(|&o| o < 8),
            "c = {c}: offsets {offsets:?}"
        );
    }
    // Integer coordinates hit the sampled kernel [1/6, 2/3, 1/6, 0] exactly.
    let (_, at_two) = super::flat::axis_taps(2.0, 8, 1);
    assert_eq!(at_two, [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0, 0.0]);
}

/// Coordinates with no representable tap (non-finite, or `|c| ≥ 2^63`) get
/// zero weights rather than NaN.
#[test]
fn test_bspline_axis_taps_unrepresentable_coordinates_have_zero_weight() {
    for c in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 1.0e30, -1.0e30] {
        let (offsets, weights) = super::flat::axis_taps(c, 5, 3);
        assert_eq!(weights, [0.0; 4], "c = {c}");
        assert!(
            offsets.iter().all(|&o| o < 15),
            "c = {c}: offsets {offsets:?}"
        );
    }
}

/// Beyond 2^24 the adjacent integer taps no longer all have distinct f32
/// representations. Computing their distances in f32 used to lose 1/3 mass.
#[test]
fn large_representable_coordinates_preserve_partition_of_unity() {
    for c in [16_777_218.0_f32, -16_777_218.0] {
        let (offsets, weights) = super::flat::axis_taps(c, 8, 1);
        assert!(offsets.iter().all(|&offset| offset < 8));
        assert_eq!(weights, [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0, 0.0]);
        assert_eq!(weights.iter().sum::<f32>(), 1.0);
    }
}
