//! Parzen kernels, axis layouts and the Mattes estimator against independent
//! references (closed form, brute force over the centred cubic B-spline, and
//! finite differences).

use crate::information::parzen::{
    cubic_bspline_weight_derivatives, cubic_bspline_weights, ParzenAxis, ParzenJointHistogram,
    ParzenWindow,
};
use crate::information::{
    mutual_information_mattes, mutual_information_mattes_with_derivative, mutual_information_parzen,
};

/// Centred cubic B-spline `β³(x)` in its textbook piecewise form (Unser 1999,
/// eq. 5) — written independently of the production tap polynomials.
fn beta3(x: f64) -> f64 {
    let a = x.abs();
    if a < 1.0 {
        2.0 / 3.0 - a * a + 0.5 * a * a * a
    } else if a < 2.0 {
        (2.0 - a).powi(3) / 6.0
    } else {
        0.0
    }
}

fn unit_samples(count: usize) -> impl Iterator<Item = f64> {
    (0..=count).map(move |i| i as f64 / count as f64)
}

#[test]
fn cubic_weights_are_a_non_negative_partition_of_unity_matching_beta3() {
    for u in unit_samples(64) {
        let weights = cubic_bspline_weights(u);
        let sum: f64 = weights.iter().sum();
        assert!((sum - 1.0).abs() <= 4.0 * f64::EPSILON, "Σw({u}) = {sum}");
        for (r, &w) in weights.iter().enumerate() {
            assert!(w >= 0.0);
            let reference = beta3(r as f64 - 1.0 - u);
            assert!(
                (w - reference).abs() < 1e-15,
                "tap {r} at u={u}: {w} vs {reference}"
            );
        }
        let derivative_sum: f64 = cubic_bspline_weight_derivatives(u).iter().sum();
        assert!(derivative_sum.abs() <= 8.0 * f64::EPSILON);
    }
    // f32 instance of the same generic kernel.
    let sum: f32 = cubic_bspline_weights(0.3_f32).iter().sum();
    assert!((sum - 1.0).abs() <= 4.0 * f32::EPSILON);
}

/// Central differences of a cubic have truncation error `h²/6·|w'''| ≤ h²/6`
/// (`|w'''| = 1` for every tap); at `h = 1e-5` that is 2e-11, and rounding
/// adds `ε/h ≈ 2e-11`.
#[test]
fn cubic_weight_derivatives_match_finite_differences() {
    let h = 1e-5;
    for u in unit_samples(32) {
        let analytic = cubic_bspline_weight_derivatives(u);
        let forward = cubic_bspline_weights(u + h);
        let backward = cubic_bspline_weights(u - h);
        for r in 0..4 {
            let fd = (forward[r] - backward[r]) / (2.0 * h);
            assert!(
                (analytic[r] - fd).abs() < 1e-9,
                "tap {r} at u={u}: {} vs {fd}",
                analytic[r]
            );
        }
    }
}

/// The value-only path places the same bins and weights as `taps`, with the
/// derivatives left zero, for every window and for clamped samples.
#[test]
fn weights_match_taps_without_derivatives() {
    for window in [
        ParzenWindow::NearestBin,
        ParzenWindow::LinearBin,
        ParzenWindow::BoxBSpline,
        ParzenWindow::CubicBSpline,
    ] {
        let axis = ParzenAxis::new(window, 12, -3.0, 5.0).expect("valid Parzen input");
        for value in [
            -4.0,
            -3.0,
            -1.7,
            0.0,
            0.25,
            2.5,
            4.99,
            5.0,
            9.0,
            f64::INFINITY,
        ] {
            let full = axis.taps(value);
            let value_only = axis.weights(value);
            assert_eq!(
                (value_only.first, value_only.len, value_only.weights),
                (full.first, full.len, full.weights),
                "{window:?} at {value}"
            );
            assert_eq!(value_only.derivatives, [0.0; 4], "{window:?} at {value}");
        }
    }
}

#[test]
fn mattes_axis_follows_the_itk_padded_layout() {
    // 10 bins over [0, 6]: Δ = 6/(10 − 4) = 1, term = v + 2.
    let cubic =
        ParzenAxis::new(ParzenWindow::CubicBSpline, 10, 0.0, 6.0).expect("valid Parzen input");
    let taps = cubic.taps(2.25);
    assert_eq!((taps.first, taps.len), (3, 4));
    assert_eq!(taps.weights, cubic_bspline_weights(0.25));
    // At the maximum the term reaches bins − 2 and the index clamps to bins − 3.
    let top = cubic.taps(6.0);
    assert_eq!(top.first, 6);
    assert_eq!(top.weights, cubic_bspline_weights(1.0));
    assert!(top.first + top.len <= 10);
    let boxed =
        ParzenAxis::new(ParzenWindow::BoxBSpline, 10, 0.0, 6.0).expect("valid Parzen input");
    assert_eq!(boxed.taps(0.0).first, 2);
    assert_eq!(boxed.taps(5.5).first, 7);
    assert_eq!(
        boxed.taps(6.0).first,
        7,
        "the maximum shares the last box bin"
    );
    // A clamped sample has no derivative.
    assert_eq!(cubic.taps(-1.0).derivatives, [0.0; 4]);
    assert!(ParzenAxis::new(ParzenWindow::CubicBSpline, 4, 0.0, 1.0).is_err());
}

#[test]
fn linear_axis_conserves_mass_and_is_continuous() {
    let axis = ParzenAxis::new(ParzenWindow::LinearBin, 8, 0.0, 7.0).expect("valid Parzen input");
    for value in [0.0, 0.125, 2.5, 6.999, 7.0] {
        let mass: f64 = axis.taps(value).iter().map(|(_, w, _)| w).sum();
        assert_eq!(mass, 1.0);
    }
    let (left, right) = (axis.taps(2.5 - 1e-6), axis.taps(2.5 + 1e-6));
    assert_eq!(left.first, right.first);
    for r in 0..2 {
        assert!((left.weights[r] - right.weights[r]).abs() <= 2e-6 + 8.0 * f64::EPSILON);
    }
}

/// Two-level identical channels in 6 bins: Δ = 1/2, the levels sit at terms 2
/// and 4, so the fixed box bins are 2 and 3 and the moving cubic windows
/// `(1/6, 2/3, 1/6)` centred on bins 2 and 4 overlap in bin 3. Bins 1, 2 and
/// 4, 5 are each unique to one level and contribute `p ln 2`; bin 3 is shared
/// evenly and contributes nothing, so `I = 2 · (1/12 + 1/3) · ln 2 = (5/6) ln 2`.
#[test]
fn mattes_mi_of_two_level_identical_channels_matches_closed_form() {
    let a: Vec<f32> = (0..64).map(|i| (i % 2) as f32).collect();
    let mi = mutual_information_mattes(&a, &a, 6).expect("valid Parzen input");
    let expected = 5.0 / 6.0 * std::f64::consts::LN_2;
    assert!((mi - expected).abs() < 1e-14, "{mi} vs {expected}");
}

/// Brute-force Mattes MI: every sample is evaluated against every moving bin
/// with the textbook `β³`, and the fixed bin is recomputed from ITK's formula.
fn brute_force_mattes(fixed: &[f64], moving: &[f64], bins: usize) -> f64 {
    let layout = |values: &[f64]| {
        let lo = values.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let width = (hi - lo) / (bins - 4) as f64;
        (width, lo / width - 2.0)
    };
    let (fw, fmin) = layout(fixed);
    let (mw, mmin) = layout(moving);
    let n = fixed.len() as f64;
    let mut joint = vec![vec![0.0; bins]; bins];
    for (&f, &m) in fixed.iter().zip(moving) {
        let i = ((f / fw - fmin) as usize).clamp(2, bins - 3);
        let term = m / mw - mmin;
        for (j, cell) in joint[i].iter_mut().enumerate() {
            *cell += beta3(j as f64 - term) / n;
        }
    }
    let pf: Vec<f64> = joint.iter().map(|row| row.iter().sum()).collect();
    let pm: Vec<f64> = (0..bins)
        .map(|j| joint.iter().map(|row| row[j]).sum())
        .collect();
    let mut mi = 0.0;
    for i in 0..bins {
        for j in 0..bins {
            let p = joint[i][j];
            if p > 0.0 {
                mi += p * (p / (pf[i] * pm[j])).ln();
            }
        }
    }
    mi
}

fn correlated_pair(count: usize) -> (Vec<f64>, Vec<f64>) {
    // Deterministic, aperiodic intensities with a nonlinear dependence.
    let fixed: Vec<f64> = (0..count)
        .map(|i| ((i as f64 * 0.618_034).fract() * 200.0) - 50.0)
        .collect();
    let moving: Vec<f64> = fixed
        .iter()
        .enumerate()
        .map(|(i, &f)| (f / 40.0).sin() * 30.0 + (i as f64 * 0.414_214).fract() * 12.0)
        .collect();
    (fixed, moving)
}

#[test]
fn mattes_mi_matches_brute_force_reference() {
    let (fixed, moving) = correlated_pair(500);
    for bins in [5, 12, 32] {
        let mi = mutual_information_mattes(&fixed, &moving, bins).expect("valid Parzen input");
        let reference = brute_force_mattes(&fixed, &moving, bins);
        assert!(
            (mi - reference).abs() < 1e-12,
            "bins {bins}: {mi} vs {reference}"
        );
    }
    let self_mi = mutual_information_mattes(&fixed, &fixed, 32).expect("valid Parzen input");
    let self_reference = brute_force_mattes(&fixed, &fixed, 32);
    assert!((self_mi - self_reference).abs() < 1e-12);
}

#[test]
fn bilinear_estimator_remains_selectable() {
    let (fixed, moving) = correlated_pair(200);
    let bilinear = mutual_information_parzen(
        &fixed,
        &moving,
        16,
        ParzenWindow::LinearBin,
        ParzenWindow::LinearBin,
    )
    .expect("valid Parzen input");
    let mattes = mutual_information_mattes(&fixed, &moving, 16).expect("valid Parzen input");
    assert!(bilinear > 0.0 && mattes > 0.0);
    assert_ne!(bilinear, mattes);
}

/// The analytic gradient equals central differences of the metric for
/// interior samples (the axis intervals stay put because neither extreme
/// moves). The metric is `C²` in each moving sample, so the FD error is
/// `O(h²)`; `h = 1e-4` intensity units over a ~70-unit range keeps it near
/// 1e-12 against derivatives of order 1e-4.
#[test]
fn mattes_gradient_matches_finite_differences() {
    let (fixed, moving) = correlated_pair(300);
    let mut gradient = vec![0.0; moving.len()];
    let value = mutual_information_mattes_with_derivative(&fixed, &moving, 16, &mut gradient)
        .expect("valid Parzen input");
    assert_eq!(
        value,
        mutual_information_mattes(&fixed, &moving, 16).expect("valid Parzen input")
    );
    let (lo, hi) = moving
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| {
            (a.min(v), b.max(v))
        });
    let h = 1e-4;
    let mut checked = 0;
    for k in (0..moving.len()).step_by(7) {
        if moving[k] - h <= lo || moving[k] + h >= hi {
            continue;
        }
        let mut probe = moving.clone();
        probe[k] = moving[k] + h;
        let plus = mutual_information_mattes(&fixed, &probe, 16).expect("valid Parzen input");
        probe[k] = moving[k] - h;
        let minus = mutual_information_mattes(&fixed, &probe, 16).expect("valid Parzen input");
        let fd = (plus - minus) / (2.0 * h);
        assert!(
            (gradient[k] - fd).abs() <= 1e-8 * (1.0 + fd.abs()) + 1e-9,
            "sample {k}: analytic {} vs FD {fd}",
            gradient[k]
        );
        checked += 1;
    }
    assert!(checked > 30);
}

#[test]
fn histogram_entropies_agree_with_direct_mutual_information() {
    let (fixed, moving) = correlated_pair(400);
    let mut histogram = ParzenJointHistogram::new(
        ParzenAxis::new(ParzenWindow::BoxBSpline, 20, -50.0, 150.0).expect("valid Parzen input"),
        ParzenAxis::new(ParzenWindow::CubicBSpline, 20, -30.0, 42.0).expect("valid Parzen input"),
    )
    .expect("valid Parzen input");
    for (&f, &m) in fixed.iter().zip(&moving) {
        histogram.accumulate(f, m);
    }
    let h = histogram.entropies();
    assert!((h.fixed + h.moving - h.joint - histogram.mutual_information()).abs() < 1e-12);
}

#[test]
fn constant_axis_is_a_point_mass_for_every_window() {
    for window in [
        ParzenWindow::NearestBin,
        ParzenWindow::LinearBin,
        ParzenWindow::BoxBSpline,
        ParzenWindow::CubicBSpline,
    ] {
        let taps = ParzenAxis::new(window, 8, 3.0, 3.0)
            .expect("valid Parzen input")
            .taps(3.0);
        assert_eq!(
            (taps.len, taps.weights[0], taps.derivatives[0]),
            (1, 1.0, 0.0)
        );
    }
    let a: Vec<f32> = (0..64).map(|i| (i % 8) as f32).collect();
    assert_eq!(
        mutual_information_mattes(&a, &[3.0_f32; 64], 8).expect("valid Parzen input"),
        0.0
    );
}

#[test]
fn legacy_centres_use_one_fewer_grid_intervals_and_round_ties_up() {
    let linear = ParzenAxis::new(ParzenWindow::LinearBin, 5, -2.0, 2.0).expect("linear");
    let nearest = ParzenAxis::new(ParzenWindow::NearestBin, 5, -2.0, 2.0).expect("nearest");
    for (value, lower, upper, rounded) in [
        (-3.0, 0, 0.0, 0),
        (-1.5, 0, 0.5, 1),
        (0.0, 2, 0.0, 2),
        (0.25, 2, 0.25, 2),
        (2.0, 3, 1.0, 4),
        (3.0, 3, 1.0, 4),
    ] {
        let taps = linear.taps(value);
        assert_eq!((taps.first, taps.weights[1]), (lower, upper));
        assert_eq!(nearest.taps(value).first, rounded);
    }
}

#[test]
fn rounded_interval_width_does_not_change_half_bin_ties() {
    for (n, lo, hi, value, bin) in [(16, -1000., 1000., 0., 8), (6, 0., 1., 0.3, 2)] {
        let axis = ParzenAxis::new(ParzenWindow::NearestBin, n, lo, hi).expect("nearest");
        assert_eq!(axis.weights(value).first, bin);
    }
}
