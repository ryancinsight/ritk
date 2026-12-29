//! The NODDI fit stays inside its limits and finds the best model there.

use coeus_optim::LeastSquaresProblem;

use super::fit::PARAMETERS;
use super::tests::{default_config, default_scheme, noddi_signals, z_dir};
use super::*;

/// Signals of one fibre with the diffusion tensor `(d_∥, d_⊥)` in mm²/s, which NODDI
/// can only approximate.
fn tensor_signals(scheme: &GradientScheme, axis: [f64; 3], [along, across]: [f64; 2]) -> Vec<f64> {
    let signal = |entry: &ritk_diffusion_scheme::GradientDirection| {
        let b = entry.weighting().seconds_per_square_millimeter();
        let cosine = dot3(entry.direction().to_array(), axis);
        1000.0 * (-b * (across + (along - across) * cosine * cosine)).exp()
    };
    scheme.directions().iter().map(signal).collect()
}

fn problem(scheme: &GradientScheme, signals: &[f64], axis: [f64; 3]) -> NoddiProblem {
    let weighted = scheme.directions().iter().zip(signals);
    let weighted = weighted.filter(|(entry, _)| !entry.weighting().is_unweighted());
    let samples = weighted.map(|(entry, signal)| {
        let exponent = |d| *entry.weighting().attenuation_exponent(d).as_base();
        Sample {
            gradient: entry.direction().to_array(),
            b_d_parallel: exponent(d_parallel()),
            water: (-exponent(d_iso())).exp(),
            signal: signal / 1000.0,
        }
    });
    NoddiProblem::new(samples.collect(), axis)
}

#[test]
fn slopes_match_differences_with_free_and_with_limited_water() {
    let scheme = default_scheme();
    // The first gradient lies nearly along the axis, where the slope by the angle is
    // a quotient of vanishing terms.
    let axis = scheme.directions()[4].direction().to_array();
    for (signals, water, last) in [
        (
            noddi_signals(&scheme, 1000.0, 0.6, 0.3, 0.2, axis),
            0.05..0.95,
            [0.7, 0.3, 0.02, 0.1],
        ),
        (
            tensor_signals(&scheme, axis, [1.7e-3, 0.3e-3]),
            0.0..1e-9,
            [0.45, 0.03, 0.02, 0.1],
        ),
    ] {
        let problem = problem(&scheme, &signals, axis);
        for at in [[0.5, 0.1, 0.0, 0.0], [0.35, 0.006, 0.1, -0.2], last] {
            let share = problem.free_water(&at);
            assert!(water.contains(&share), "{at:?}: {share}");
            let count = problem.residual_count();
            let mut slopes = vec![0.0; count * PARAMETERS];
            problem.jacobian(&at, &mut slopes).expect("finite model");
            for column in 0..PARAMETERS {
                const STEP: f64 = 1e-6;
                let residuals = |sign: f64| {
                    let mut moved = at;
                    moved[column] += sign * STEP;
                    let mut residuals = vec![0.0; count];
                    problem.residuals(&moved, &mut residuals).expect("finite");
                    residuals
                };
                for (row, (ahead, behind)) in residuals(1.0).iter().zip(residuals(-1.0)).enumerate()
                {
                    let expected = (ahead - behind) / (2.0 * STEP);
                    let got = slopes[row * PARAMETERS + column];
                    assert!(
                        (got - expected).abs() < 1e-5,
                        "{at:?} [{row}, {column}]: {got} {expected}"
                    );
                }
            }
        }
    }
}

/// The fit used to run without limits and clamp its result. Here that gave a
/// negative share of free water and a neurite density of 0.29. SciPy's bounded
/// solver finds 0.4599 from each of 30 starts, on the same model with an 80 × 48
/// point rule.
#[test]
fn a_tensor_is_fitted_inside_the_limits() {
    let scheme = default_scheme();
    let signals = tensor_signals(&scheme, z_dir(), [1.7e-3, 0.3e-3]);
    let fit = estimate_noddi(&scheme, &signals, &default_config()).expect("fit");
    assert!(fit.converged());
    assert_eq!(fit.f_iso(), 0.0);
    // What is reported is what was fitted.
    let misfit = |(entry, signal): (&ritk_diffusion_scheme::GradientDirection, &f64)| {
        let weighting = entry.weighting();
        (fit.predict_signal_weighted(entry.direction().to_array(), weighting) - signal).powi(2)
    };
    let misfit = scheme
        .directions()
        .iter()
        .zip(&signals)
        .map(misfit)
        .sum::<f64>()
        .sqrt();
    assert!((misfit - fit.residual_norm()).abs() < 1e-6 * misfit);
}

#[test]
fn no_other_start_finds_a_better_fit() {
    let scheme = default_scheme();
    let config = default_config();
    let axis = [0.48, 0.6, 0.64];
    let mut cases: Vec<_> = [[1.9e-3, 0.7e-3], [1.7e-3, 0.3e-3], [1.3e-3, 0.1e-3]]
        .map(|tensor| tensor_signals(&scheme, axis, tensor))
        .to_vec();
    for [f_intra, f_iso, odi] in [
        [0.05, 0.6, 0.8],
        [0.97, 0.0, 0.03],
        [0.4, 0.0, 0.35],
        [0.9, 0.8, 0.1],
    ] {
        let mut signals = noddi_signals(&scheme, 1000.0, f_intra, f_iso, odi, axis);
        // A disturbance of 4 % of S₀.
        for (index, signal) in signals.iter_mut().enumerate() {
            *signal = (*signal + 40.0 * (index as f64 * 2.4).sin()).max(1.0);
        }
        signals[..4].fill(1000.0);
        cases.push(signals);
    }
    for (case, signals) in cases.iter().enumerate() {
        let fit = estimate_noddi(&scheme, signals, &config).expect("fit");
        let cost = 0.5 * (fit.residual_norm() / 1000.0).powi(2);
        let problem = problem(&scheme, signals, fit.principal_direction());
        for f_intra in [0.1, 0.5, 0.9] {
            for odi in [0.02, 0.1, 0.4, 0.8] {
                let other =
                    levenberg_marquardt(&problem, &[f_intra, odi, 0.0, 0.0], config.lm_config())
                        .expect("solvable");
                assert!(
                    cost <= other.cost * (1.0 + 1e-4),
                    "case {case}: {cost} against {}",
                    other.cost
                );
            }
        }
    }
}

#[test]
fn the_fit_does_not_depend_on_the_unit_of_the_signal() {
    let scheme = default_scheme();
    let signals = tensor_signals(&scheme, z_dir(), [1.7e-3, 0.3e-3]);
    let faint: Vec<_> = signals.iter().map(|signal| signal * 1e-9).collect();
    let config = default_config();
    let fit = |signals: &[f64]| estimate_noddi(&scheme, signals, &config).expect("fit");
    let (fit, faint) = (fit(&signals), fit(&faint));
    assert!(
        (fit.ndi() - faint.ndi()).abs() < 1e-6,
        "{} {}",
        fit.ndi(),
        faint.ndi()
    );
    assert!(
        (fit.odi() - faint.odi()).abs() < 1e-6,
        "{} {}",
        fit.odi(),
        faint.odi()
    );
}
