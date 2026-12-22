//! Acquisition eligibility and the boundary between DKI and DTI.

use super::*;

// ── Multi-shell requirement ───────────────────────────────────────────────────

#[test]
fn rejects_single_shell_even_with_30_directions() {
    let scheme = multi_shell_scheme(4, 30, &[2000.0]);
    let (d_true, w_true) = single_fibre_truth();
    let signals = dki_signals(&scheme, 1000.0, &d_true, &w_true);
    let error = estimate_dki(&scheme, &signals, &default_config()).unwrap_err();
    assert!(
        matches!(error, KtiError::UnidentifiableScheme { diagnostics }
        if diagnostics.rank == 15 && diagnostics.eligibility == DkiEligibility::SingleShell)
    );
    // DKI refusal does not alter the scheme, and DTI remains explicitly available.
    let dti = dti::estimate_dti(
        &scheme,
        &signals,
        DtiConfig::new(default_config().b0_threshold()),
    )
    .expect("single-shell DTI remains available");
    assert!((dti.baseline_signal() - 1000.0).abs() < 1e-10);
    // Positive axial kurtosis reduces apparent single-shell diffusivity.
    let true_md = (d_true[0] + d_true[1] + d_true[2]) / 3.0;
    assert!(dti.md() > d_true[0] && dti.md() < true_md);
    let gaussian = dki_signals(&scheme, 1000.0, &d_true, &[0.0; 15]);
    let fit = dti::estimate_dti(
        &scheme,
        &gaussian,
        DtiConfig::new(default_config().b0_threshold()),
    )
    .expect("Gaussian single-shell DTI");
    for (actual, expected) in fit.elements().iter().zip(d_true) {
        assert!((actual - expected).abs() < 1e-10);
    }
}

#[test]
fn shell_jitter_does_not_establish_dki_eligibility() {
    let scheme = multi_shell_scheme(4, 30, &[995.0, 1000.0, 1005.0]);
    let report = diagnose_dki_scheme(&scheme, default_config().b0_threshold()).unwrap();
    assert_eq!(report.eligibility, DkiEligibility::SingleShell);
    assert_eq!(report.rank, 21); // numerical rank alone is not a protocol qualification
}

#[test]
fn effective_shell_boundary_is_inclusive() {
    for (low, expected) in [(980.0, true), (979.99, false), (980.01, true)] {
        let scheme = multi_shell_scheme(4, 30, &[low, 1000.0]);
        let report = diagnose_dki_scheme(&scheme, default_config().b0_threshold()).unwrap();
        assert_eq!(report.eligibility == DkiEligibility::SingleShell, expected);
    }
}

#[test]
fn deficient_and_ill_conditioned_multishell_are_distinct() {
    let make_scheme = |z_scale: f64| {
        let source = default_scheme();
        let entries = source
            .directions()
            .iter()
            .map(|entry| {
                if entry.weighting().is_unweighted() {
                    return *entry;
                }
                let [x, y, z] = entry.direction().to_array();
                let g = [x, y, z * z_scale];
                let norm = g.iter().map(|v| v * v).sum::<f64>().sqrt();
                GradientDirection::new(entry.weighting(), Vector::new(g.map(|v| v / norm))).unwrap()
            })
            .collect();
        GradientScheme::new(entries, source.frame()).unwrap()
    };
    let planar = diagnose_dki_scheme(&make_scheme(0.0), default_config().b0_threshold()).unwrap();
    assert_eq!(planar.eligibility, DkiEligibility::RankDeficient);
    assert!(planar.rank < 21);
    let weak = diagnose_dki_scheme(&make_scheme(0.03), default_config().b0_threshold()).unwrap();
    assert_eq!(weak.rank, 21);
    assert_eq!(weak.eligibility, DkiEligibility::IllConditioned);
    let under = multi_shell_scheme(4, 8, &[1000.0, 2500.0]);
    let report = diagnose_dki_scheme(&under, default_config().b0_threshold()).unwrap();
    assert!(report.rank <= 16);
    assert!(report.condition_number.is_none());
}

#[test]
fn independent_axisymmetric_roundtrip_with_prepared_scheme() {
    let scheme = default_scheme();
    let config = default_config();
    let prepared = PreparedDki::new(&scheme, &config).unwrap();
    assert_eq!(prepared.diagnostics().rank, 21);
    let (perp, para, c0, c1) = (0.0004, 0.0017, 0.2, 0.65);
    let md = (2.0 * perp + para) / 3.0;
    // Direct axial scalar model (not the production W multiplicity table).
    let signal: Vec<f64> = scheme
        .directions()
        .iter()
        .map(|entry| {
            let b = entry.weighting().seconds_per_square_millimeter();
            let z = entry.direction().to_array()[2];
            let d = perp + (para - perp) * z * z;
            1000.0 * (-b * d + b * b * md * md * (c0 + c1 * z.powi(4)) / 6.0).exp()
        })
        .collect();
    let fit = prepared.fit(&signal).unwrap();
    assert!(fit.converged());
    assert_eq!(fit.scheme_diagnostics(), prepared.diagnostics());
    assert!((fit.md() - md).abs() < 1e-7);
    let ak = (md / para).powi(2) * (c0 + c1);
    let rk = (md / perp).powi(2) * c0;
    let mk = (0..10_000)
        .map(|i| {
            let z = (f64::from(i) + 0.5) / 10_000.0;
            (md / (perp + (para - perp) * z * z)).powi(2) * (c0 + c1 * z.powi(4))
        })
        .sum::<f64>()
        / 10_000.0;
    assert!((fit.ak() - ak).abs() < 1e-3);
    assert!((fit.rk() - rk).abs() < 1e-3);
    assert!((fit.mk() - mk).abs() < 1e-3);
    let one = estimate_dki(&scheme, &signal, &config).unwrap();
    assert_eq!(fit.elements_d(), one.elements_d());
    assert_eq!(fit.elements_w(), one.elements_w());
}

#[test]
fn acquisition_diagnostics_are_invariant_to_frame_rotation_and_order() {
    let scheme = default_scheme();
    let threshold = default_config().b0_threshold();
    let before = diagnose_dki_scheme(&scheme, threshold).unwrap();
    let rotated = scheme.reorient(rotation_y(0.73)).unwrap();
    let reversed = GradientScheme::new(
        rotated.directions().iter().rev().copied().collect(),
        rotated.frame(),
    )
    .unwrap();
    let after = diagnose_dki_scheme(&reversed, threshold).unwrap();
    assert_eq!(before.rank, after.rank);
    assert_eq!(before.eligibility, after.eligibility);
    assert!(
        (before.condition_number.unwrap() / after.condition_number.unwrap() - 1.0).abs() < 1e-10
    );
}

#[test]
fn duplicate_antipodal_rows_cannot_add_independent_parameters() {
    let scheme = multi_shell_scheme(4, 5, &[1000.0, 2500.0]);
    let mut entries = scheme.directions().to_vec();
    for _ in 0..4 {
        entries.extend(
            scheme
                .directions()
                .iter()
                .filter(|e| !e.weighting().is_unweighted())
                .map(|e| {
                    GradientDirection::new(
                        e.weighting(),
                        Vector::new(e.direction().to_array().map(|x| -x)),
                    )
                    .unwrap()
                }),
        );
    }
    let repeated = GradientScheme::new(entries, scheme.frame()).unwrap();
    let report = diagnose_dki_scheme(&repeated, default_config().b0_threshold()).unwrap();
    assert!(report.weighted_count > 21);
    assert!(report.rank <= 10);
    assert!(report.condition_number.is_none());
}

#[test]
fn missing_reference_is_not_misclassified_as_rank_deficiency() {
    let scheme = multi_shell_scheme(0, 30, &[1000.0, 2500.0]);
    assert!(matches!(
        diagnose_dki_scheme(&scheme, default_config().b0_threshold()),
        Err(KtiError::NoB0Volumes)
    ));
}
