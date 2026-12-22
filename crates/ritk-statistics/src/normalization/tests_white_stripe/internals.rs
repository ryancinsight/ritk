use super::super::{
    compute_white_stripe, empirical_cdf_rank, find_mode_in_range, silverman_bandwidth, MriContrast,
    WhiteStripeConfig,
};

#[test]
fn stripe_selection_uses_type7_boundaries() {
    let result = compute_white_stripe(
        &[1.0, 2.0, 3.0, 4.0],
        None,
        &WhiteStripeConfig {
            contrast: MriContrast::T1,
            width: 0.475,
            num_bins: 31,
            bandwidth: Some(0.02),
        },
    );
    // The rightmost KDE mode is 4; continuity-corrected p_wm is 7/8.
    // p_lo = .4 gives the type 7 bound 2.2, so only 3 and 4 form the stripe.
    // A floor-rank or type 1 bound would be 2 and incorrectly admit voxel 2.
    assert_eq!(result.wm_peak, 4.0);
    assert_eq!(result.stripe_size, 2);
    assert_eq!(result.mu, 3.5);
    assert_eq!(result.sigma, 0.5);
    assert!((result.normalized[2] + 1.0).abs() < 1e-6);
    assert!((result.normalized[3] - 1.0).abs() < 1e-6);
}

#[test]
fn silverman_bandwidth_uses_type7_iqr() {
    // R/NumPy type 7: Q1=.75, Q3=26.5; this IQR controls bandwidth.
    // Type 1 IQR=2 and floor-rank IQR=99 would both produce different h.
    let expected = 0.9 * (25.75 / 1.34) * 4.0_f64.powf(-0.2);
    assert!((silverman_bandwidth(&[0.0, 1.0, 2.0, 100.0]) - expected).abs() < 1e-12);
}

// ── Internal: silverman_bandwidth ─────────────────────────────────────

#[test]
fn test_silverman_bandwidth_positive() {
    let sorted: Vec<f64> = (0..100).map(|i| i as f64 / 100.0).collect();
    let bw = silverman_bandwidth(&sorted);
    assert!(bw > 0.0, "Silverman bandwidth must be > 0, got {bw}");
}

#[test]
fn test_silverman_bandwidth_constant_data() {
    let sorted = vec![5.0; 100];
    let bw = silverman_bandwidth(&sorted);
    // Constant data: sigma=0, IQR=0. Fallback must produce a finite positive value.
    assert!(
        bw > 0.0 && bw.is_finite(),
        "Silverman bandwidth for constant data must be finite positive, got {bw}"
    );
}

// ── Internal: empirical_cdf_rank ──────────────────────────────────────

#[test]
fn test_empirical_cdf_rank_basic() {
    let sorted = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    // Value 3.0: 3 values ≤ 3.0, so rank = (3 - 0.5) / 5 = 0.5.
    let rank = empirical_cdf_rank(&sorted, 3.0);
    assert!(
        (rank - 0.5).abs() < 1e-10,
        "CDF rank of median must be 0.5, got {rank}"
    );

    let rank_lo = empirical_cdf_rank(&sorted, 0.0);
    assert!(
        rank_lo < 0.1,
        "CDF rank below all values must be near 0, got {rank_lo}"
    );

    // Value above all: 5 values ≤ 6.0 → rank = (5 - 0.5) / 5 = 0.9.
    let rank_hi = empirical_cdf_rank(&sorted, 6.0);
    assert!(
        rank_hi > 0.8,
        "CDF rank above all values must be near 1, got {rank_hi}"
    );
}

// ── Internal: find_mode_in_range ──────────────────────────────────────

#[test]
fn test_find_mode_in_range_basic() {
    let grid = vec![0.0, 0.25, 0.5, 0.75, 1.0];
    let density = vec![0.1, 0.2, 0.8, 0.5, 0.3];

    let mode = find_mode_in_range(&grid, &density, 0.0, 1.0);
    assert!(
        (mode - 0.5).abs() < 1e-10,
        "full range mode must be 0.5, got {mode}"
    );

    let mode_upper = find_mode_in_range(&grid, &density, 0.6, 1.0);
    assert!(
        (mode_upper - 0.75).abs() < 1e-10,
        "upper range mode must be 0.75, got {mode_upper}"
    );
}
