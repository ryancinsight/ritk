//! Tests for the widened reductions (ritk#1176).

use super::{CoMoments, WideSum};

/// One term of 2²⁴ then 1000 ones: a sequential `f32` sum rounds every
/// `2²⁴ + 1` back to 2²⁴; the widened sum keeps them.
#[test]
fn wide_sum_keeps_small_terms_after_a_large_one() {
    let values: Vec<f32> = std::iter::once(16_777_216.0)
        .chain(std::iter::repeat_n(1.0, 1000))
        .collect();
    let sequential = values.iter().fold(0.0f32, |acc, &v| acc + v);
    assert_eq!(sequential, 16_777_216.0, "precondition: f32 drops the ones");

    let sum: WideSum = values.iter().copied().collect();
    assert_eq!(sum.total(), 16_777_216.0 + 1000.0);
    let mean: f32 = sum.mean(values.len());
    let expected = (16_777_216.0f64 + 1000.0) / 1001.0;
    assert!((f64::from(mean) - expected).abs() <= 1e-6 * expected);
}

#[test]
fn wide_sum_mean_of_empty_is_nan() {
    assert!(WideSum::new().mean::<f64>(0).is_nan());
}

/// Offset samples (mean 3000, spread 50) where the single-pass `f32` moments
/// cancel catastrophically: the shifted `f64` moments match a two-pass oracle
/// and the correlation stays in `[-1, 1]`.
#[test]
fn co_moments_match_two_pass_oracle_on_offset_samples() {
    let n = 1usize << 18;
    let a: Vec<f32> = (0..n)
        .map(|i| (3000.0 + 50.0 * (i as f64 * 0.37).sin()) as f32)
        .collect();
    let b: Vec<f32> = a
        .iter()
        .enumerate()
        .map(|(i, &v)| (f64::from(v) + 25.0 * (i as f64 * 0.11).cos()) as f32)
        .collect();
    let moments = CoMoments::of_pairs(&a, &b);
    assert_eq!(moments.count(), n);

    let mean = |x: &[f32]| x.iter().map(|&v| f64::from(v)).sum::<f64>() / n as f64;
    let (ma, mb) = (mean(&a), mean(&b));
    let (mut saa, mut sbb, mut sab) = (0.0, 0.0, 0.0);
    for (&x, &y) in a.iter().zip(&b) {
        let (x, y) = (f64::from(x) - ma, f64::from(y) - mb);
        saa += x * x;
        sbb += y * y;
        sab += x * y;
    }
    let [ga, gb] = moments.means();
    assert!((ga - ma).abs() < 1e-9 * ma && (gb - mb).abs() < 1e-9 * mb);
    let [caa, cbb, cab] = moments.centred_sums();
    assert!((caa - saa).abs() < 1e-9 * saa);
    assert!((cbb - sbb).abs() < 1e-9 * sbb);
    assert!((cab - sab).abs() < 1e-9 * sab.abs());

    let oracle = sab / (saa * sbb).sqrt();
    let corr = moments.correlation(0.0).expect("non-degenerate samples");
    assert!((corr - oracle).abs() < 1e-12, "{corr} vs {oracle}");
    let self_corr = CoMoments::of_pairs(&a, &a).correlation(0.0);
    assert!((self_corr.expect("non-degenerate") - 1.0).abs() < 1e-12);
}

#[test]
fn co_moments_correlation_is_undefined_for_empty_or_constant_input() {
    assert_eq!(CoMoments::new().correlation(0.0), None);
    let constant = [7.0f64; 16];
    let ramp: Vec<f64> = (0..16).map(f64::from).collect();
    assert_eq!(CoMoments::of_pairs(&constant, &ramp).correlation(0.0), None);
    // A positive floor makes the constant case finite (zero covariance).
    let floored = CoMoments::of_pairs(&constant, &ramp).correlation(1e-10);
    assert_eq!(floored, Some(0.0));
}
