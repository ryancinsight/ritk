//! ITK window functions for the windowed-sinc interpolator (#1612).
//!
//! Expected window values are evaluated by hand from the formulas in ITK's
//! `itkWindowedSincInterpolateImageFunction.h` (radius `m = 3`), e.g. Hamming
//! at `x = 0.5`: `0.54 + 0.46 cos(π/6) = 0.938371685740842`.

use crate::interpolation::kernel::sinc::windowed_sinc_kernel;
use crate::interpolation::{
    BlackmanWindow, CosineWindow, HammingWindow, LanczosWindow, SincWindow, WelchWindow,
    WindowedSincInterpolator,
};
use coeus_core::MoiraiBackend;
use coeus_tensor::Tensor;
use ritk_core::interpolation::Interpolator;

type TestBackend = MoiraiBackend;

/// `sinc(0.5) = 2/π` and `sinc(1.5) = -2/(3π)`.
const SINC_HALF: f64 = std::f64::consts::FRAC_2_PI;
const SINC_THREE_HALVES: f64 = -0.212_206_590_789_193_77;

/// `w(0.5)` and `w(1.5)` for radius 3, from ITK's formulas.
fn check_window<W: SincWindow>(at_half: f64, at_three_halves: f64) {
    let name = std::any::type_name::<W>();
    for (x, window, sinc) in [
        (0.5, at_half, SINC_HALF),
        (1.5, at_three_halves, SINC_THREE_HALVES),
    ] {
        let w = W::window(x, 3.0);
        assert!(
            (w - window).abs() < 1e-12,
            "{name} w({x}) = {w}, want {window}"
        );
        assert!(
            (W::window(-x, 3.0) - window).abs() < 1e-12,
            "{name} not even"
        );
        let k = windowed_sinc_kernel::<3, W>(x);
        assert!((k - window * sinc).abs() < 1e-12, "{name} K({x}) = {k}");
    }
    // Every window is 1 at the origin (Blackman's 0.42 + 0.5 + 0.08 rounds
    // to 1 + 2⁻⁵², as in ITK).
    let origin = windowed_sinc_kernel::<3, W>(0.0);
    assert!((origin - 1.0).abs() < 1e-12, "{name} K(0) = {origin}");
    assert_eq!(windowed_sinc_kernel::<3, W>(3.0), 0.0, "{name} K(m)");
    assert_eq!(windowed_sinc_kernel::<3, W>(-3.5), 0.0, "{name} K(-3.5)");
}

#[test]
fn cosine_window_matches_itk_formula() {
    // cos(π x / 6): cos(π/12), cos(π/4).
    check_window::<CosineWindow>(0.965_925_826_289_068_3, std::f64::consts::FRAC_1_SQRT_2);
}

#[test]
fn hamming_window_matches_itk_formula() {
    // 0.54 + 0.46 cos(π x / 3): 0.54 + 0.46 cos(π/6), 0.54 + 0.46 cos(π/2).
    check_window::<HammingWindow>(0.938_371_685_740_841_8, 0.54);
}

#[test]
fn welch_window_matches_itk_formula() {
    // 1 - x² / 9.
    check_window::<WelchWindow>(1.0 - 0.25 / 9.0, 0.75);
}

#[test]
fn lanczos_window_matches_itk_formula() {
    // sinc(x / 3): sinc(1/6) = 3/π, sinc(1/2) = 2/π.
    check_window::<LanczosWindow>(0.954_929_658_551_372, SINC_HALF);
}

#[test]
fn blackman_window_matches_itk_formula() {
    // 0.42 + 0.5 cos(π x / 3) + 0.08 cos(2π x / 3).
    check_window::<BlackmanWindow>(0.42 + 0.5 * 0.866_025_403_784_438_6 + 0.04, 0.34);
}

fn sample<const A: usize, W: SincWindow>(
    data: &Tensor<f32, TestBackend>,
    points: &[f32],
) -> Vec<f32> {
    let rank = data.shape().len();
    let indices = Tensor::<f32, TestBackend>::from_slice([points.len() / rank, rank], points)
        .expect("test tensor is valid");
    WindowedSincInterpolator::<A, W>::new()
        .interpolate(data, indices)
        .to_vec()
        .expect("host tensor")
}

fn reproduces_grid_samples<W: SincWindow>() {
    let name = std::any::type_name::<W>();
    let values: Vec<f32> = (0..60).map(|i| ((i * 37) % 23) as f32 - 7.5).collect();
    let data = Tensor::<f32, TestBackend>::from_slice([3, 4, 5], &values).expect("valid tensor");
    // Columns are [x, y, z]; include every corner and an interior point.
    let mut points = Vec::new();
    let mut expected = Vec::new();
    for (x, y, z) in [(0, 0, 0), (4, 3, 2), (2, 1, 1), (4, 0, 2), (0, 3, 0)] {
        points.extend([x as f32, y as f32, z as f32]);
        expected.push(values[z * 20 + y * 5 + x]);
    }
    assert_eq!(sample::<3, W>(&data, &points), expected, "{name}");
}

#[test]
fn every_window_reproduces_samples_at_grid_points() {
    reproduces_grid_samples::<CosineWindow>();
    reproduces_grid_samples::<HammingWindow>();
    reproduces_grid_samples::<WelchWindow>();
    reproduces_grid_samples::<LanczosWindow>();
    reproduces_grid_samples::<BlackmanWindow>();
}

/// Off the grid the interpolator is `Σ_k K(k - frac) f[clamp(floor + k)]`
/// with the chosen window's kernel (ITK `EvaluateAtContinuousIndex`).
#[test]
fn hamming_interpolation_sums_hamming_taps() {
    let values: Vec<f32> = (0..12).map(|i| (i * i) as f32).collect();
    let data = Tensor::<f32, TestBackend>::from_slice([1, 12], &values).expect("valid tensor");
    let got = sample::<3, HammingWindow>(&data, &[6.25, 0.0])[0];
    let expected: f64 = (-2i64..=3)
        .map(|k| {
            let idx = (6 + k).clamp(0, 11) as usize;
            windowed_sinc_kernel::<3, HammingWindow>(k as f64 - 0.25) * f64::from(values[idx])
        })
        .sum();
    assert!(
        (f64::from(got) - expected).abs() < 1e-4,
        "{got} vs {expected}"
    );
    let lanczos = sample::<3, LanczosWindow>(&data, &[6.25, 0.0])[0];
    assert!(
        (got - lanczos).abs() > 1e-3,
        "window must change the result"
    );
}
