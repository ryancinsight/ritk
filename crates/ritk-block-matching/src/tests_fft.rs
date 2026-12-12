//! Parity of the planned Apollo convolution with the hand-rolled 3-D FFT it
//! replaced (#1280), and the plan-sharing contract it relies on.

use super::*;
use crate::{match_block, metric_image, BlockMetric};
use apollo_fft::FftPlan3D;
use std::sync::Arc;

/// Deterministic uniform samples in `[-1, 1)` (splitmix64 finalizer).
fn noise(len: usize, seed: u64) -> Vec<f64> {
    (0..len as u64)
        .map(|index| {
            let mut v = seed
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(index.wrapping_mul(0xD1B5_4A32_D192_ED03));
            v = (v ^ (v >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            v = (v ^ (v >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            v ^= v >> 31;
            2.0 * ((v >> 11) as f64 / (1_u64 << 53) as f64) - 1.0
        })
        .collect()
}

/// The pre-#1280 transform, kept verbatim as the parity reference: three
/// axis passes of Apollo's internal 1-D kernels with strided gather/scatter.
fn reference_fft3d(data: &mut [Complex64], dims: [usize; 3], inverse: bool) {
    let plane = dims[1] * dims[2];
    for z in 0..dims[0] {
        for y in 0..dims[1] {
            reference_line(
                &mut data[z * plane + y * dims[2]..z * plane + (y + 1) * dims[2]],
                inverse,
            );
        }
    }

    let mut line = vec![Complex64::new(0.0, 0.0); dims[1]];
    for z in 0..dims[0] {
        for x in 0..dims[2] {
            for y in 0..dims[1] {
                line[y] = data[z * plane + y * dims[2] + x];
            }
            reference_line(&mut line, inverse);
            for y in 0..dims[1] {
                data[z * plane + y * dims[2] + x] = line[y];
            }
        }
    }

    let mut line = vec![Complex64::new(0.0, 0.0); dims[0]];
    for y in 0..dims[1] {
        for x in 0..dims[2] {
            for z in 0..dims[0] {
                line[z] = data[z * plane + y * dims[2] + x];
            }
            reference_line(&mut line, inverse);
            for z in 0..dims[0] {
                data[z * plane + y * dims[2] + x] = line[z];
            }
        }
    }
}

fn reference_line(line: &mut [Complex64], inverse: bool) {
    if line.len() <= 1 {
        return;
    }
    if inverse {
        apollo_fft::application::execution::kernel::fft_inverse_unnorm(line);
    } else {
        apollo_fft::application::execution::kernel::fft_forward(line);
    }
}

/// The pre-#1280 convolution: full complex spectra, unnormalised inverse,
/// explicit `1/N`, real part.
fn reference_convolution(signal: &[f64], kernel: &[f64], dims: [usize; 3]) -> Vec<f64> {
    let widen = |values: &[f64]| -> Vec<Complex64> {
        values.iter().map(|&v| Complex64::new(v, 0.0)).collect()
    };
    let mut signal = widen(signal);
    let mut kernel = widen(kernel);
    reference_fft3d(&mut signal, dims, false);
    reference_fft3d(&mut kernel, dims, false);
    for (s, k) in signal.iter_mut().zip(&kernel) {
        *s = Complex64::new(s.re * k.re - s.im * k.im, s.re * k.im + s.im * k.re);
    }
    reference_fft3d(&mut signal, dims, true);
    let scale = 1.0 / signal.len() as f64;
    signal.iter().map(|bin| bin.re * scale).collect()
}

/// Shapes covering the production power-of-two padding (including the
/// degenerate unit z axis of 2-D blocks) and non-power-of-two, odd and unit
/// extents on every axis, so both of Apollo's real-split and widening lane
/// paths are exercised.
const SHAPES: [[usize; 3]; 8] = [
    [1, 32, 32],
    [8, 8, 8],
    [4, 16, 32],
    [6, 10, 12],
    [3, 5, 7],
    [5, 9, 1],
    [1, 1, 9],
    [7, 6, 15],
];

/// The planned half-spectrum path agrees with the hand-rolled one to within
/// rounding. Both compute the same sum `Σ_j s[j]·k[i-j]`, whose magnitude is
/// bounded by `B = Σ|s|·max|k|`; the observed error is a few ulp of `B`, so
/// `1e-13·B` (about 450 ulp) is a strict but order-independent bound.
#[test]
fn circular_convolution_matches_hand_rolled_reference() {
    for (seed, dims) in SHAPES.into_iter().enumerate() {
        let len = dims.iter().product::<usize>();
        let signal = noise(len, 2 * seed as u64 + 1);
        let kernel = noise(len, 2 * seed as u64 + 2);
        let bound = signal.iter().map(|v| v.abs()).sum::<f64>()
            * kernel.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let expected = reference_convolution(&signal, &kernel, dims);
        let actual = circular_convolution(signal, kernel, dims).expect("planned convolution");
        assert_eq!(actual.len(), expected.len());
        let worst = actual
            .iter()
            .zip(&expected)
            .map(|(a, e)| (a - e).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            worst <= 1.0e-13 * bound,
            "{dims:?}: max |planned - reference| = {worst:e} exceeds 1e-13 * {bound:e}"
        );
    }
}

/// Normalisation, checked against the definition rather than another FFT:
/// the result is the plain circular sum, neither scaled by `N` nor `1/N`.
#[test]
fn circular_convolution_is_the_unnormalised_circular_sum() {
    let dims = [3, 4, 6];
    let len = dims.iter().product::<usize>();
    let signal = noise(len, 11);
    let kernel = noise(len, 12);
    let actual = circular_convolution(signal.clone(), kernel.clone(), dims).expect("convolution");
    for (i, &value) in actual.iter().enumerate() {
        let [iz, iy, ix] = [
            i / (dims[1] * dims[2]),
            (i / dims[2]) % dims[1],
            i % dims[2],
        ];
        let mut sum = 0.0;
        for (j, &sample) in signal.iter().enumerate() {
            let [jz, jy, jx] = [
                j / (dims[1] * dims[2]),
                (j / dims[2]) % dims[1],
                j % dims[2],
            ];
            let k = flat_index(
                [
                    (iz + dims[0] - jz) % dims[0],
                    (iy + dims[1] - jy) % dims[1],
                    (ix + dims[2] - jx) % dims[2],
                ],
                dims,
            );
            sum += sample * kernel[k];
        }
        assert!(
            (value - sum).abs() < 1.0e-12,
            "bin {i}: FFT {value} vs direct sum {sum}"
        );
    }
}

/// One plan per shape, shared across threads: the plan type is `Send + Sync`,
/// repeated and cross-thread lookups return the same allocation, and
/// concurrent convolutions through it agree with the serial result bit for
/// bit (the plan holds only immutable tables and lazily built inverse
/// twiddles behind `OnceLock`).
#[test]
fn plan_is_built_once_and_shared_across_threads() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<FftPlan3D<f64>>();

    let dims = [4, 8, 16];
    let shape = Shape3D::new(dims[0], dims[1], dims[2]).expect("shape");
    let plan = <f64 as PlanCacheProvider>::get_3d_plan(shape);
    assert!(Arc::ptr_eq(
        &plan,
        &<f64 as PlanCacheProvider>::get_3d_plan(shape)
    ));

    let len = dims.iter().product::<usize>();
    let signal = noise(len, 21);
    let kernel = noise(len, 22);
    let serial = circular_convolution(signal.clone(), kernel.clone(), dims).expect("serial");
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..4)
            .map(|_| {
                scope.spawn(|| {
                    let shared = <f64 as PlanCacheProvider>::get_3d_plan(shape);
                    let result = circular_convolution(signal.clone(), kernel.clone(), dims)
                        .expect("parallel convolution");
                    (Arc::ptr_eq(&plan, &shared), result)
                })
            })
            .collect();
        for worker in workers {
            let (same_plan, result) = worker.join().expect("worker");
            assert!(same_plan, "a worker thread built its own plan");
            assert_eq!(result, serial);
        }
    });
}

/// Synthetic volume shifted by a known 3-D offset: the FFT matcher recovers
/// it exactly and its whole candidate surface still matches the direct NCC to
/// the crate's existing 1e-9 tolerance, for a non-cubic block whose padded
/// FFT shape differs on every axis.
#[test]
fn fft_match_recovers_a_three_dimensional_shift() {
    let dims = [20, 24, 28];
    let shift = [2_isize, -1, 3];
    let len = dims.iter().product::<usize>();
    let base = noise(len, 31);
    let fixed: Vec<f32> = base.iter().map(|&v| v as f32).collect();
    let mut moving = vec![0.0_f32; len];
    for z in 0..dims[0] {
        for y in 0..dims[1] {
            for x in 0..dims[2] {
                let source = [
                    (z as isize - shift[0]).rem_euclid(dims[0] as isize) as usize,
                    (y as isize - shift[1]).rem_euclid(dims[1] as isize) as usize,
                    (x as isize - shift[2]).rem_euclid(dims[2] as isize) as usize,
                ];
                moving[flat_index([z, y, x], dims)] = fixed[flat_index(source, dims)];
            }
        }
    }
    let config = BlockMatchingConfig {
        block_radius: [2, 3, 4],
        search_radius: [3, 2, 4],
    };
    let centre = [10, 12, 14];

    let fft = match_block_fft(
        &fixed,
        MovingSamples::complete(&moving),
        dims,
        centre,
        config,
        SubpixelRefinement::None,
        FftPadding::Zero,
    )
    .expect("FFT match");
    let direct = match_block(
        &fixed,
        MovingSamples::complete(&moving),
        dims,
        centre,
        config,
        SubpixelRefinement::None,
    )
    .expect("direct match");
    assert_eq!(fft.displacement, [2.0, -1.0, 3.0]);
    assert_eq!(fft.displacement, direct.displacement);
    assert!((fft.peak_similarity - 1.0).abs() < 1.0e-9);

    let fft_surface = metric_image_fft(
        &fixed,
        MovingSamples::complete(&moving),
        dims,
        centre,
        config,
        FftPadding::Zero,
    )
    .expect("FFT surface");
    let direct_surface = metric_image(
        &fixed,
        MovingSamples::complete(&moving),
        dims,
        centre,
        config,
        BlockMetric::NormalizedCrossCorrelation,
    )
    .expect("direct surface");
    for (index, (a, e)) in fft_surface
        .values
        .iter()
        .zip(&direct_surface.values)
        .enumerate()
    {
        assert!((a - e).abs() < 1.0e-9, "surface {index}: {a} vs {e}");
    }
}
