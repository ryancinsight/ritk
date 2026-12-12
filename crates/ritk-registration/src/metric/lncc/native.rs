//! Coeus-native LNCC engine (`Image<f32, B, 3>` substrate).
//!
//! The register-engine native path for the Local Normalized Cross Correlation.
//! The Coeus-generic [`super::LocalNormalizedCrossCorrelation`] surface stays
//! unchanged (its consumers remain on Coeus until their own cutover); this
//! module adds the native substrate alongside so registration's eventual
//! `Image<B>` → native cutover is unblocked.
//!
//! The moving resample is the shared `ritk_filter::resample::native` substrate;
//! the local means/variances/covariance are the native separable Gaussian
//! [`ritk_filter::gaussian::gaussian_smooth_flat_3d`] (the flat-buffer sister of
//! the Coeus `conv1d` path both metrics use). All arithmetic runs on flat host
//! buffers — no Coeus tensor, no native `Image` reconstruction. The reduction is
//! identical to the Coeus engine (Cachier et al. 2003): local covariance over the
//! geometric mean of local variances, negated and averaged.
//!
//! 3-D only: the register engine operates on volumes, and both the native
//! trilinear kernel and the flat Gaussian are 3-D.

use coeus_core::{ComputeBackend, CpuAddressableStorage};
use ritk_filter::gaussian::gaussian_smooth_flat_3d;
use ritk_filter::resample::native::{fixed_world_points, resample_moving_at_world};
use ritk_filter::GaussianSigma;
use ritk_image::Image;
use ritk_transform::transform::affine::AtlasAffineTransform;

/// Local mean `μ = K∗I` and local variance `v = max(K∗I² − μ², 0)` of the flat
/// z-major volume `vals` (with its precomputed square `sq`), via the shared
/// native separable Gaussian — the flat-buffer sister of the Coeus
/// `compute_local_stats`.
fn local_stats(
    vals: &[f32],
    sq: &[f32],
    dims: [usize; 3],
    sigmas: [GaussianSigma; 3],
    spacing: [f64; 3],
) -> (Vec<f32>, Vec<f32>) {
    let mean = gaussian_smooth_flat_3d(vals, dims, sigmas, spacing);
    let mean_sq = gaussian_smooth_flat_3d(sq, dims, sigmas, spacing);
    let var: Vec<f32> = mean_sq
        .iter()
        .zip(mean.iter())
        .map(|(&ms, &mu)| (ms - mu * mu).max(0.0))
        .collect();
    (mean, var)
}

/// LNCC framed as a minimization loss (`−mean(LNCC)`) of `moving` resampled
/// through `transform` onto the `fixed` grid, with local windows defined by a
/// Gaussian of `kernel_sigma`. The Coeus-native sister of
/// `LocalNormalizedCrossCorrelation::forward`.
///
/// `LNCC = cov / (√(v_F · v_M) + ε)` per voxel, where `μ, v, cov` are the local
/// Gaussian-weighted mean/variance/covariance (Cachier et al. 2003); the returned
/// value is `−mean(LNCC)`. `epsilon` matches the Coeus engine default (`1e-5`).
pub fn lncc_loss_native<B>(
    fixed: &Image<f32, B, 3>,
    moving: &Image<f32, B, 3>,
    transform: &AtlasAffineTransform<B, 3>,
    kernel_sigma: GaussianSigma,
    epsilon: f32,
) -> f32
where
    B: coeus_core::Backend + ComputeBackend + Default,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + coeus_core::CpuAddressableStorageMut<f32>,
{
    let f = fixed
        .data_cow_on(&B::default())
        .expect("invariant: fixed image is host-addressable")
        .into_owned();
    let fixed_world = fixed_world_points(fixed);
    let m = resample_moving_at_world(&fixed_world, moving, transform)
        .expect("invariant: fixed grid produces valid native resample coordinates");

    let dims = fixed.shape();
    let sp = fixed.spacing();
    let spacing = [sp[0], sp[1], sp[2]];
    let sigmas = [kernel_sigma; 3];

    let f_sq: Vec<f32> = f.iter().map(|&v| v * v).collect();
    let m_sq: Vec<f32> = m.iter().map(|&v| v * v).collect();
    let (mean_f, var_f) = local_stats(&f, &f_sq, dims, sigmas, spacing);
    let (mean_m, var_m) = local_stats(&m, &m_sq, dims, sigmas, spacing);

    // Cross term: cov = K∗(F·M) − μ_F·μ_M.
    let fm: Vec<f32> = f.iter().zip(m.iter()).map(|(&a, &b)| a * b).collect();
    let mean_fm = gaussian_smooth_flat_3d(&fm, dims, sigmas, spacing);

    -mean_local_cc(&mean_fm, &mean_f, &mean_m, &var_f, &var_m, epsilon)
}

/// Mean of the per-voxel local correlation `cov / (√(v_F·v_M) + ε)`.
///
/// Accumulated in `f64` and narrowed once (#1176): a sequential `f32` sum of
/// ~2²⁴ terms biases the mean low by an amount that depends on N, so it also
/// skewed comparisons across pyramid levels.
fn mean_local_cc(
    mean_fm: &[f32],
    mean_f: &[f32],
    mean_m: &[f32],
    var_f: &[f32],
    var_m: &[f32],
    epsilon: f32,
) -> f32 {
    let n = mean_fm.len();
    let mut acc = 0.0f64;
    for i in 0..n {
        let cov = mean_fm[i] - mean_f[i] * mean_m[i];
        let denom = (var_f[i] * var_m[i]).sqrt() + epsilon;
        acc += f64::from(cov / denom);
    }
    (acc / n as f64) as f32
}

#[cfg(test)]
mod tests {
    use super::mean_local_cc;

    /// Regression for #1176: a local-CC term of 2²⁴ followed by 1000 terms of
    /// 1.0 (variances 0, ε = 1, so each term is its covariance). A sequential
    /// f32 sum rounds every `2²⁴ + 1` back to 2²⁴.
    #[test]
    fn local_cc_mean_keeps_small_terms_after_a_large_one() {
        let n = 1001usize;
        let mut mean_fm = vec![1.0f32; n];
        mean_fm[0] = 16_777_216.0;
        let zeros = vec![0.0f32; n];
        let mean = f64::from(mean_local_cc(&mean_fm, &zeros, &zeros, &zeros, &zeros, 1.0));
        let expected = (16_777_216.0 + 1000.0) / 1001.0;
        assert!(
            (mean - expected).abs() <= 1e-6 * expected,
            "mean {mean} vs {expected}"
        );
    }
}
