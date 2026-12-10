//! Coeus-native NCC engine (`Image<f32, B, 3>` substrate).
//!
//! The register-engine native path for zero-normalized cross correlation. The
//! Coeus-generic [`super::NormalizedCrossCorrelation`] surface stays unchanged
//! (its consumers remain on Coeus until their own cutover); this module adds
//! the native substrate alongside so registration's eventual `Image<B>` →
//! native cutover is unblocked.
//!
//! The resample path is the shared `ritk_filter::resample::native` substrate;
//! only the reduction differs — ZNCC (Lewis 1995) evaluated on the resampled
//! host values, accumulated in `f64` in the centred two-pass form so it stays
//! accurate on large, offset volumes (#1176).
//!
//! 3-D only: the register engine operates on volumes, and the native trilinear
//! kernel is 3-D.

use coeus_core::{ComputeBackend, CpuAddressableStorage};
use ritk_filter::resample::native::{fixed_world_points, resample_moving_at_world};
use ritk_image::Image;
use ritk_transform::transform::affine::AtlasAffineTransform;

/// Variance clamp guaranteeing a finite denominator for constant/identical
/// inputs — identical to the Coeus engine's `clamp_min(epsilon)`.
const NCC_EPS: f32 = 1e-10;

/// Zero-normalized cross correlation framed as a minimization loss (`−NCC`) of
/// `moving` resampled through `transform` onto the `fixed` grid. The Coeus-native
/// sister of `NormalizedCrossCorrelation::forward`.
///
/// `NCC = Σ(F − μ_F)(M − μ_M) / √(Σ(F − μ_F)² · Σ(M − μ_M)²)` (Lewis 1995),
/// reduced in `f64` with the centred two-pass form (see `ncc_of_samples`),
/// with each variance clamped to `NCC_EPS`. Returns `−NCC ∈ [−1, 1]`.
pub fn ncc_loss_native<B>(
    fixed: &Image<f32, B, 3>,
    moving: &Image<f32, B, 3>,
    transform: &AtlasAffineTransform<B, 3>,
) -> f32
where
    B: coeus_core::Backend + ComputeBackend + Default,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32> + coeus_core::CpuAddressableStorageMut<f32>,
{
    let fixed_world = fixed_world_points(fixed);
    let f = fixed
        .data_cow_on(&B::default())
        .expect("invariant: fixed image is host-addressable")
        .into_owned();
    let m = resample_moving_at_world(&fixed_world, moving, transform)
        .expect("invariant: fixed grid produces valid native resample coordinates");

    debug_assert_eq!(
        f.len(),
        m.len(),
        "invariant: resampled moving has one value per fixed voxel"
    );
    -ncc_of_samples(&f, &m)
}

/// Zero-normalized cross correlation of two equal-length sample vectors.
///
/// Reduced in `f64` with the two-pass (centred) form: the first pass takes the
/// means, the second sums `(F − μ_F)(M − μ_M)`, `(F − μ_F)²`, `(M − μ_M)²`.
/// A sequential `f32` single-pass `ΣF² − (ΣF)²/N` loses most of its digits on
/// clinical volumes with a large mean-to-spread ratio and could even return
/// `|NCC| > 1` (#1176); this matches the `f64` accumulation of the native NGF
/// engine. Each variance is clamped to `NCC_EPS`; the result narrows to `f32`.
fn ncc_of_samples(f: &[f32], m: &[f32]) -> f32 {
    let n = f.len() as f64;
    let (mut s_f, mut s_m) = (0.0f64, 0.0f64);
    for (&fv, &mv) in f.iter().zip(m.iter()) {
        s_f += f64::from(fv);
        s_m += f64::from(mv);
    }
    let (mu_f, mu_m) = (s_f / n, s_m / n);

    let (mut s_ff, mut s_mm, mut s_fm) = (0.0f64, 0.0f64, 0.0f64);
    for (&fv, &mv) in f.iter().zip(m.iter()) {
        let df = f64::from(fv) - mu_f;
        let dm = f64::from(mv) - mu_m;
        s_ff += df * df;
        s_mm += dm * dm;
        s_fm += df * dm;
    }

    let eps = f64::from(NCC_EPS);
    let ncc = s_fm / (s_ff.max(eps) * s_mm.max(eps)).sqrt();
    ncc as f32
}

#[cfg(test)]
mod tests {
    use super::ncc_of_samples;

    /// Regression for #1176: 64³ samples with mean 3000 and spread 50. The old
    /// sequential f32 single-pass moments gave 0.685 against a true 0.894.
    #[test]
    fn ncc_reduction_matches_f64_oracle_on_offset_volume() {
        let n = 64usize * 64 * 64;
        let f: Vec<f32> = (0..n)
            .map(|i| (3000.0 + 50.0 * (i as f64 * 0.37).sin()) as f32)
            .collect();
        let m: Vec<f32> = f
            .iter()
            .enumerate()
            .map(|(i, &v)| (f64::from(v) + 25.0 * (i as f64 * 0.11).cos()) as f32)
            .collect();
        let ncc = f64::from(ncc_of_samples(&f, &m));

        let mean = |x: &[f32]| x.iter().map(|&v| f64::from(v)).sum::<f64>() / n as f64;
        let (mf, mm) = (mean(&f), mean(&m));
        let (mut cfm, mut cff, mut cmm) = (0.0, 0.0, 0.0);
        for (&a, &b) in f.iter().zip(&m) {
            let (a, b) = (f64::from(a) - mf, f64::from(b) - mm);
            cfm += a * b;
            cff += a * a;
            cmm += b * b;
        }
        let oracle = cfm / (cff * cmm).sqrt();
        assert!(ncc.abs() <= 1.0, "NCC must stay in [-1, 1], got {ncc}");
        assert!(
            (ncc - oracle).abs() < 1e-6,
            "NCC {ncc} vs f64 oracle {oracle}"
        );
        assert!((f64::from(ncc_of_samples(&f, &f)) - 1.0).abs() < 1e-6);
    }
}
