//! Coeus-native LNCC engine (`Image<f32, B, 3>` substrate).
//!
//! The register-engine native path for the Local Normalized Cross Correlation
//! (Cachier et al. 2003): local covariance over the geometric mean of local
//! variances, negated and averaged.
//!
//! The moving resample is the shared `ritk_filter::resample::native` substrate.
//! The local Gaussian-weighted moments use the normalised-convolution smoother
//! [`ritk_filter::gaussian::gaussian_smooth_normalized_flat_3d`], so a window
//! that overhangs a face averages only the voxels inside the image, as ITK's
//! `ANTSNeighborhoodCorrelationImageToImageMetricv4` and ANTs' `CC` metric do.
//! A zero-padded, unnormalised window instead scales every local moment by its
//! in-bounds mass `W < 1`; the spurious `W(1−W)·μ_F·μ_M` term then dominates
//! the local variances and covariance and drove the border band's local CC to
//! ≈ +1 whatever the alignment (ritk#1467). Both images are centred on their
//! global means first (local variances and covariance are shift-invariant), so
//! the single-pass `E[x²] − E[x]²` in `f32` cancels only the local spread, not
//! the intensity offset. The final mean is accumulated in `f64` (ritk#1176).
//!
//! 3-D only: the register engine operates on volumes, and both the native
//! trilinear kernel and the flat Gaussian are 3-D.

use coeus_core::{ComputeBackend, CpuAddressableStorage};
use ritk_filter::gaussian::gaussian_smooth_normalized_flat_3d;
use ritk_filter::resample::native::{fixed_world_points, resample_moving_at_world};
use ritk_filter::GaussianSigma;
use ritk_image::Image;
use ritk_tensor_ops::WideSum;
use ritk_transform::transform::affine::AtlasAffineTransform;

/// LNCC framed as a minimization loss (`−mean(LNCC)`) of `moving` resampled
/// through `transform` onto the `fixed` grid, with local windows defined by a
/// Gaussian of `kernel_sigma`.
///
/// `LNCC = cov / (√(v_F · v_M) + ε)` per voxel, where `μ, v, cov` are the local
/// Gaussian-weighted mean/variance/covariance over the in-image part of each
/// window (Cachier et al. 2003); the returned value is `−mean(LNCC)`.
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
        .expect("invariant: fixed image is host-addressable");
    let fixed_world = fixed_world_points(fixed);
    let m = resample_moving_at_world(&fixed_world, moving, transform)
        .expect("invariant: fixed grid produces valid native resample coordinates");

    let sp = fixed.spacing();
    let window = LocalWindow {
        dims: fixed.shape(),
        sigmas: [kernel_sigma; 3],
        spacing: [sp[0], sp[1], sp[2]],
    };
    -window.mean_local_cc(&f, &m, epsilon)
}

/// The Gaussian local window of one LNCC evaluation.
struct LocalWindow {
    dims: [usize; 3],
    sigmas: [GaussianSigma; 3],
    spacing: [f64; 3],
}

impl LocalWindow {
    /// In-image Gaussian-weighted local mean of the flat z-major volume `vals`.
    fn smooth(&self, vals: &[f32]) -> Vec<f32> {
        gaussian_smooth_normalized_flat_3d(vals, self.dims, self.sigmas, self.spacing)
    }

    /// Mean over all voxels of [`Self::local_cc_map`], accumulated in `f64`.
    fn mean_local_cc(&self, f: &[f32], m: &[f32], epsilon: f32) -> f32 {
        let map = self.local_cc_map(f, m, epsilon);
        map.iter().copied().collect::<WideSum>().mean(map.len())
    }

    /// Per-voxel local correlation `cov / (√(v_F·v_M) + ε)` of `f` and `m`
    /// (equal length, z-major), from in-image moments of the centred volumes.
    fn local_cc_map(&self, f: &[f32], m: &[f32], epsilon: f32) -> Vec<f32> {
        let n = f.len();
        let centre = |x: &[f32]| -> Vec<f32> {
            let mu: f32 = x.iter().copied().collect::<WideSum>().mean(n);
            x.iter().map(|&v| v - mu).collect()
        };
        let (f, m) = (centre(f), centre(m));
        let product =
            |a: &[f32], b: &[f32]| -> Vec<f32> { a.iter().zip(b).map(|(&x, &y)| x * y).collect() };
        let (mean_f, mean_m) = (self.smooth(&f), self.smooth(&m));
        let mean_ff = self.smooth(&product(&f, &f));
        let mean_mm = self.smooth(&product(&m, &m));
        let mean_fm = self.smooth(&product(&f, &m));

        (0..n)
            .map(|i| {
                let var_f = (mean_ff[i] - mean_f[i] * mean_f[i]).max(0.0);
                let var_m = (mean_mm[i] - mean_m[i] * mean_m[i]).max(0.0);
                let cov = mean_fm[i] - mean_f[i] * mean_m[i];
                cov / ((var_f * var_m).sqrt() + epsilon)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::LocalWindow;
    use ritk_filter::GaussianSigma;

    const DIMS: [usize; 3] = [24, 24, 24];
    /// ⌈3σ⌉ voxels for σ = 2: the band whose windows overhang a face.
    const RADIUS: usize = 6;

    fn window() -> LocalWindow {
        LocalWindow {
            dims: DIMS,
            sigmas: [GaussianSigma::new_unchecked(2.0); 3],
            spacing: [1.0; 3],
        }
    }

    /// CT-like noise volume: mean 1000, uniform spread of s.d. 20.
    fn noise(seed: u64) -> Vec<f32> {
        let mut state = seed;
        (0..DIMS.iter().product::<usize>())
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let unit = (state >> 11) as f64 / (1u64 << 53) as f64;
                (1000.0 + 20.0 * 3f64.sqrt() * (2.0 * unit - 1.0)) as f32
            })
            .collect()
    }

    fn in_band(i: usize) -> bool {
        let (z, y, x) = (
            i / (DIMS[1] * DIMS[2]),
            (i / DIMS[2]) % DIMS[1],
            i % DIMS[2],
        );
        [z, y, x]
            .iter()
            .zip(DIMS)
            .any(|(&p, len)| p < RADIUS || p >= len - RADIUS)
    }

    /// Mean local CC over the border band and over the interior.
    fn band_and_interior_means(f: &[f32], m: &[f32]) -> (f64, f64) {
        let map = window().local_cc_map(f, m, 1e-5);
        let (mut band, mut interior) = ((0.0, 0usize), (0.0, 0usize));
        for (i, &cc) in map.iter().enumerate() {
            let slot = if in_band(i) { &mut band } else { &mut interior };
            slot.0 += f64::from(cc);
            slot.1 += 1;
        }
        (band.0 / band.1 as f64, interior.0 / interior.1 as f64)
    }

    /// Regression for #1467: two independent noise volumes (mean 1000, s.d.
    /// 20, σ = 2 voxels). With zero-padded, unnormalised local moments the
    /// border band read +0.97 against an interior ≈ 0, so LNCC rewarded no
    /// alignment at all there; in-image (normalised) moments give ≈ 0 in both.
    #[test]
    fn border_band_of_independent_volumes_is_uncorrelated() {
        let (f, m) = (noise(0x9E37_79B9_7F4A_7C15), noise(0xD1B5_4A32_D192_ED03));
        let (band, interior) = band_and_interior_means(&f, &m);
        assert!(band.abs() < 0.05, "border-band local CC {band}");
        assert!(interior.abs() < 0.05, "interior local CC {interior}");
        let total = f64::from(window().mean_local_cc(&f, &m, 1e-5));
        assert!(total.abs() < 0.05, "mean LNCC {total}");
    }

    /// Independent ramps along x (fixed) and y (moving) plus noise. Under any
    /// separable window the two ramps are locally uncorrelated, so every voxel
    /// should read ≈ 0. Global centring cannot remove the zero-padding bias
    /// here: near an edge the windowed means of both ramps are far from zero,
    /// and the unnormalised `W(1−W)·μ_F·μ_M` term pushed the band to ±1.
    #[test]
    fn border_band_of_independent_trends_is_uncorrelated() {
        let ramp = |axis: usize, seed: u64| -> Vec<f32> {
            noise(seed)
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    let p = [
                        i / (DIMS[1] * DIMS[2]),
                        (i / DIMS[2]) % DIMS[1],
                        i % DIMS[2],
                    ];
                    v + 20.0 * (p[axis] as f32 - 11.5)
                })
                .collect()
        };
        let (f, m) = (
            ramp(2, 0x5851_F42D_4C95_7F2D),
            ramp(1, 0x1405_7B7E_F767_814F),
        );
        let map = window().local_cc_map(&f, &m, 1e-5);
        let worst = map.iter().map(|cc| cc.abs()).fold(0.0f32, f32::max);
        assert!(worst < 0.3, "max |local CC| {worst}");
        let (band, interior) = band_and_interior_means(&f, &m);
        assert!(
            band.abs() < 0.02 && interior.abs() < 0.02,
            "{band}, {interior}"
        );
    }

    /// A misaligned copy (shifted 3 voxels along x) of a noise volume is as
    /// uncorrelated at the border as in the interior, while the aligned copy
    /// scores ≈ 1 everywhere, border included.
    #[test]
    fn border_band_tracks_alignment() {
        let f = noise(0x2545_F491_4F6C_DD1D);
        let shifted: Vec<f32> = (0..f.len())
            .map(|i| {
                let x = i % DIMS[2];
                f[i - x + (x + 3) % DIMS[2]]
            })
            .collect();
        let (band, interior) = band_and_interior_means(&f, &shifted);
        assert!(band.abs() < 0.05, "misaligned border-band local CC {band}");
        assert!(
            interior.abs() < 0.05,
            "misaligned interior local CC {interior}"
        );

        let (band, interior) = band_and_interior_means(&f, &f);
        assert!(
            band > 0.99 && interior > 0.99,
            "aligned: {band}, {interior}"
        );
    }
}
