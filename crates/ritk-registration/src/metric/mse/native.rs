//! Coeus-native MSE engine (`Image<f32, B, 3>` substrate).
//!
//! The register-engine native path for the Mean Squared Error metric. The
//! Coeus-generic [`super::MeanSquaredError`] surface stays unchanged (its
//! consumers remain on Coeus until their own cutover); this module adds the
//! native substrate alongside so registration's eventual `Image<B>` → native
//! cutover is unblocked.
//!
//! The resample path (fixed grid → native batch transforms → native affine →
//! native trilinear) is the shared `ritk_filter::resample::native` substrate,
//! identical to the native NGF engine; only the reduction differs — here the
//! mean of the squared fixed/resampled-moving difference.
//!
//! 3-D only: the register engine operates on volumes, and the native trilinear
//! kernel is 3-D.

use coeus_core::{ComputeBackend, CpuAddressableStorage};
use ritk_filter::resample::native::{fixed_world_points, resample_moving_at_world};
use ritk_image::Image;
use ritk_tensor_ops::WideSum;
use ritk_transform::transform::affine::AtlasAffineTransform;

/// `MSE = (1/N) · Σ (Fixed(x) − Moving(T(x)))²` of `moving` resampled through
/// `transform` onto the `fixed` grid. The Coeus-native sister of
/// `MeanSquaredError::forward`. The sum is accumulated in `f64` (#1176).
pub fn mse_value_native<B>(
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
    mean_squared_difference(&f, &m)
}

/// `(1/N) Σ (m − f)²`, accumulated in `f64` and narrowed once (#1176): a
/// sequential `f32` sum drops most of each term once the running sum is
/// ~2²⁴ times larger, biasing MSE low on clinical volume sizes.
fn mean_squared_difference(f: &[f32], m: &[f32]) -> f32 {
    let sum_sq: WideSum = f
        .iter()
        .zip(m.iter())
        .map(|(&fv, &mv)| {
            let d = f64::from(mv) - f64::from(fv);
            d * d
        })
        .collect();
    sum_sq.mean(f.len())
}

#[cfg(test)]
mod tests {
    use super::mean_squared_difference;

    /// Regression for #1176: one squared difference of 2²⁴ followed by 1000
    /// of 1.0. A sequential f32 sum rounds every `2²⁴ + 1` back to 2²⁴, so it
    /// reported 2²⁴/1001 instead of (2²⁴ + 1000)/1001.
    #[test]
    fn mse_reduction_keeps_small_terms_after_a_large_one() {
        let n = 1001usize;
        let f = vec![0.0f32; n];
        let mut m = vec![1.0f32; n];
        m[0] = 4096.0;
        let mse = f64::from(mean_squared_difference(&f, &m));
        let expected = (16_777_216.0 + 1000.0) / 1001.0;
        assert!(
            (mse - expected).abs() <= 1e-6 * expected,
            "MSE {mse} vs {expected}"
        );
    }
}
