//! Windowed-sinc interpolation, generic over the window function.
//!
//! The ideal sinc interpolator reconstructs a continuous signal from discrete
//! samples, `f(x) = Σ f[k] · sinc(x - k)` with `sinc(x) = sin(πx) / (πx)`.
//! Its infinite support is truncated to radius `A` by a window `w`:
//!
//! ```text
//! K(x) = w(x) · sinc(x)   for |x| < A
//!      = 0                otherwise
//! ```
//!
//! [`WindowedSincInterpolator<A, W>`] takes the window as a type parameter,
//! as ITK's `WindowedSincInterpolateImageFunction<TImage, VRadius,
//! TWindowFunction>` does; the windows implement [`SincWindow`]. Like ITK the
//! weights are not renormalised, the boundary is zero-flux Neumann (taps clamp
//! to the edge voxel), and a coordinate exactly on a grid point reproduces
//! that sample (ITK's delta-weight branch in `EvaluateAtContinuousIndex`).
//!
//! # References
//!
//! - ITK `itkWindowedSincInterpolateImageFunction.{h,hxx}`.
//! - Meijering, E. H. W., Niessen, W. J., Viergever, M. A. (1999). Quantitative
//!   comparison of sinc-approximating kernels for medical image interpolation.
//!   *MICCAI 1999*, LNCS 1679, 210-217.
//! - Turkowski, K. (1990). Filters for common resampling tasks. *Graphics Gems I*, 147-165.

pub(crate) use super::sinc_window::windowed_sinc_kernel;
pub use super::sinc_window::{
    BlackmanWindow, CosineWindow, HammingWindow, LanczosWindow, SincWindow, WelchWindow,
};

use crate::interpolation::shared::zero_extent_output;
use coeus_core::{Backend, CpuAddressableStorage};
use coeus_tensor::Tensor;
use ritk_core::interpolation::Interpolator;

/// Windowed-sinc interpolator of radius `A` with window `W`.
///
/// # Type Parameters
///
/// * `const A: usize` - Kernel radius (ITK `VRadius`). Must be in
///   `2..=`[`MAX_LANCZOS_WINDOW`] (the fixed tap buffer holds `2 * 8` taps).
///   Typical values: 3, 4, 5.
/// * `W` - The window ([`LanczosWindow`] by default; implementors of [`SincWindow`]).
///
/// # Examples
///
/// ```ignore
/// use ritk_interpolation::{HammingWindow, WindowedSincInterpolator};
///
/// let interpolator = WindowedSincInterpolator::<3, HammingWindow>::new();
/// let values = interpolator.interpolate(&data, indices);
/// ```
#[derive(Debug, Clone, Copy)]
pub struct WindowedSincInterpolator<const A: usize = 3, W: SincWindow = LanczosWindow> {
    window: W,
}

/// Lanczos-windowed sinc interpolator (ITK `LanczosWindowFunction`).
pub type LanczosInterpolator<const A: usize = 3> = WindowedSincInterpolator<A, LanczosWindow>;

/// Cosine-windowed sinc interpolator (ITK `CosineWindowFunction`).
pub type CosineWindowedSincInterpolator<const A: usize = 3> =
    WindowedSincInterpolator<A, CosineWindow>;

/// Hamming-windowed sinc interpolator (ITK `HammingWindowFunction`).
pub type HammingWindowedSincInterpolator<const A: usize = 3> =
    WindowedSincInterpolator<A, HammingWindow>;

/// Welch-windowed sinc interpolator (ITK `WelchWindowFunction`).
pub type WelchWindowedSincInterpolator<const A: usize = 3> =
    WindowedSincInterpolator<A, WelchWindow>;

/// Blackman-windowed sinc interpolator (ITK `BlackmanWindowFunction`).
pub type BlackmanWindowedSincInterpolator<const A: usize = 3> =
    WindowedSincInterpolator<A, BlackmanWindow>;

impl<const A: usize, W: SincWindow> WindowedSincInterpolator<A, W> {
    /// Create a windowed-sinc interpolator of radius `A` with window `W`.
    ///
    /// # Panics
    ///
    /// Panics if `A < 2` (minimum required for meaningful interpolation) or
    /// `A > MAX_LANCZOS_WINDOW` (the per-axis tap buffer is fixed at
    /// `2 * MAX_LANCZOS_WINDOW` entries; a wider window would index past it).
    pub fn new() -> Self {
        assert!(A >= 2, "windowed sinc radius must be >= 2, got {}", A);
        assert!(
            A <= MAX_LANCZOS_WINDOW,
            "windowed sinc radius must be <= {MAX_LANCZOS_WINDOW}, got {A}"
        );
        Self {
            window: W::default(),
        }
    }

    /// The window function.
    pub fn window(&self) -> W {
        self.window
    }

    /// Get the window size (kernel radius).
    pub fn window_size(&self) -> usize {
        A
    }

    /// Get the kernel support size (diameter): `2 * A` voxels.
    pub fn support(&self) -> usize {
        2 * A
    }
}

impl<const A: usize, W: SincWindow> Default for WindowedSincInterpolator<A, W> {
    fn default() -> Self {
        Self::new()
    }
}

/// Largest supported kernel radius `A`: the per-axis tap buffer is a fixed
/// stack array of `2 * MAX_LANCZOS_WINDOW` entries. Applies to every window.
pub const MAX_LANCZOS_WINDOW: usize = 8;

/// Precomputed windowed-sinc weights for a single dimension.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SincWeights {
    /// Stack-allocated taps `(clamped_index, weight)`. Support is up to A=8 (16 taps).
    pub taps: [(i64, f64); 2 * MAX_LANCZOS_WINDOW],
    /// Actual number of taps (`2 * A`).
    pub len: usize,
}

/// Taps at offsets `-(A-1)..=A` from `floor(coord)`, clamped to the axis
/// (ITK's default `ZeroFluxNeumannBoundaryCondition`).
///
/// A coordinate on a grid point gets ITK's delta weights (1 at the point,
/// 0 elsewhere) so the sample is reproduced exactly.
#[inline]
pub(crate) fn compute_sinc_weights<const A: usize, W: SincWindow>(
    coord: f32,
    dim_size: usize,
) -> SincWeights {
    let center = coord.floor() as i64;
    // `center as f64` (not `coord.floor()`) keeps a saturated centre far from
    // a huge or infinite `coord`, so every tap falls outside the support.
    let frac = f64::from(coord) - center as f64;
    let max_idx = dim_size as i64 - 1;
    let len = 2 * A;

    // `WindowedSincInterpolator::new` rejects `A > MAX_LANCZOS_WINDOW`, the
    // only way to reach this function with such an `A`.
    assert!(
        len <= 2 * MAX_LANCZOS_WINDOW,
        "windowed sinc radius A={A} exceeds maximum support of {MAX_LANCZOS_WINDOW}"
    );
    let mut taps = [(0, 0.0f64); 2 * MAX_LANCZOS_WINDOW];

    for (i, k) in (-(A as i64 - 1)..=(A as i64)).enumerate() {
        // Saturating: `as i64` saturates for |coord| >= 2^63 or ±inf (#1463).
        let idx = center.saturating_add(k).clamp(0, max_idx);
        let weight = if frac == 0.0 {
            f64::from(u8::from(k == 0))
        } else {
            windowed_sinc_kernel::<A, W>(k as f64 - frac)
        };
        taps[i] = (idx, weight);
    }

    SincWeights { taps, len }
}

/// Interpolate a single point in a 3D volume.
fn interpolate_point_3d_flat<const A: usize, W: SincWindow>(
    flat_slice: &[f32],
    coords: &[f32],
    dims: &[usize],
) -> f32 {
    let (x, y, z) = (coords[0], coords[1], coords[2]);
    let (d2, d1, d0) = (dims[2], dims[1], dims[0]);

    let weights_x = compute_sinc_weights::<A, W>(x, d2);
    let weights_y = compute_sinc_weights::<A, W>(y, d1);
    let weights_z = compute_sinc_weights::<A, W>(z, d0);

    let mut result = 0.0f64;

    for i in 0..weights_z.len {
        let (iz, wz) = weights_z.taps[i];
        for j in 0..weights_y.len {
            let (iy, wy) = weights_y.taps[j];
            for k in 0..weights_x.len {
                let (ix, wx) = weights_x.taps[k];
                let w = wz * wy * wx;
                let idx = (iz as usize) * (d1 * d2) + (iy as usize) * d2 + (ix as usize);
                result += w * f64::from(flat_slice[idx]);
            }
        }
    }

    result as f32
}

/// Interpolate a single point in a 2D image.
fn interpolate_point_2d_flat<const A: usize, W: SincWindow>(
    flat_slice: &[f32],
    coords: &[f32],
    dims: &[usize],
) -> f32 {
    let (x, y) = (coords[0], coords[1]);
    let (d1, d0) = (dims[1], dims[0]);

    let weights_x = compute_sinc_weights::<A, W>(x, d1);
    let weights_y = compute_sinc_weights::<A, W>(y, d0);

    let mut result = 0.0f64;

    for i in 0..weights_y.len {
        let (iy, wy) = weights_y.taps[i];
        for j in 0..weights_x.len {
            let (ix, wx) = weights_x.taps[j];
            let w = wy * wx;
            let idx = (iy as usize) * d1 + (ix as usize);
            result += w * f64::from(flat_slice[idx]);
        }
    }

    result as f32
}

impl<B, const A: usize, W: SincWindow> Interpolator<B> for WindowedSincInterpolator<A, W>
where
    B: Backend,
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32>,
{
    fn interpolate(&self, data: &Tensor<f32, B>, indices: Tensor<f32, B>) -> Tensor<f32, B> {
        let shape = data.shape().to_vec();
        let rank = shape.len();
        assert!(
            matches!(rank, 2 | 3),
            "windowed sinc interpolation only supports 2D and 3D data"
        );

        let idx_shape = indices.shape();
        assert_eq!(idx_shape.len(), 2, "indices must be a 2D tensor [N, rank]");
        let n_points = idx_shape[0];
        let idx_rank = idx_shape[1];
        assert_eq!(idx_rank, rank, "indices rank must match data rank");
        if let Some(background) = zero_extent_output(&shape, n_points) {
            return background;
        }

        let data_contig = data
            .to_contiguous()
            .expect("interpolation requires host-accessible tensors");
        let flat_slice = data_contig.as_slice();
        let idx_contig = indices
            .to_contiguous()
            .expect("interpolation requires host-accessible tensors");
        let idx_slice = idx_contig.as_slice();

        let mut results = Vec::with_capacity(n_points);

        for i in 0..n_points {
            let coords = &idx_slice[i * rank..(i + 1) * rank];
            let value = match rank {
                3 => interpolate_point_3d_flat::<A, W>(flat_slice, coords, &shape),
                2 => interpolate_point_2d_flat::<A, W>(flat_slice, coords, &shape),
                _ => unreachable!(),
            };
            results.push(value);
        }

        Tensor::from_slice([n_points], &results)
            .expect("interpolation output length matches point count")
    }
}

/// Type alias for the commonly-used Lanczos-3 interpolator.
pub type SincInterpolator = LanczosInterpolator<3>;

/// Type alias for Lanczos-4 interpolator (higher quality, more expensive).
pub type Lanczos4Interpolator = LanczosInterpolator<4>;

/// Type alias for Lanczos-5 interpolator (highest quality, most expensive).
pub type Lanczos5Interpolator = LanczosInterpolator<5>;
