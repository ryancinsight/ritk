//! In-bounds mask computation for out-of-bounds zero-padding.
//!
//! Shared out-of-bounds handling policy for interpolation kernels.

use coeus_core::CpuAddressableStorage;
use ritk_image::tensor::{Backend, Tensor};

/// Whether a continuous index `c` along an axis of `n` samples lies inside the
/// image for [`OutOfBoundsMode::ZeroPad`].
///
/// The window is the voxel footprint `[-0.5, n - 0.5)`, matching ITK's
/// `ImageFunction::IsInsideBuffer(ContinuousIndex)` (`[start - 0.5,
/// end + 0.5)`). Every zero-pad kernel and [`compute_oob_mask`] use this one
/// predicate so their masks agree. A NaN coordinate is outside.
#[inline]
#[must_use]
pub fn in_zero_pad_window(c: f32, n: usize) -> bool {
    c >= -0.5 && c < n as f32 - 0.5
}

/// Output of an interpolator over an image with no samples, or `None` when
/// every axis of `shape` is non-empty.
///
/// An image with a zero extent on any axis (for example a degenerate
/// `BinShrink` output) has no voxel inside its buffer and no edge voxel to
/// extend, so every query point gets the background value `0.0` under both
/// [`OutOfBoundsMode`]s. This is ITK's `ResampleImageFilter` behaviour: it
/// evaluates the interpolator only where `IsInsideBuffer` holds, which an
/// empty buffer never does, and otherwise writes `DefaultPixelValue` (zero).
/// Every `Interpolator` in this crate calls this before reading the image, so
/// no kernel indexes an empty buffer (#1463).
#[must_use]
pub(crate) fn zero_extent_output<B: Backend>(
    shape: &[usize],
    n_points: usize,
) -> Option<Tensor<f32, B>>
where
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32>,
{
    shape.contains(&0).then(|| {
        Tensor::from_slice([n_points], &vec![0.0; n_points])
            .expect("interpolation output length matches point count")
    })
}

/// Compute a `{0.0, 1.0}` in-bounds mask for voxel indices.
///
/// Returns an `[N]` float tensor: `1.0` for in-bounds coordinates and `0.0`
/// otherwise, using the [`in_zero_pad_window`] footprint on every axis. Index columns are innermost-first (`[x, y, z]`) while `shape`
/// remains row-major (`[z, y, x]`).
#[must_use]
pub fn compute_oob_mask<B: Backend>(indices: &Tensor<f32, B>, shape: &[usize]) -> Tensor<f32, B>
where
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32>,
{
    let idx_shape = indices.shape();
    assert_eq!(idx_shape.len(), 2, "indices must be rank-2 [N, D]");
    let n = idx_shape[0];
    let rank = idx_shape[1];
    assert_eq!(rank, shape.len(), "index rank must match image rank");

    let indices = indices
        .to_contiguous()
        .expect("interpolation requires host-accessible tensors");
    let values = indices.as_slice();
    let mut mask = vec![1.0; n];
    for sample in 0..n {
        for axis in 0..rank {
            let coordinate = values[sample * rank + (rank - 1 - axis)];
            if !in_zero_pad_window(coordinate, shape[axis]) {
                mask[sample] = 0.0;
                break;
            }
        }
    }
    Tensor::from_slice([n], &mask).expect("interpolation output length matches point count")
}

/// Out-of-bounds handling policy for interpolation kernels.
///
/// - `ZeroPad`: coordinates outside the image extent produce output 0.
/// - `Clamp`: coordinates outside the image extent are clamped to the
///   nearest valid boundary value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutOfBoundsMode {
    /// Return 0 for out-of-bounds coordinates.
    ZeroPad,
    /// Clamp out-of-bounds coordinates to the nearest valid boundary.
    Clamp,
}
