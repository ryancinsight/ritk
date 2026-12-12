//! Linear interpolation implementation.
//!
//! This module provides linear interpolation for 1D, 2D, 3D, and 4D data
//! using Coeus dynamic tensors. The implementation extracts data to the host,
//! performs the interpolation in CPU loops, and returns a Coeus tensor.

use super::BoundsPolicy;
use crate::interpolation::shared::{in_zero_pad_window, zero_extent_output, OutOfBoundsMode};
use coeus_core::{Backend, CpuAddressableStorage};
use coeus_tensor::Tensor;
use ritk_core::interpolation::Interpolator;
use serde::{Deserialize, Serialize};

/// Linear Interpolator.
///
/// Performs linear interpolation natively on the CPU.
/// When [`BoundsPolicy::Extend`] (the default), out-of-bounds coordinates are clamped to the
/// nearest edge voxel. When [`BoundsPolicy::ZeroPad`], samples outside the voxel footprint
/// `[-0.5, n - 0.5)` on any axis return `0.0` (see
/// [`crate::interpolation::shared::in_zero_pad_window`]), which prevents spurious correlation peaks in MI-based registration metrics.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct LinearInterpolator {
    /// Boundary handling policy. Default: `Extend`.
    pub bounds_policy: BoundsPolicy,
}

impl LinearInterpolator {
    /// Create a new linear interpolator with edge-clamping (default behaviour).
    pub fn new() -> Self {
        Self {
            bounds_policy: BoundsPolicy::Extend,
        }
    }

    /// Create a linear interpolator that returns `0.0` for out-of-bounds samples.
    pub fn new_zero_pad() -> Self {
        Self {
            bounds_policy: BoundsPolicy::ZeroPad,
        }
    }

    /// Builder-style setter for the bounds policy.
    pub fn with_bounds_policy(mut self, policy: BoundsPolicy) -> Self {
        self.bounds_policy = policy;
        self
    }
}

impl Default for LinearInterpolator {
    fn default() -> Self {
        Self::new()
    }
}

impl<B: Backend> Interpolator<B> for LinearInterpolator
where
    B::DeviceBuffer<f32>: CpuAddressableStorage<f32>,
{
    fn interpolate(&self, data: &Tensor<f32, B>, indices: Tensor<f32, B>) -> Tensor<f32, B> {
        let mode = self.bounds_policy.as_out_of_bounds_mode();
        let shape = data.shape().to_vec();
        let rank = shape.len();
        assert!(
            (1..=MAX_RANK).contains(&rank),
            "Linear interpolation only supports 1D-{MAX_RANK}D data"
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
        let data_slice = data_contig.as_slice();
        let idx_contig = indices
            .to_contiguous()
            .expect("interpolation requires host-accessible tensors");
        let idx_slice = idx_contig.as_slice();

        let mut results = vec![0.0f32; n_points];
        let strides = compute_strides(&shape);

        for i in 0..n_points {
            let coords = &idx_slice[i * rank..(i + 1) * rank];
            results[i] = interpolate_point(data_slice, &shape, &strides, coords, mode);
        }

        Tensor::from_slice([n_points], &results)
            .expect("interpolation output length matches point count")
    }
}

/// Compute row-major strides for a shape.
fn compute_strides(shape: &[usize]) -> Vec<usize> {
    let rank = shape.len();
    let mut strides = vec![1usize; rank];
    for d in (0..rank.saturating_sub(1)).rev() {
        strides[d] = strides[d + 1] * shape[d + 1];
    }
    strides
}

/// Highest data rank the linear kernel accepts.
///
/// Bounds both the entry check and the per-axis stack scratch, so the two
/// cannot drift apart. Four covers 3-D volumes with a time or channel axis;
/// beyond that the `2^rank` corner loop stops being a linear interpolation in
/// any practical sense.
const MAX_RANK: usize = 4;

/// Clamp a coordinate to the valid index range for an axis.
fn clamp_index(idx: f32, size: usize) -> usize {
    if size == 0 {
        return 0;
    }
    let max = (size - 1) as f32;
    let clamped = idx.clamp(0.0, max);
    clamped as usize
}

/// Linearly interpolate a single point.
fn interpolate_point(
    data: &[f32],
    shape: &[usize],
    strides: &[usize],
    coords: &[f32],
    mode: OutOfBoundsMode,
) -> f32 {
    let rank = shape.len();
    let zero_pad = mode == OutOfBoundsMode::ZeroPad;

    // Compute lower/upper integer indices and weights for each axis.
    // `coords` columns are innermost-first ([x, y, z]), while `shape` is
    // row-major ([z, y, x]); map axis `d` to coordinate `rank - 1 - d`.
    //
    // Stack scratch rather than `vec!`: this runs once per output sample, and
    // the vectors were measured at three real allocations per call — 300000
    // for 100000 points, not elided. Removing them is speed-neutral on one
    // thread (the allocator fast path is not this kernel's bottleneck), so the
    // reason to keep them off the heap is allocator traffic under parallel
    // resampling, which a single-threaded benchmark cannot show.
    //
    // Three flat arrays, not one array of structs: the struct-of-arrays layout
    // measured 2x faster than packing the three fields together, so the
    // original layout stays. `MAX_RANK` is the bound `interpolate` already
    // enforces on entry, so the buffers and the check cannot drift apart.
    let mut lower = [0usize; MAX_RANK];
    let mut upper = [0usize; MAX_RANK];
    let mut weights = [0.0f32; MAX_RANK];

    for d in 0..rank {
        let size = shape[d];
        let coord = coords[rank - 1 - d];
        let floor = coord.floor();
        let frac = coord - floor;
        let floor_c = floor as isize;
        // Saturating: `as isize` saturates for |coord| >= 2^63 or ±inf (#1463).
        let upper_c = floor_c.saturating_add(1);

        if zero_pad {
            // Voxel-footprint window shared with every zero-pad kernel (#1169);
            // the half-voxel margins clamp to the edge sample.
            if !in_zero_pad_window(coord, size) {
                return 0.0;
            }
            lower[d] = floor_c.clamp(0, size as isize - 1) as usize;
            upper[d] = upper_c.clamp(0, size as isize - 1) as usize;
        } else {
            lower[d] = clamp_index(floor, size);
            upper[d] = clamp_index(upper_c as f32, size);
        }
        weights[d] = frac.clamp(0.0, 1.0);
    }

    // Iterate over all 2^rank corners and accumulate weighted values.
    let mut result = 0.0f32;
    let corners = 1usize << rank;
    for corner in 0..corners {
        let mut offset = 0usize;
        let mut weight = 1.0f32;
        for d in 0..rank {
            let is_upper = (corner >> d) & 1 == 1;
            offset += if is_upper { upper[d] } else { lower[d] } * strides[d];
            weight *= if is_upper {
                weights[d]
            } else {
                1.0 - weights[d]
            };
        }
        result += data[offset] * weight;
    }

    result
}

#[cfg(test)]
mod tests_linear;
