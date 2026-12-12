//! Pointer-voxel intensity lookup SSOT.
//!
//! This module provides a pure, testable function for reading the voxel intensity
//! value at a given 3D image coordinate, with automatic boundary clamping and
//! out-of-bounds safety.
//!
//! # Intensity semantics
//!
//! The intensity returned is the raw normalized voxel value stored in the loaded
//! volume (typically HU for CT, or relative intensity for MR). Boundary voxels
//! return their actual value; out-of-bounds accesses return `0.0`.

use crate::LoadedVolume;

/// Retrieve the voxel intensity value at the given 3D image coordinate.
///
/// # Parameters
///
/// - `vol` — loaded 3D medical image volume.
/// - `voxel` — 3D voxel index as `[d, r, c]` (depth/z, row/y, column/x) in pixels.
///
/// # Returns
///
/// The normalized intensity value (HU or relative) at the voxel, or `0.0` if the
/// coordinate lies outside the volume bounds.
///
/// # Boundary behaviour
///
/// Voxel coordinates are clamped to the valid index range `[0, shape[i])` before
/// lookup, so any negative or over-limit coordinate returns `0.0`.
///
/// # Formula
///
/// ```text
/// d_clamped = clamp(d, 0, shape[0] − 1)
/// r_clamped = clamp(r, 0, shape[1] − 1)
/// c_clamped = clamp(c, 0, shape[2] − 1)
/// idx = ((d × shape[1] + r) × shape[2] + c) × channels
/// intensity = pixels[idx]  if idx < pixels.len(), else 0.0
/// ```
///
/// The buffer is interleaved `[depth, rows, cols, channels]`, so for a
/// multi-channel (e.g. RGB) volume the first-channel sample is returned, the
/// same value as [`LoadedVolume::pixel_at`].
pub fn intensity_at_voxel(vol: &LoadedVolume, voxel: [usize; 3]) -> f32 {
    let [d, r, c] = voxel;
    let [depth, height, width] = vol.shape;

    // Out-of-bounds: return 0.0
    if d >= depth || r >= height || c >= width {
        return 0.0;
    }

    // Linear index into the interleaved row-major buffer
    // [depth, rows, cols, channels]: first channel of voxel (d, r, c).
    let channels = usize::from(vol.channels.max(1));
    let idx = ((d * height + r) * width + c) * channels;

    // Safe access with bounds check
    vol.data.get(idx).copied().unwrap_or(0.0)
}

#[cfg(test)]
#[path = "tests_pointer_intensity.rs"]
mod tests;
