//! Voting binary image filter — cellular-automata label voting.
//!
//! # Mathematical Specification
//!
//! A **voting binary filter** applies a single-step cellular automaton to a
//! binary image using a cubic neighbourhood of half-width `radius`:
//!
//! Let `F` be the [`Foreground`] predicate and `N_fg(p)` the number of voxels
//! in the window of `p` (centre included) for which `F` holds.
//!
//! The output at `p` is:
//! ```text
//! I_out(p) = fg_out    if F(I(p))   AND  N_fg(p) >= survival_threshold
//!          = fg_out    if ¬F(I(p))  AND  N_fg(p) >= birth_threshold
//!          = bg_value  otherwise
//! ```
//!
//! where `fg_out` is [`Foreground::output_value`]. [`Foreground::Exactly`] is
//! ITK's `ForegroundValue` equality; [`Foreground::BINARY_MASK`] (`v > 0.5`)
//! lets a `255` mask vote (#1623).
//!
//! - `birth_threshold`: minimum foreground count for a background voxel to become foreground.
//! - `survival_threshold`: minimum foreground count for an existing foreground voxel to survive.
//!
//! # ITK Parity
//!
//! Corresponds to `itk::VotingBinaryImageFilter<TInputImage, TOutputImage>`.
//! ITK defaults: `Radius = 1`, `BirthThreshold = 1`, `SurvivalThreshold = 1`,
//! `ForegroundValue = 1`, `BackgroundValue = 0`.
//!
//! # Reference
//!
//! - Breu, H. et al. (1995). Linear time Euclidean distance algorithms.
//!   *IEEE Trans. PAMI* 17(5):529–533.

use super::types::{Foreground, ForegroundValue};
use ritk_image::tensor::Backend;
use ritk_image::Image;
use ritk_tensor_ops::{extract_vec, rebuild};

/// Voting binary image filter.
///
/// Each voxel casts a "vote" by examining how many of its neighbours are foreground.
/// Background voxels may turn foreground (birth); foreground voxels may turn background
/// (death). A single iteration is applied.
#[derive(Debug, Clone)]
pub struct VotingBinaryImageFilter {
    /// Half-width of the cubic neighbourhood in voxels. Default 1.
    pub radius: usize,
    /// Minimum foreground neighbour count for a background voxel to become foreground.
    pub birth_threshold: usize,
    /// Minimum foreground neighbour count for a foreground voxel to survive.
    pub survival_threshold: usize,
    /// Foreground predicate. Default `Exactly(1.0)` (ITK `ForegroundValue = 1`).
    pub foreground: Foreground,
    /// Background intensity value. Default 0.0.
    pub background_value: f32,
}

impl VotingBinaryImageFilter {
    /// Construct with explicit parameters.
    pub fn new(
        radius: usize,
        birth_threshold: usize,
        survival_threshold: usize,
        foreground: impl Into<Foreground>,
        background_value: f32,
    ) -> Self {
        Self {
            radius,
            birth_threshold,
            survival_threshold,
            foreground: foreground.into(),
            background_value,
        }
    }
}

impl Default for VotingBinaryImageFilter {
    fn default() -> Self {
        Self::new(1, 1, 1, ForegroundValue::ONE, 0.0)
    }
}

impl VotingBinaryImageFilter {
    /// Apply a single voting step to a 3-D image.
    pub fn apply<B: Backend>(&self, image: &Image<f32, B, 3>) -> anyhow::Result<Image<f32, B, 3>> {
        let (vals, dims) = extract_vec(image)?;
        let out = voting_binary_vec(
            &vals,
            dims,
            self.radius,
            self.birth_threshold,
            self.survival_threshold,
            self.foreground,
            self.background_value,
        );
        Ok(rebuild(out, dims, image))
    }

    /// Coeus-native sister of [`VotingBinaryImageFilter::apply`].
    ///
    /// Runs the identical single voting step via the shared `voting_binary_vec`
    /// host core on the image's contiguous host buffer, so the result is
    /// bitwise-identical to the Coeus path. No tensor is constructed.
    /// Spatial metadata is preserved.
    ///
    /// # Errors
    /// Returns an error when the image tensor is not host-addressable/contiguous
    /// or the rebuilt image fails shape validation.
    pub fn apply_native<B>(
        &self,
        image: &ritk_image::Image<f32, B, 3>,
        backend: &B,
    ) -> anyhow::Result<ritk_image::Image<f32, B, 3>>
    where
        B: coeus_core::ComputeBackend,
        B::DeviceBuffer<f32>: coeus_core::CpuAddressableStorage<f32>,
    {
        let (r, birth, survival) = (self.radius, self.birth_threshold, self.survival_threshold);
        let fg = self.foreground;
        let bg = self.background_value;
        crate::native_support::map_flat_image(image, backend, move |vals, dims| {
            voting_binary_vec(vals, dims, r, birth, survival, fg, bg)
        })
    }
}

/// Substrate-agnostic host core for [`VotingBinaryImageFilter`].
///
/// One cellular-automaton voting step over a cubic neighbourhood of half-width
/// `r` (window includes the centre voxel, matching ITK): a background voxel is
/// born foreground when its foreground count reaches `birth`, a foreground voxel
/// dies when its count falls below `survival`. Voxels are classified once by
/// [`Foreground::classify`].
pub(crate) fn voting_binary_vec(
    vals: &[f32],
    dims: [usize; 3],
    r: usize,
    birth: usize,
    survival: usize,
    foreground: Foreground,
    bg: f32,
) -> Vec<f32> {
    let inside = foreground.classify(vals);
    let fg = foreground.output_value();
    let [nz, ny, nx] = dims;
    let slab = ny * nx;
    // PERF-378-01: parallelise over flat voxel index — each voxel reads a window from
    // vals (read-only) with no inter-voxel output dependencies; bit-identical to serial.
    moirai::map_collect_index_with::<moirai::Adaptive, _, _>(nz * ny * nx, |flat| {
        let iz = flat / slab;
        let rem = flat - iz * slab;
        let iy = rem / nx;
        let ix = rem - iy * nx;

        let is_fg = inside[flat];

        let z0 = iz.saturating_sub(r);
        let z1 = (iz + r).min(nz - 1);
        let y0 = iy.saturating_sub(r);
        let y1 = (iy + r).min(ny - 1);
        let x0 = ix.saturating_sub(r);
        let x1 = (ix + r).min(nx - 1);

        let mut fg_count = 0usize;
        for kz in z0..=z1 {
            for ky in y0..=y1 {
                for kx in x0..=x1 {
                    if inside[kz * slab + ky * nx + kx] {
                        fg_count += 1;
                    }
                }
            }
        }

        if !is_fg {
            if fg_count >= birth {
                fg
            } else {
                bg
            }
        } else if fg_count >= survival {
            fg
        } else {
            bg
        }
    })
}

// ── Tests ──────────────────────────────────────────────────────────────────────

#[cfg(test)]
#[path = "tests_voting_binary.rs"]
mod tests_voting_binary;
