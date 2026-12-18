//! Binary contour filter — foreground border voxels of binary objects.
//!
//! # Mathematical Specification
//!
//! Given a [`Foreground`] predicate `F`, a voxel `p` is a **border voxel** if:
//! - `F(I(p))` holds (is foreground), AND
//! - at least one in-bounds neighbour `q ∈ N(p)` fails `F(I(q))`.
//!
//! The connectivity topology `N(p)` is determined by [`Connectivity`]:
//! - [`Connectivity::Face6`] (default): 6-connected — 6 face-neighbours in ℤ³ (ITK default).
//! - [`Connectivity::Vertex26`]: 26-connected — all 26 neighbours within the unit cube.
//!
//! # ITK Parity
//!
//! Corresponds to `itk::BinaryContourImageFilter<TInputImage, TOutputImage>`.
//! ITK defaults: `FullyConnected = false`, `ForegroundValue = 1`, `BackgroundValue = 0`.
//!
//! Output: border voxels set to [`Foreground::output_value`]; all others 0.
//! [`Foreground::Exactly`] is ITK's `ForegroundValue` equality; the shared
//! predicate also offers [`Foreground::BINARY_MASK`] (`v > 0.5`), so a `255`
//! mask has a contour (#1623). ITK compares with `==`; ritk used a `1e-5`
//! tolerance before taking the shared predicate.
//!
//! # Reference
//!
//! - Malandain, G. & Bertrand, G. (1992). Fast characterization of 3D simple points.
//!   *ICPR 1992*.

use super::types::{Foreground, ForegroundValue};
use super::Connectivity;
use ritk_image::tensor::Backend;
use ritk_image::Image;
use ritk_tensor_ops::{extract_vec, rebuild};

/// Binary contour filter.
///
/// Marks only the border (surface) voxels of foreground objects.
/// Interior foreground voxels (fully surrounded by foreground) are set to 0.
#[derive(Debug, Clone)]
pub struct BinaryContourImageFilter {
    /// Neighbourhood connectivity topology (ITK default: `Face6`).
    pub connectivity: Connectivity,
    /// Foreground predicate. Default `Exactly(1.0)` (ITK `ForegroundValue = 1`).
    pub foreground: Foreground,
}

impl BinaryContourImageFilter {
    /// Construct with explicit parameters.
    pub fn new(connectivity: Connectivity, foreground: impl Into<Foreground>) -> Self {
        Self {
            connectivity,
            foreground: foreground.into(),
        }
    }

    /// Set connectivity.
    pub fn with_connectivity(mut self, connectivity: Connectivity) -> Self {
        self.connectivity = connectivity;
        self
    }

    /// Backward-compatible accessor for the former `fully_connected: bool` field.
    pub fn fully_connected(&self) -> bool {
        self.connectivity.fully_connected()
    }
}

impl Default for BinaryContourImageFilter {
    fn default() -> Self {
        Self::new(Connectivity::Face6, ForegroundValue::ONE)
    }
}

/// 6-connected face neighbours (±z, ±y, ±x).
const N6: [(i32, i32, i32); 6] = [
    (-1, 0, 0),
    (1, 0, 0),
    (0, -1, 0),
    (0, 1, 0),
    (0, 0, -1),
    (0, 0, 1),
];

/// 26-connected neighbours (all offsets in {-1,0,1}³ except (0,0,0)).
fn n26() -> Vec<(i32, i32, i32)> {
    let mut v = Vec::with_capacity(26);
    for dz in -1i32..=1 {
        for dy in -1i32..=1 {
            for dx in -1i32..=1 {
                if dz != 0 || dy != 0 || dx != 0 {
                    v.push((dz, dy, dx));
                }
            }
        }
    }
    v
}

impl BinaryContourImageFilter {
    /// Apply the binary contour filter to a 3-D image.
    pub fn apply<B: Backend>(&self, image: &Image<f32, B, 3>) -> anyhow::Result<Image<f32, B, 3>> {
        let (vals, dims) = extract_vec(image)?;
        Ok(rebuild(self.contour_values(&vals, dims), dims, image))
    }

    /// Apply binary contour extraction to a Coeus-native image.
    pub fn apply_native<B>(
        &self,
        image: &ritk_image::Image<f32, B, 3>,
        backend: &B,
    ) -> anyhow::Result<ritk_image::Image<f32, B, 3>>
    where
        B: coeus_core::ComputeBackend,
        B::DeviceBuffer<f32>: coeus_core::CpuAddressableStorage<f32>,
    {
        ritk_image::Image::from_flat_like_on(
            self.contour_values(image.data_slice()?, image.shape()),
            image,
            backend,
        )
    }

    /// Shared host core of [`Self::apply`] and [`Self::apply_native`]: every
    /// voxel is classified once by [`Foreground::classify`], then a foreground
    /// voxel with an in-bounds non-foreground neighbour is written as
    /// [`Foreground::output_value`].
    fn contour_values(&self, values: &[f32], [nz, ny, nx]: [usize; 3]) -> Vec<f32> {
        let inside = self.foreground.classify(values);
        let fg = self.foreground.output_value();
        let n26 = n26();
        let slab = ny * nx;
        let connectivity = self.connectivity;
        // PERF-378-01: parallelise over flat voxel index.
        moirai::map_collect_index_with::<moirai::Adaptive, _, _>(values.len(), |flat| {
            if !inside[flat] {
                return 0.0;
            }
            let iz = flat / slab;
            let rem = flat - iz * slab;
            let iy = rem / nx;
            let ix = rem - iy * nx;
            let is_background = |dz: i32, dy: i32, dx: i32| {
                let [z, y, x] = [iz as i32 + dz, iy as i32 + dy, ix as i32 + dx];
                z >= 0
                    && y >= 0
                    && x >= 0
                    && z < nz as i32
                    && y < ny as i32
                    && x < nx as i32
                    && !inside[z as usize * slab + y as usize * nx + x as usize]
            };
            let border = match connectivity {
                Connectivity::Vertex26 => n26.iter().any(|&(z, y, x)| is_background(z, y, x)),
                Connectivity::Face6 => N6.iter().any(|&(z, y, x)| is_background(z, y, x)),
            };
            if border {
                fg
            } else {
                0.0
            }
        })
    }
}

// ── Tests ──────────────────────────────────────────────────────────────────────

#[cfg(test)]
#[path = "tests_binary_contour.rs"]
mod tests_binary_contour;
