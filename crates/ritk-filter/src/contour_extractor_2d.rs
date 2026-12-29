//! Marching-squares iso-contour extraction from a 2-D scalar image.
//!
//! # Mathematical Specification
//!
//! Given a 2-D scalar image I(y, x) and a contour value c, extracts all line
//! segments forming the iso-contour `{(y, x) : I(y, x) = c}` using the
//! marching-squares algorithm.
//!
//! Gaia handles canonical shared edges and isolates interior corners in
//! saddle cells. Use the index extractor only. The returned coordinates
//! remain pixel counts even if the source has a nontrivial physical frame.
//! Loop starting vertex and traversal direction are unspecified.
//!
//! ## Input convention
//!
//! The image must have shape `[1, ny, nx]` (z = 0 slice of a 3-D volume).
//! The z = 0 layer is extracted and treated as the 2-D input plane.
//!
//! ## References
//! - Lorensen, W.E. & Cline, H.E. (1987). "Marching cubes: A high-resolution 3D
//!   surface construction algorithm." *SIGGRAPH '87*, pp. 163–169.
//! - Maple, C. (2003). "Geometric design and space planning using the marching
//!   squares and marching cube algorithms." *Proc. ICCGM 2003*.

use gaia::domain::geometry::isosurface::{IsoContourOptions, marching_squares_index};

use ritk_image::Image;
use ritk_image::tensor::Backend;
use ritk_tensor_ops::extract_vec_infallible;

// ── Public types ──────────────────────────────────────────────────────────────

/// A 2-D point `(y, x)` in pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContourPoint {
    /// Row coordinate (y axis).
    pub y: f32,
    /// Column coordinate (x axis).
    pub x: f32,
}

/// A closed or open polyline contour as an ordered sequence of [`ContourPoint`]s.
///
/// For a **closed** loop the first and last point are equal. For an **open**
/// polyline they differ. In both cases `len() >= 2`.
pub type Contour = Vec<ContourPoint>;

// ── Filter ────────────────────────────────────────────────────────────────────

/// Marching-squares iso-contour extractor for a 2-D image.
///
/// Operates on a 3-D image where `nz = 1`; the z = 0 slice is treated as the
/// 2-D input plane.
///
/// # Default
/// - `contour_value = 0.5`
#[derive(Debug, Clone)]
pub struct ContourExtractor2DImageFilter {
    /// Iso-contour value. Voxels with value > `contour_value` are "inside".
    pub contour_value: f32,
}

impl Default for ContourExtractor2DImageFilter {
    fn default() -> Self {
        Self { contour_value: 0.5 }
    }
}

impl ContourExtractor2DImageFilter {
    /// Extract iso-contours at `contour_value` from a 2-D image.
    ///
    /// `image` must have shape `[1, ny, nx]`. Returns a list of polyline contours
    /// in pixel coordinates (y, x). Closed loops have equal first and last points.
    ///
    /// # Panics
    /// Panics if the backend tensor cannot be converted to `f32`.
    pub fn apply<B: Backend>(&self, image: &Image<f32, B, 3>) -> Vec<Contour> {
        let (vals, dims) = extract_vec_infallible(image);
        let [_nz, ny, nx] = dims;
        debug_assert_eq!(_nz, 1, "ContourExtractor2DImageFilter requires nz = 1");

        // The z = 0 slice as a flat [ny × nx] row-major buffer.
        pixel_contours(&vals, ny, nx, self.contour_value)
    }

    /// Coeus-native counterpart to the legacy application method.
    pub fn apply_native<B>(
        &self,
        image: &ritk_image::Image<f32, B, 3>,
        _backend: &B,
    ) -> anyhow::Result<Vec<Contour>>
    where
        B: coeus_core::ComputeBackend,
        B::DeviceBuffer<f32>: coeus_core::CpuAddressableStorage<f32>,
    {
        let (vals, dims) = ritk_tensor_ops::native::extract_image_vec(image)?;
        let [_nz, ny, nx] = dims;
        debug_assert_eq!(_nz, 1, "ContourExtractor2DImageFilter requires nz = 1");

        Ok(pixel_contours(&vals, ny, nx, self.contour_value))
    }
}

fn pixel_contours(values: &[f32], ny: usize, nx: usize, level: f32) -> Vec<Contour> {
    // Preserve empty images and the legacy non-finite threshold policy.
    if nx < 2 || ny < 2 || !level.is_finite() {
        return Vec::new();
    }
    let options = IsoContourOptions::new(f64::from(level));
    marching_squares_index::<_, f32>(values, [nx, ny], [1, nx], &options)
        .expect("extracted image fills the first plane and the threshold is finite")
        .into_iter()
        .map(|line| {
            line.into_iter()
                .map(|[x, y]| ContourPoint {
                    y: y.into_base(),
                    x: x.into_base(),
                })
                .collect()
        })
        .collect()
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    use ritk_image::test_support as ts;
    use std::collections::HashSet;

    type B = coeus_core::SequentialBackend;

    #[test]
    fn asymmetric_pixel_axes_and_thresholds() {
        let data = [0., 0., 4., 0., 0., 4.];
        let paths = pixel_contours(&data, 2, 3, 1.);
        assert_eq!(paths.len(), 1);
        assert_eq!(paths[0].len(), 2);
        for y in [0., 1.] {
            assert!(paths[0].contains(&ContourPoint { y, x: 1.25 }));
        }
        assert!(pixel_contours(&data, 2, 3, f32::NAN).is_empty());
        assert!(pixel_contours(&[], 0, 0, 1.).is_empty());
    }

    /// A 5×5 step image: columns 0–1 = 0.0, columns 2–4 = 2.0.
    ///
    /// At contour value 1.0 the iso-contour is the vertical line x = 1.5.
    /// Cells at (y=0..3, x=1) each contribute one segment (y, 1.5)→(y+1, 1.5),
    /// which chains into a single open polyline with 5 points, all at x = 1.5.
    ///
    /// # Derivation
    /// Case 6 (TR+BR above, TL+BL below) fires for every cell column x=1:
    /// edges 0 (top) and 2 (bottom) are crossed at t=0.5 → x = 1 + 0.5 = 1.5.
    #[test]
    fn step_image_produces_one_vertical_contour() {
        let ny = 5usize;
        let nx = 5usize;
        // Columns 0,1 → 0.0; columns 2,3,4 → 2.0.
        let data: Vec<f32> = (0..ny)
            .flat_map(|_y| (0..nx).map(move |x| if x < 2 { 0.0_f32 } else { 2.0_f32 }))
            .collect();

        let image = ts::make_image::<f32, B, 3>(data, [1, ny, nx]);
        let filter = ContourExtractor2DImageFilter { contour_value: 1.0 };
        let contours = filter.apply(&image);

        assert_eq!(
            contours.len(),
            1,
            "expected exactly one contour, got {}",
            contours.len()
        );

        let pts = &contours[0];
        assert!(
            pts.len() >= 2,
            "contour must have at least 2 points, got {}",
            pts.len()
        );

        for p in pts {
            assert!(
                (p.x - 1.5).abs() < 1e-5,
                "all x coordinates must be 1.5, got x = {} at y = {}",
                p.x,
                p.y
            );
        }
    }

    /// A 4×4 image with a 2×2 square of 1.0 in the centre, surrounded by 0.0.
    ///
    /// At contour value 0.5, marching squares produces 8 crossing segments that
    /// chain into one closed loop of 8 unique vertices (9 points with first == last).
    ///
    /// # Derivation (verified analytically)
    /// Cell (0,0) case 4  → segment (0.5,1)→(1,0.5)
    /// Cell (0,1) case 12 → segment (0.5,2)→(0.5,1)
    /// Cell (0,2) case 8  → segment (1,2.5)→(0.5,2)
    /// Cell (1,0) case 6  → segment (1,0.5)→(2,0.5)
    /// Cell (1,2) case 9  → segment (1,2.5)→(2,2.5)
    /// Cell (2,0) case 2  → segment (2,0.5)→(2.5,1)
    /// Cell (2,1) case 3  → segment (2.5,2)→(2.5,1)
    /// Cell (2,2) case 1  → segment (2,2.5)→(2.5,2)
    /// All 8 segments chain into the closed loop:
    /// (0.5,1)→(1,0.5)→(2,0.5)→(2.5,1)→(2.5,2)→(2,2.5)→(1,2.5)→(0.5,2)→(0.5,1)
    #[test]
    fn square_block_produces_one_closed_loop() {
        #[rustfmt::skip]
        let data = vec![
            0.0_f32, 0.0, 0.0, 0.0,
            0.0,     1.0, 1.0, 0.0,
            0.0,     1.0, 1.0, 0.0,
            0.0,     0.0, 0.0, 0.0,
        ];

        let image = ts::make_image::<f32, B, 3>(data, [1, 4, 4]);
        let filter = ContourExtractor2DImageFilter { contour_value: 0.5 };
        let contours = filter.apply(&image);

        assert_eq!(
            contours.len(),
            1,
            "expected one closed loop, got {}",
            contours.len()
        );

        let pts = &contours[0];
        // Deduplicate to count geometrically distinct vertices.
        let unique: HashSet<(u32, u32)> =
            pts.iter().map(|p| (p.y.to_bits(), p.x.to_bits())).collect();
        assert!(
            unique.len() >= 4,
            "expected >= 4 unique vertices, got {} (total points = {})",
            unique.len(),
            pts.len()
        );
    }
}

#[cfg(test)]
#[path = "tests_contour_shared_crossings.rs"]
mod tests_contour_shared_crossings;
