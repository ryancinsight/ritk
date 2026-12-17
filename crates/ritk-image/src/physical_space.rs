//! Same-physical-space check for images that are compared voxel by voxel.
//!
//! Mirrors ITK's `ImageToImageFilter::VerifyInputInformation`, which requires
//! every input to share the first input's origin, spacing and direction within
//! a global coordinate tolerance of `1e-6` times the spacing and a direction
//! tolerance of `1e-6` (`itkImageToImageFilter.hxx`,
//! `GlobalDefaultCoordinateTolerance` and `GlobalDefaultDirectionTolerance`).
//! ritk also compares the acquisition coordinate map, since two images on the
//! same raster but different beam geometries do not share a physical space.
//! Like ITK, the check does not compare shapes: callers that pair voxels by
//! index check the shape themselves.

use anyhow::bail;
use coeus_core::{ComputeBackend, Scalar};

use crate::Image;

/// ITK's default coordinate tolerance, as a fraction of the smallest spacing.
pub const COORDINATE_TOLERANCE: f64 = 1e-6;
/// ITK's default direction-cosine tolerance.
pub const DIRECTION_TOLERANCE: f64 = 1e-6;

impl<T, B, const D: usize> Image<T, B, D>
where
    T: Scalar,
    B: ComputeBackend,
{
    /// Require `other` to occupy this image's physical space.
    ///
    /// Origin and spacing must agree within [`COORDINATE_TOLERANCE`] times this
    /// image's smallest spacing, each direction cosine within
    /// [`DIRECTION_TOLERANCE`], and the coordinate maps must be equal. Shapes
    /// are not compared.
    ///
    /// # Errors
    ///
    /// Returns an error naming both origins and spacings when the grids differ.
    pub fn ensure_same_physical_space<U, C>(&self, other: &Image<U, C, D>) -> anyhow::Result<()>
    where
        U: Scalar,
        C: ComputeBackend,
    {
        let spacing = self.spacing().to_array();
        let other_spacing = other.spacing().to_array();
        let tolerance =
            COORDINATE_TOLERANCE * spacing.iter().copied().fold(f64::INFINITY, f64::min);
        let close = |a: &[f64], b: &[f64], tolerance: f64| {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| (a - b).abs() <= tolerance)
        };
        let directions_match = self
            .direction()
            .iter()
            .zip(other.direction().iter())
            .all(|(a, b)| (a - b).abs() <= DIRECTION_TOLERANCE);
        if close(&spacing, &other_spacing, tolerance)
            && close(
                self.origin().as_slice(),
                other.origin().as_slice(),
                tolerance,
            )
            && directions_match
            && self.coordinate_map() == other.coordinate_map()
        {
            return Ok(());
        }
        bail!(
            "image grids differ: origin {:?} vs {:?}, spacing {:?} vs {:?}, or their direction \
             or coordinate map",
            other.origin().as_slice(),
            self.origin().as_slice(),
            other_spacing,
            spacing
        )
    }
}

#[cfg(test)]
mod tests {
    use crate::test_support::{curvilinear_image, metadata_only_image};
    use crate::Image;
    use coeus_core::SequentialBackend;
    use ritk_spatial::{Direction, Point, Spacing, Vector};

    type Image3 = Image<f32, SequentialBackend, 3>;

    fn image(origin: [f64; 3], spacing: [f64; 3]) -> Image3 {
        metadata_only_image(
            Point::new(origin),
            Spacing::new(spacing),
            Direction::identity(),
        )
    }

    #[test]
    fn identical_and_within_tolerance_grids_match() {
        let reference = image([1.0, 2.0, 3.0], [0.7, 0.7, 3.0]);
        assert!(reference
            .ensure_same_physical_space(&image([1.0, 2.0, 3.0], [0.7, 0.7, 3.0]))
            .is_ok());
        // 1e-7 mm is below 1e-6 · 0.7 mm.
        assert!(reference
            .ensure_same_physical_space(&image([1.0 + 1e-7, 2.0, 3.0], [0.7, 0.7, 3.0 + 1e-7]))
            .is_ok());
    }

    #[test]
    fn spacing_origin_direction_and_map_differences_are_rejected() {
        let reference = image([0.0; 3], [0.7, 0.7, 3.0]);
        // Same numbers in the other axis order: the #1235 class of mistake.
        assert!(reference
            .ensure_same_physical_space(&image([0.0; 3], [3.0, 0.7, 0.7]))
            .is_err());
        assert!(reference
            .ensure_same_physical_space(&image([0.0, 0.0, 1e-3], [0.7, 0.7, 3.0]))
            .is_err());
        let flipped: Image3 = metadata_only_image(
            Point::new([0.0; 3]),
            Spacing::new([0.7, 0.7, 3.0]),
            Direction::from_columns([
                Vector::new([-1.0, 0.0, 0.0]),
                Vector::new([0.0, 1.0, 0.0]),
                Vector::new([0.0, 0.0, 1.0]),
            ]),
        );
        assert!(reference.ensure_same_physical_space(&flipped).is_err());

        let beam = curvilinear_image();
        let cartesian: Image<f32, SequentialBackend, 2> =
            metadata_only_image(*beam.origin(), *beam.spacing(), *beam.direction());
        assert!(beam.ensure_same_physical_space(&beam).is_ok());
        assert!(beam.ensure_same_physical_space(&cartesian).is_err());
    }
}
