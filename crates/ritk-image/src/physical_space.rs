//! Same-physical-space check for images that are compared voxel by voxel.
//!
//! Follows ITK's `ImageToImageFilter::VerifyInputInformation` and
//! `ImageBase::IsCongruentImageGeometry`, which require every input to share
//! the first input's origin, spacing and direction within a coordinate
//! tolerance of `1e-6` times a spacing and a direction tolerance of `1e-6`
//! (`itkImageToImageFilter.hxx`, `GlobalDefaultCoordinateTolerance` and
//! `GlobalDefaultDirectionTolerance`). ITK scales the coordinate tolerance by
//! `GetSpacing()[0]`, the x spacing (ritk tensor axis `D - 1`); ritk scales it
//! by the smallest spacing, so it is equal to ITK when x is the finest axis and
//! stricter than ITK otherwise.
//! ritk also compares the acquisition coordinate map, since two images on the
//! same raster but different beam geometries do not share a physical space.
//! Like ITK, the check does not compare shapes: callers that pair voxels by
//! index check the shape themselves.

use anyhow::bail;
use coeus_core::{ComputeBackend, Scalar};

use ritk_spatial::{CoordinateMap, Direction, Point, Spacing};

use crate::Image;

/// ITK's default coordinate tolerance, applied here as a fraction of the
/// smallest spacing (ITK uses the x spacing, so ritk is never looser).
pub const COORDINATE_TOLERANCE: f64 = 1e-6;
/// ITK's default direction-cosine tolerance.
pub const DIRECTION_TOLERANCE: f64 = 1e-6;

/// Where a grid sits in physical space: origin, spacing, direction and
/// acquisition coordinate map, borrowed from an [`Image`] or any other grid
/// holder (such as a label map), so one check owns the comparison.
#[derive(Debug, Clone, Copy)]
pub struct PhysicalSpace<'a, const D: usize> {
    /// Physical position of the first voxel.
    pub origin: &'a Point<D>,
    /// Voxel spacing in tensor order.
    pub spacing: &'a Spacing<D>,
    /// Direction cosines of the grid axes.
    pub direction: &'a Direction<D>,
    /// Acquisition coordinate map.
    pub coordinate_map: &'a CoordinateMap,
}

impl<const D: usize> PhysicalSpace<'_, D> {
    /// Require `other` to occupy this physical space.
    ///
    /// Origin and spacing must agree within [`COORDINATE_TOLERANCE`] times this
    /// grid's smallest spacing, each direction cosine within
    /// [`DIRECTION_TOLERANCE`], and the coordinate maps must be equal. Shapes
    /// are not compared.
    ///
    /// # Errors
    ///
    /// Returns an error naming both origins and spacings when the grids differ.
    pub fn ensure_same(&self, other: &PhysicalSpace<'_, D>) -> anyhow::Result<()> {
        let spacing = self.spacing.to_array();
        let other_spacing = other.spacing.to_array();
        let tolerance =
            COORDINATE_TOLERANCE * spacing.iter().copied().fold(f64::INFINITY, f64::min);
        let close = |a: &[f64], b: &[f64], tolerance: f64| {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| (a - b).abs() <= tolerance)
        };
        let directions_match = self
            .direction
            .iter()
            .zip(other.direction.iter())
            .all(|(a, b)| (a - b).abs() <= DIRECTION_TOLERANCE);
        if close(&spacing, &other_spacing, tolerance)
            && close(self.origin.as_slice(), other.origin.as_slice(), tolerance)
            && directions_match
            && self.coordinate_map == other.coordinate_map
        {
            return Ok(());
        }
        bail!(
            "image grids differ: origin {:?} vs {:?}, spacing {:?} vs {:?}, or their direction \
             or coordinate map",
            other.origin.as_slice(),
            self.origin.as_slice(),
            other_spacing,
            spacing
        )
    }
}

impl<T, B, const D: usize> Image<T, B, D>
where
    T: Scalar,
    B: ComputeBackend,
{
    /// This image's placement in physical space.
    #[must_use]
    pub fn physical_space(&self) -> PhysicalSpace<'_, D> {
        PhysicalSpace {
            origin: self.origin(),
            spacing: self.spacing(),
            direction: self.direction(),
            coordinate_map: self.coordinate_map(),
        }
    }

    /// Require `other` to occupy this image's physical space
    /// ([`PhysicalSpace::ensure_same`]).
    ///
    /// # Errors
    ///
    /// Returns an error naming both origins and spacings when the grids differ.
    pub fn ensure_same_physical_space<U, C>(&self, other: &Image<U, C, D>) -> anyhow::Result<()>
    where
        U: Scalar,
        C: ComputeBackend,
    {
        self.physical_space().ensure_same(&other.physical_space())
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
    fn tolerance_scales_with_the_smallest_spacing_not_itk_x_spacing() {
        // Tensor order [z, y, x]: x (ITK's `GetSpacing()[0]`) is 3.0 mm, the
        // finest axis 0.7 mm. ITK accepts an offset up to 3e-6 mm here; ritk
        // stops at 0.7e-6 mm, so a 2e-6 mm origin offset is rejected.
        let reference = image([0.0; 3], [0.7, 0.7, 3.0]);
        assert!(reference
            .ensure_same_physical_space(&image([0.0, 0.0, 2e-6], [0.7, 0.7, 3.0]))
            .is_err());
        assert!(reference
            .ensure_same_physical_space(&image([0.0, 0.0, 0.5e-6], [0.7, 0.7, 3.0]))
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

    /// A grid held as loose fields (as a label map holds it) compares like
    /// the image it came from, without building an image.
    #[test]
    fn a_borrowed_physical_space_compares_like_its_image() {
        let reference = image([1.0, 2.0, 3.0], [0.7, 0.7, 3.0]);
        let map = ritk_spatial::CoordinateMap::Cartesian;
        let loose = super::PhysicalSpace {
            origin: reference.origin(),
            spacing: reference.spacing(),
            direction: reference.direction(),
            coordinate_map: &map,
        };
        assert!(loose.ensure_same(&reference.physical_space()).is_ok());
        let moved = image([1.0, 2.0, 4.0], [0.7, 0.7, 3.0]);
        assert!(loose.ensure_same(&moved.physical_space()).is_err());
    }
}
