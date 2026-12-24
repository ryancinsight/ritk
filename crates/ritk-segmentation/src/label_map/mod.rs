//! ITK's label map object model: sparse label objects on an image grid.
//!
//! A [`LabelMap`] holds one [`LabelObject`] per label value, each storing its
//! voxels as run-length encoded [`LabelLine`]s, beside a background value and
//! the grid (shape, origin, spacing, direction and coordinate map) of the
//! label image it came from. It follows `itk::LabelMap`
//! (`Modules/Filtering/LabelMap/include/itkLabelMap.h`) and the SimpleITK
//! label-map filters built on it.
//!
//! - Conversions: [`LabelMap::from_label_image`] and
//!   [`LabelMap::to_label_image`] (`LabelImageToLabelMapFilter`,
//!   `LabelMapToLabelImageFilter`). Labels round-trip exactly; a label is a
//!   non-negative integer no larger than 2^24, where `f32` voxels are exact.
//! - Attributes: [`LabelMap::shape_attributes`] and
//!   [`LabelMap::intensity_attributes`] (`ShapeLabelMapFilter`,
//!   `StatisticsLabelMapFilter`) hand each object's lines to the
//!   `ritk-statistics` run-length kernels that the label image functions use
//!   too, so the two cannot disagree and no grid is painted. Objects with no
//!   voxels get no entry.
//! - Operations: [`LabelMap::relabel_consecutive`],
//!   [`LabelMap::relabel_by_size`], [`LabelMap::keep_largest`] and
//!   [`LabelMap::aggregate`] work on the objects without rasterising the
//!   grid, with the orderings of the matching label image filters. New
//!   labels count up from 0 and skip the background
//!   (`AttributeRelabelLabelMapFilter`); equal sizes break by ascending label.
//!
//! The dense editor buffer in `ritk-annotation` is a label *image*
//! (`ritk_annotation::LabelImage`), not this model (#1611).

mod attributes;
mod convert;
mod object;
mod ops;

use std::collections::BTreeMap;

use anyhow::ensure;
use ritk_core::spatial::{CoordinateMap, Direction, Point, Spacing};
use ritk_image::PhysicalSpace;

pub use object::{LabelLine, LabelObject};

/// Sparse label objects on an image grid (`itk::LabelMap`).
///
/// Objects are keyed by label value and iterate in ascending label order.
/// No object carries the background value. Every line lies inside the grid.
#[derive(Debug, Clone, PartialEq)]
pub struct LabelMap<const D: usize> {
    shape: [usize; D],
    origin: Point<D>,
    spacing: Spacing<D>,
    direction: Direction<D>,
    coordinate_map: CoordinateMap,
    background: u32,
    objects: BTreeMap<u32, LabelObject<D>>,
}

impl<const D: usize> LabelMap<D> {
    /// An empty map on a Cartesian grid.
    #[must_use]
    pub fn new(
        shape: [usize; D],
        origin: Point<D>,
        spacing: Spacing<D>,
        direction: Direction<D>,
        background: u32,
    ) -> Self {
        const { assert!(D > 0, "a label map needs at least one axis") };
        Self {
            shape,
            origin,
            spacing,
            direction,
            coordinate_map: CoordinateMap::Cartesian,
            background,
            objects: BTreeMap::new(),
        }
    }

    /// Replace the grid's acquisition coordinate map.
    ///
    /// # Errors
    ///
    /// Returns an error when the map is not meaningful at dimension `D`.
    pub fn with_coordinate_map(mut self, map: CoordinateMap) -> anyhow::Result<Self> {
        map.validate_dimensionality(D)?;
        self.coordinate_map = map;
        Ok(self)
    }

    /// Grid shape in tensor order.
    #[must_use]
    pub const fn shape(&self) -> [usize; D] {
        self.shape
    }

    /// Physical position of the first voxel.
    #[must_use]
    pub const fn origin(&self) -> &Point<D> {
        &self.origin
    }

    /// Voxel spacing in tensor order.
    #[must_use]
    pub const fn spacing(&self) -> &Spacing<D> {
        &self.spacing
    }

    /// Direction cosines of the grid axes.
    #[must_use]
    pub const fn direction(&self) -> &Direction<D> {
        &self.direction
    }

    /// Acquisition coordinate map of the grid.
    #[must_use]
    pub const fn coordinate_map(&self) -> &CoordinateMap {
        &self.coordinate_map
    }

    /// The grid's placement in physical space, for comparison with images.
    #[must_use]
    pub const fn physical_space(&self) -> PhysicalSpace<'_, D> {
        PhysicalSpace {
            origin: &self.origin,
            spacing: &self.spacing,
            direction: &self.direction,
            coordinate_map: &self.coordinate_map,
        }
    }

    /// Value of voxels that belong to no object (`GetBackgroundValue`).
    #[must_use]
    pub const fn background_value(&self) -> u32 {
        self.background
    }

    /// Number of objects (`GetNumberOfLabelObjects`).
    #[must_use]
    pub fn number_of_objects(&self) -> usize {
        self.objects.len()
    }

    /// Label values in ascending order (`GetLabels`).
    pub fn labels(&self) -> impl ExactSizeIterator<Item = u32> + '_ {
        self.objects.keys().copied()
    }

    /// Objects in ascending label order.
    pub fn objects(&self) -> impl ExactSizeIterator<Item = &LabelObject<D>> + '_ {
        self.objects.values()
    }

    /// The object with `label` (`GetLabelObject`), if any.
    #[must_use]
    pub fn object(&self, label: u32) -> Option<&LabelObject<D>> {
        self.objects.get(&label)
    }

    /// Insert `object`, returning the object it replaces (`AddLabelObject`).
    ///
    /// # Errors
    ///
    /// Returns an error when the object carries the background value or a
    /// line leaves the grid.
    pub fn insert(&mut self, object: LabelObject<D>) -> anyhow::Result<Option<LabelObject<D>>> {
        ensure!(
            object.label() != self.background,
            "label object {} carries the background value",
            object.label()
        );
        for line in object.lines() {
            let index = line.index();
            let inside = index.iter().zip(&self.shape).all(|(i, n)| i < n)
                && index[D - 1]
                    .checked_add(line.length())
                    .is_some_and(|end| end <= self.shape[D - 1]);
            ensure!(
                inside,
                "label {} line at {index:?} of length {} leaves grid {:?}",
                object.label(),
                line.length(),
                self.shape
            );
        }
        Ok(self.objects.insert(object.label(), object))
    }

    /// Remove and return the object with `label` (`RemoveLabel`).
    pub fn remove(&mut self, label: u32) -> Option<LabelObject<D>> {
        self.objects.remove(&label)
    }

    /// Row-major strides of the grid (`leto::Layout::c_contiguous`).
    fn strides(&self) -> anyhow::Result<[usize; D]> {
        let layout = leto::Layout::c_contiguous(self.shape)?;
        Ok(layout.strides().map(isize::unsigned_abs))
    }

    /// Number of voxels in the grid.
    fn voxel_count(&self) -> usize {
        self.shape.iter().product()
    }
}

#[cfg(test)]
#[path = "tests_map.rs"]
mod tests_map;
