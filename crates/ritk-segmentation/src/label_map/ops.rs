//! Object-level label map operations.
//!
//! Each method works on the sparse objects in `O(objects · log objects)` plus
//! the lines it moves; none rasterises the grid. Ordering follows the image
//! filters that already compute the same result on label images:
//!
//! - [`LabelMap::relabel_consecutive`] matches [`relabel_consecutive`]
//!   (`itk::RelabelLabelMapFilter`).
//! - [`LabelMap::relabel_by_size`] matches [`RelabelComponentFilter`]
//!   (`itk::ShapeOpeningLabelMapFilter` then `itk::ShapeRelabelLabelMapFilter`
//!   on `NumberOfPixels`).
//! - [`LabelMap::keep_largest`] is `itk::ShapeKeepNObjectsLabelMapFilter` on
//!   `NumberOfPixels`.
//! - [`LabelMap::aggregate`] is `itk::AggregateLabelMapFilter`.
//!
//! Relabelling follows `itk::AttributeRelabelLabelMapFilter::GenerateData`:
//! new labels count up from 0 and skip the background value, so with
//! background 0 they are `1, 2, …`. Equal sizes break by ascending label, as
//! [`RelabelComponentFilter`] does; ITK leaves that order unspecified.
//!
//! [`relabel_consecutive`]: crate::relabel_consecutive
//! [`RelabelComponentFilter`]: crate::RelabelComponentFilter

use std::cmp::Reverse;
use std::collections::BTreeMap;

use super::{LabelMap, LabelObject};

impl<const D: usize> LabelMap<D> {
    /// Take the objects out, in ascending label order.
    fn take_objects(&mut self) -> Vec<LabelObject<D>> {
        std::mem::take(&mut self.objects).into_values().collect()
    }

    /// Objects sorted by voxel count, largest first, ties by ascending label.
    fn by_size(&mut self) -> Vec<LabelObject<D>> {
        let mut objects = self.take_objects();
        // Stable sort over ascending labels keeps the label tie-break.
        objects.sort_by_key(|object| Reverse(object.number_of_pixels()));
        objects
    }

    /// Put `objects` back with labels counting up from 0, skipping the
    /// background.
    fn relabel_in_order(&mut self, objects: Vec<LabelObject<D>>) {
        let mut relabelled = BTreeMap::new();
        let mut label = 0_u32;
        for mut object in objects {
            if label == self.background {
                label += 1;
            }
            object.set_label(label);
            relabelled.insert(label, object);
            label += 1;
        }
        self.objects = relabelled;
    }

    /// Relabel the objects consecutively in ascending label order
    /// (`RelabelLabelMapFilter`).
    pub fn relabel_consecutive(&mut self) {
        let objects = self.take_objects();
        self.relabel_in_order(objects);
    }

    /// Drop objects with fewer than `minimum_object_size` voxels, then
    /// relabel the rest by decreasing voxel count, so the largest object is
    /// first ([`RelabelComponentFilter`](crate::RelabelComponentFilter)).
    pub fn relabel_by_size(&mut self, minimum_object_size: usize) {
        let mut objects = self.by_size();
        objects.retain(|object| object.number_of_pixels() >= minimum_object_size);
        self.relabel_in_order(objects);
    }

    /// Keep the `n` objects with the most voxels and their labels
    /// (`ShapeKeepNObjectsLabelMapFilter`).
    pub fn keep_largest(&mut self, n: usize) {
        let mut objects = self.by_size();
        objects.truncate(n);
        self.objects = objects
            .into_iter()
            .map(|object| (object.label(), object))
            .collect();
    }

    /// Merge every object into the one with the lowest label
    /// (`AggregateLabelMapFilter`); its lines are then sorted and merged.
    pub fn aggregate(&mut self) {
        let mut objects = self.take_objects().into_iter();
        let Some(mut first) = objects.next() else {
            return;
        };
        for object in objects {
            first.absorb(object);
        }
        first.optimize();
        self.objects.insert(first.label(), first);
    }
}

#[cfg(test)]
#[path = "tests_ops.rs"]
mod tests;
