//! Label image ↔ label map conversions.
//!
//! - [`LabelMap::from_label_image`] follows `itk::LabelImageToLabelMapFilter`:
//!   every voxel that differs from the background joins the object of its
//!   value, scanned in raster order so each object's lines are maximal runs
//!   along the fastest axis, already sorted.
//! - [`LabelMap::to_label_image`] follows `itk::LabelMapToLabelImageFilter`:
//!   the output starts as the background value and each object's lines are
//!   painted in ascending label order, so the higher label wins on overlap.
//!
//! SimpleITK's `LabelImageToLabelMap` defaults the background to 0, as here.
//! Labels live in `f32` voxels, so a label must be a non-negative integer no
//! larger than 2^24, the range where `f32` holds every integer exactly (the
//! crate-wide rule of the label filters, such as
//! [`RelabelComponentFilter`](crate::RelabelComponentFilter)).

use std::collections::btree_map::Entry;

use coeus_core::ComputeBackend;
use ritk_image::Image;
use ritk_statistics::try_for_each_run;

use super::{LabelLine, LabelMap, LabelObject};
use crate::label_value::{label_of, value_of};

/// Flat offset of a line's first voxel.
pub(crate) fn offset<const D: usize>(line: &LabelLine<D>, strides: &[usize; D]) -> usize {
    line.index().iter().zip(strides).map(|(i, s)| i * s).sum()
}

impl<const D: usize> LabelMap<D> {
    /// Build a label map from a label image (`LabelImageToLabelMapFilter`).
    ///
    /// The map takes the image's grid. One raster pass emits one line per
    /// run of equal labels; no per-voxel allocation.
    ///
    /// # Errors
    ///
    /// Returns an error when the voxels cannot be read on the host or a
    /// voxel is not a label: a finite non-negative integer no larger than
    /// 2^24, the range where `f32` holds every integer exactly.
    pub fn from_label_image<B>(image: &Image<f32, B, D>, background: u32) -> anyhow::Result<Self>
    where
        B: ComputeBackend + Default,
    {
        let values = image.data_cow_on(&B::default())?;
        let mut map = Self::new(
            image.shape(),
            *image.origin(),
            *image.spacing(),
            *image.direction(),
            background,
        )
        .with_coordinate_map(image.coordinate_map().clone())?;
        map.scan(&values)?;
        Ok(map)
    }

    /// Fill the (empty) map from row-major voxel values.
    fn scan(&mut self, values: &[f32]) -> anyhow::Result<()> {
        let row_length = self.shape[D - 1];
        if row_length == 0 {
            return Ok(());
        }
        let background = self.background;
        let objects = &mut self.objects;
        // Leading D - 1 coordinates of the current row, advanced like an odometer.
        let mut row = [0usize; D];
        for row_values in values.chunks_exact(row_length) {
            // Runs compare bit patterns, so a run of one NaN pattern is one
            // run; `label_of` then rejects it with every other non-label.
            try_for_each_run(row_values, f32::to_bits, |run, bits| {
                let label = label_of(f32::from_bits(bits))?;
                if label != background {
                    let mut index = row;
                    index[D - 1] = run.start;
                    let line = LabelLine::new(index, run.len());
                    match objects.entry(label) {
                        Entry::Occupied(mut object) => object.get_mut().add_line(line),
                        Entry::Vacant(slot) => {
                            slot.insert(LabelObject::with_lines(label, vec![line]));
                        }
                    }
                }
                anyhow::Ok(())
            })?;
            for axis in (0..D - 1).rev() {
                row[axis] += 1;
                if row[axis] < self.shape[axis] {
                    break;
                }
                row[axis] = 0;
            }
        }
        Ok(())
    }

    /// Paint the map into a label image (`LabelMapToLabelImageFilter`).
    ///
    /// The image takes the map's grid, coordinate map included.
    ///
    /// # Errors
    ///
    /// Returns an error when the background or a label is larger than 2^24,
    /// or the image cannot be built on `B`.
    pub fn to_label_image<B>(&self) -> anyhow::Result<Image<f32, B, D>>
    where
        B: ComputeBackend + Default,
    {
        let mut values = vec![value_of(self.background)?; self.voxel_count()];
        let strides = self.strides()?;
        for object in self.objects.values() {
            let value = value_of(object.label())?;
            for line in object.lines() {
                let start = offset(line, &strides);
                values[start..start + line.length()].fill(value);
            }
        }
        Image::from_flat(
            values,
            self.shape,
            self.origin,
            self.spacing,
            self.direction,
        )?
        .with_coordinate_map(self.coordinate_map.clone())
    }
}

#[cfg(test)]
#[path = "tests_convert.rs"]
mod tests;
