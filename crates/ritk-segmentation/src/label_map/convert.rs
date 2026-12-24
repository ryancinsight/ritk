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
//! same rule as [`RelabelComponentFilter`](crate::RelabelComponentFilter)).

use std::collections::btree_map::Entry;

use anyhow::ensure;
use coeus_core::ComputeBackend;
use ritk_image::Image;

use super::{LabelLine, LabelMap, LabelObject};

/// Largest label an `f32` voxel holds exactly.
pub(crate) const MAX_EXACT_LABEL: u32 = 1 << 24;

/// The label a voxel value encodes, or an error for a value that is not one.
fn label_of(value: f32) -> anyhow::Result<u32> {
    ensure!(
        value.is_finite()
            && value >= 0.0
            && value.fract() == 0.0
            && value <= MAX_EXACT_LABEL as f32,
        "label values must be finite non-negative integers no larger than 2^24, got {value}"
    );
    Ok(value as u32)
}

/// The voxel value that encodes `label`, or an error past 2^24.
pub(crate) fn value_of(label: u32) -> anyhow::Result<f32> {
    ensure!(
        label <= MAX_EXACT_LABEL,
        "label {label} is larger than 2^24 and cannot be written to an f32 image exactly"
    );
    Ok(label as f32)
}

/// Row-major strides of `shape`.
pub(crate) fn strides<const D: usize>(shape: [usize; D]) -> [usize; D] {
    let mut strides = [1; D];
    for axis in (0..D.saturating_sub(1)).rev() {
        strides[axis] = strides[axis + 1] * shape[axis + 1];
    }
    strides
}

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
        // Leading D - 1 coordinates of the current row, advanced like an odometer.
        let mut row = [0usize; D];
        for row_values in values.chunks_exact(row_length) {
            let mut start = 0;
            while start < row_length {
                let value = row_values[start];
                let mut end = start + 1;
                // Compare bit patterns so a NaN run stops at once and fails below.
                while end < row_length && row_values[end].to_bits() == value.to_bits() {
                    end += 1;
                }
                let label = label_of(value)?;
                if label != self.background {
                    let mut index = row;
                    index[D - 1] = start;
                    let line = LabelLine::new(index, end - start);
                    match self.objects.entry(label) {
                        Entry::Occupied(mut object) => object.get_mut().add_line(line),
                        Entry::Vacant(slot) => {
                            slot.insert(LabelObject::with_lines(label, vec![line]));
                        }
                    }
                }
                start = end;
            }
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
        let strides = strides(self.shape);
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
