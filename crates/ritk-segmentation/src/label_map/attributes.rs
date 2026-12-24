//! Per-object shape and intensity attributes.
//!
//! ITK computes these with `ShapeLabelMapFilter` and
//! `StatisticsLabelMapFilter`, storing them on each `ShapeLabelObject` and
//! `StatisticsLabelObject`. ritk already computes the same attributes as free
//! functions over label images in `ritk-statistics`; these methods run those
//! functions on the map rather than reimplementing them, so the map and the
//! free functions cannot disagree.
//!
//! The map is painted once with each object's 1-based rank in label order
//! (higher label wins on overlap, as in
//! [`LabelMap::to_label_image`](super::LabelMap::to_label_image)), so label 0
//! and labels past 2^24 work too, then each result is tagged with its
//! object's real label.

use anyhow::ensure;
use coeus_core::{ComputeBackend, CpuAddressableStorage};
use ritk_image::Image;
use ritk_statistics::{
    compute_label_intensity_statistics_from_slices,
    compute_label_shape_statistics_extended_from_slices, LabelIntensityStatistics,
    LabelShapeStatisticsExtended,
};

use super::convert::{offset, strides, value_of};
use super::LabelMap;

impl<const D: usize> LabelMap<D> {
    /// Paint each object with its 1-based rank in label order; 0 elsewhere.
    fn rank_image(&self) -> anyhow::Result<(Vec<f32>, Vec<u32>)> {
        let count = u32::try_from(self.objects.len())?;
        value_of(count)?;
        let mut values = vec![0.0; self.voxel_count()];
        let strides = strides(self.shape);
        for (rank, object) in self.objects.values().enumerate() {
            let value = (rank + 1) as f32;
            for line in object.lines() {
                let start = offset(line, &strides);
                values[start..start + line.length()].fill(value);
            }
        }
        Ok((values, self.objects.keys().copied().collect()))
    }

    /// Intensity attributes of each object over `intensity`, in label order:
    /// count, min, max, mean and standard deviation with `ddof` (1 for ITK's
    /// `StatisticsLabelObject`), computed by
    /// [`compute_label_intensity_statistics_from_slices`].
    ///
    /// # Errors
    ///
    /// Returns an error when `intensity` is on another grid (shape, or
    /// geometry beyond ITK's tolerance), its voxels cannot be read on the
    /// host, or the map holds more than 2^24 objects.
    pub fn intensity_attributes<B>(
        &self,
        intensity: &Image<f32, B, D>,
        ddof: usize,
    ) -> anyhow::Result<Vec<LabelIntensityStatistics>>
    where
        B: ComputeBackend + Default,
        B::DeviceBuffer<f32>: CpuAddressableStorage<f32>,
    {
        ensure!(
            intensity.shape() == self.shape,
            "intensity shape {:?} differs from label map shape {:?}",
            intensity.shape(),
            self.shape
        );
        // The physical-space check compares geometry, not shape, so a
        // one-voxel image carries the map's grid to it.
        let backend = B::default();
        Image::from_flat_on(
            vec![0.0_f32],
            [1; D],
            self.origin,
            self.spacing,
            self.direction,
            &backend,
        )?
        .with_coordinate_map(self.coordinate_map.clone())?
        .ensure_same_physical_space(intensity)?;
        let voxels = intensity.data_cow_on(&backend)?;
        let (ranks, labels) = self.rank_image()?;
        let mut statistics = compute_label_intensity_statistics_from_slices(&ranks, &voxels, ddof);
        for entry in &mut statistics {
            entry.label = labels[entry.label as usize - 1];
        }
        Ok(statistics)
    }
}

impl LabelMap<3> {
    /// Shape attributes of each object, in label order: voxel count,
    /// perimeter, roundness, flatness, elongation, Feret diameter, equivalent
    /// spherical radius and perimeter, principal moments and centroid, as
    /// [`compute_label_shape_statistics_extended_from_slices`] computes them
    /// from the map's spacing (`ShapeLabelMapFilter` conventions; lengths and
    /// areas are aequitas quantities per ADR 0074).
    ///
    /// # Errors
    ///
    /// Returns an error when the map holds more than 2^24 objects.
    pub fn shape_attributes(&self) -> anyhow::Result<Vec<LabelShapeStatisticsExtended>> {
        let (ranks, labels) = self.rank_image()?;
        let mut statistics =
            compute_label_shape_statistics_extended_from_slices(&ranks, self.shape, &self.spacing);
        for entry in &mut statistics {
            entry.label = labels[entry.label as usize - 1];
        }
        Ok(statistics)
    }
}

#[cfg(test)]
#[path = "tests_attributes.rs"]
mod tests;
