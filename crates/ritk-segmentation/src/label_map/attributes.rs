//! Per-object shape and intensity attributes.
//!
//! ITK computes these with `ShapeLabelMapFilter` and
//! `StatisticsLabelMapFilter`, storing them on each `ShapeLabelObject` and
//! `StatisticsLabelObject`. ritk computes the same attributes in
//! `ritk-statistics` with run-length kernels that the label image functions
//! use too: each object's lines go to the kernels as flat runs, so no dense
//! grid is painted and the cost follows the objects' lines and voxels, not
//! the grid. The map and the image functions cannot disagree.
//!
//! Each object is measured on its own voxels, as ITK's per-object filters
//! do: where objects overlap, the shared voxels count for each of them, and
//! any label value (0 or past 2^24 included) has attributes.

use std::borrow::Cow;
use std::ops::Range;

use anyhow::ensure;
use coeus_core::{ComputeBackend, CpuAddressableStorage};
use ritk_image::Image;
use ritk_statistics::{
    label_intensity_statistics_of_runs, label_shape_statistics_extended_of_runs,
    LabelIntensityStatistics, LabelShapeStatisticsExtended, StatisticsError,
};

use super::convert::offset;
use super::{LabelLine, LabelMap, LabelObject};

/// `object`, or an optimized copy when its lines are unsorted or overlap,
/// so its runs are disjoint.
fn with_disjoint_lines<const D: usize>(object: &LabelObject<D>) -> Cow<'_, LabelObject<D>> {
    let disjoint = |a: &LabelLine<D>, b: &LabelLine<D>| {
        let (a_index, b_index) = (a.index(), b.index());
        a_index < b_index
            && (a_index[..D - 1] != b_index[..D - 1]
                || a_index[D - 1] + a.length() <= b_index[D - 1])
    };
    if object
        .lines()
        .windows(2)
        .all(|pair| disjoint(&pair[0], &pair[1]))
    {
        Cow::Borrowed(object)
    } else {
        let mut optimized = object.clone();
        optimized.optimize();
        Cow::Owned(optimized)
    }
}

impl<const D: usize> LabelMap<D> {
    /// Apply `measure` to each object's disjoint flat runs, in parallel over
    /// objects, keeping the results in label order.
    fn measure_objects<R, M>(&self, measure: M) -> anyhow::Result<Vec<R>>
    where
        R: Send,
        M: Fn(u32, &mut dyn Iterator<Item = Range<usize>>) -> Result<Option<R>, StatisticsError>
            + Send
            + Sync,
    {
        let strides = self.strides()?;
        let objects: Vec<&LabelObject<D>> = self.objects.values().collect();
        // An object is worth a worker of its own; the default threshold of 1024
        // items would keep almost every label map on one thread.
        let measured = moirai::map_collect_index_with::<moirai::AdaptiveWithThreshold<2>, _, _>(
            objects.len(),
            |i| {
                let object = with_disjoint_lines(objects[i]);
                let mut runs = object.lines().iter().map(|line| {
                    let start = offset(line, &strides);
                    start..start + line.length()
                });
                measure(object.label(), &mut runs)
            },
        );
        Ok(measured
            .into_iter()
            .filter_map(Result::transpose)
            .collect::<Result<_, _>>()?)
    }

    /// Intensity attributes of each object over `intensity`, in label order:
    /// count, min, max, mean and standard deviation with `ddof` (1 for ITK's
    /// `StatisticsLabelObject`), by the kernel of
    /// [`compute_label_intensity_statistics_from_slices`](ritk_statistics::compute_label_intensity_statistics_from_slices).
    ///
    /// # Errors
    ///
    /// Returns an error when `intensity` is on another grid (shape, or
    /// geometry beyond ITK's tolerance), its voxels cannot be read on the
    /// host, or the grid's voxel offsets overflow `usize`.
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
        self.physical_space()
            .ensure_same(&intensity.physical_space())?;
        let voxels = intensity.data_cow_on(&B::default())?;
        self.measure_objects(|label, runs| {
            label_intensity_statistics_of_runs(label, runs, &voxels, ddof)
        })
    }
}

impl LabelMap<3> {
    /// Shape attributes of each object, in label order: voxel count,
    /// perimeter, roundness, flatness, elongation, Feret diameter, equivalent
    /// spherical radius and perimeter, principal moments and centroid, by the
    /// kernel of
    /// [`compute_label_shape_statistics_extended_from_slices`](ritk_statistics::compute_label_shape_statistics_extended_from_slices)
    /// with the map's spacing (`ShapeLabelMapFilter` conventions; lengths and
    /// areas are aequitas quantities per ADR 0074).
    ///
    /// # Errors
    ///
    /// Returns an error when the grid's voxel offsets overflow `usize`.
    pub fn shape_attributes(&self) -> anyhow::Result<Vec<LabelShapeStatisticsExtended>> {
        self.measure_objects(|label, runs| {
            label_shape_statistics_extended_of_runs(label, runs, self.shape, &self.spacing)
        })
    }
}

#[cfg(test)]
#[path = "tests_attributes.rs"]
mod tests;
