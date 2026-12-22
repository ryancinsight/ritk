//! Source-qualified quantitative PET point sampling on the registered grid.

use super::{PreparedImage, RegisteredImage, RegisteredViewer};
use crate::render::fusion::DisplayValueTransform;
use crate::render::reslice::sampling::nearest_voxel;
use crate::render::ResliceError;
use crate::LoadedVolume;
use anyhow::{ensure, Context, Result};
use ritk_statistics::population::{IntensityPopulation64, IntensitySummary64};

impl PreparedImage {
    #[inline]
    pub(super) fn nearest_source_voxel(
        &self,
        volume: &LoadedVolume,
        reference: [f64; 3],
    ) -> Result<Option<[usize; 3]>> {
        let coordinate = self
            .affine
            .patient_to_voxel(self.pull.map_point(reference)?);
        ensure!(
            coordinate.iter().all(|value| value.is_finite()),
            "non-finite registered voxel"
        );
        match nearest_voxel(coordinate, volume.shape) {
            Ok(voxel) => Ok(Some(voxel)),
            Err(ResliceError::OutOfVolume { .. }) => Ok(None),
            Err(error) => Err(error.into()),
        }
    }
}

#[inline]
pub(super) fn finite_suv(
    transform: DisplayValueTransform,
    volume: &LoadedVolume,
    voxel: [usize; 3],
    value: f32,
) -> Option<f64> {
    transform
        .apply(volume, voxel, value)
        .filter(|v| v.is_finite())
}

impl RegisteredViewer {
    /// Sample body-weight-normalized SUV at an integer primary-grid voxel
    /// `[depth, row, column]` using the same nearest secondary source voxel
    /// and calibration as registered rendering. Values are independent of
    /// window, colormap, overlay opacity and label visibility.
    ///
    /// Returns `None` for non-SUV acquisitions, points outside the secondary
    /// field of view, padding or unavailable/nonfinite quantitative samples.
    /// Unknown acquisitions and out-of-bounds reference voxels are errors.
    /// This is a point sample, not a native PET-grid ROI statistic.
    pub fn sample_suvbw(
        &self,
        image: RegisteredImage,
        reference_voxel: [usize; 3],
    ) -> Result<Option<f64>> {
        let index = self.image_index(image)?;
        ensure!(
            reference_voxel
                .into_iter()
                .zip(self.workspace.primary().shape)
                .all(|(voxel, extent)| voxel < extent),
            "voxel outside reference grid"
        );
        let prepared = &self.images[index];
        let Some(transform) = prepared.suv else {
            return Ok(None);
        };
        let volume = self.volume(index).context("unknown registered image")?;
        let reference = self.images[0]
            .affine
            .voxel_to_patient(reference_voxel.map(|v| v as f64));
        let Some(voxel) = prepared.nearest_source_voxel(volume, reference)? else {
            return Ok(None);
        };
        Ok(native_suv_sample(transform, volume, voxel))
    }

    /// Iterate a nonempty, half-open box of native PET source voxels in
    /// depth/row/column order. Each source voxel is visited exactly once,
    /// without resampling onto the reference lattice or copying voxel storage.
    ///
    /// The bounds are native source indices, not primary-grid coordinates.
    /// Consumers must map physical ROIs to source indices before using this
    /// method. Padding and unavailable/nonfinite values are yielded as
    /// `None` so coverage can be counted separately from uptake statistics.
    /// Unknown or non-SUV acquisitions and invalid bounds are errors.
    pub fn native_suvbw_box(
        &self,
        image: RegisteredImage,
        start: [usize; 3],
        end: [usize; 3],
    ) -> Result<impl Iterator<Item = ([usize; 3], Option<f64>)> + '_> {
        let index = self.image_index(image)?;
        let transform = self.images[index]
            .suv
            .context("image has no qualified SUVbw")?;
        let volume = self.volume(index).context("unknown registered image")?;
        ensure!(
            start
                .into_iter()
                .zip(end)
                .zip(volume.shape)
                .all(|((lo, hi), extent)| lo < hi && hi <= extent),
            "invalid native SUVbw box"
        );
        Ok((start[0]..end[0])
            .flat_map(move |z| {
                (start[1]..end[1]).flat_map(move |y| (start[2]..end[2]).map(move |x| [z, y, x]))
            })
            .map(move |voxel| (voxel, native_suv_sample(transform, volume, voxel))))
    }


    /// Summarize source PET voxel centers inside a half-open, axis-aligned
    /// box in the primary physical LPS/mm frame. Each native source voxel
    /// contributes at most once; no intensity interpolation, resampling,
    /// temporary ROI or volume copy is used.
    ///
    /// Returns `None` if no source center intersects the box. If centers
    /// intersect but all are padding or unavailable, the summary reports
    /// zero admitted samples and the corresponding excluded count.
    /// This exact streaming reference implementation scans the source grid;
    /// it is not yet a latency-qualified interactive ROI implementation.
    pub fn reference_suvbw_box_summary(
        &self,
        image: RegisteredImage,
        min_mm: [f64; 3],
        max_mm: [f64; 3],
    ) -> Result<Option<IntensitySummary64>> {
        ensure!(
            min_mm
                .into_iter()
                .zip(max_mm)
                .all(|(lo, hi)| lo.is_finite() && hi.is_finite() && lo < hi),
            "invalid reference LPS SUVbw box"
        );
        let index = self.image_index(image)?;
        let prepared = &self.images[index];
        let transform = prepared.suv.context("image has no qualified SUVbw")?;
        let volume = self.volume(index).context("unknown registered image")?;
        let graph = self
            .workspace
            .snapshot()
            .registered_workspace
            .as_ref()
            .context("missing registered workspace")?;
        let source = if index == 0 {
            &graph.primary
        } else {
            &graph.secondary[index - 1]
        };
        let forward = graph.prepare_frame_to_reference(&source.frame)?;
        let mut population = IntensityPopulation64::default();
        for z in 0..volume.shape[0] {
            for y in 0..volume.shape[1] {
                for x in 0..volume.shape[2] {
                    let voxel = [z, y, x];
                    let source_mm = prepared.affine.voxel_to_patient(voxel.map(|v| v as f64));
                    let point = forward.map_point(source_mm)?;
                    if point
                        .into_iter()
                        .zip(min_mm.into_iter().zip(max_mm))
                        .all(|(v, (lo, hi))| lo <= v && v < hi)
                    {
                        let sample = native_suv_sample(transform, volume, voxel);
                        population.push_if(sample.unwrap_or_default(), sample.is_some());
                    }
                }
            }
        }
        Ok(population.summary())
    }

    /// Summarize a nonempty native PET box using each admitted source voxel
    /// exactly once. All quantities retain calibrated f64 precision.
    ///
    /// Population SD (not sample SD) is reported. For an entirely excluded
    /// box, count is zero, excluded is the box size, and statistics are NaN.
    /// Bounds are source indices; no physical ROI mapping is implied.
    pub fn native_suvbw_box_summary(
        &self,
        image: RegisteredImage,
        start: [usize; 3],
        end: [usize; 3],
    ) -> Result<IntensitySummary64> {
        let mut population = IntensityPopulation64::default();
        for (_, sample) in self.native_suvbw_box(image, start, end)? {
            population.push_if(sample.unwrap_or_default(), sample.is_some());
        }
        population.summary().context("native SUVbw box is empty")
    }
}

#[inline]
fn native_suv_sample(
    transform: DisplayValueTransform,
    volume: &LoadedVolume,
    voxel @ [z, y, x]: [usize; 3],
) -> Option<f64> {
    let value = volume.pixel_at(z, y, x);
    if !value.is_finite() || volume.is_padding_at(voxel) {
        return None;
    }
    finite_suv(transform, volume, voxel, value)
}
