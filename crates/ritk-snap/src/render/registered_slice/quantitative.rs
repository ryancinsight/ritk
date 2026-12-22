//! Source-qualified quantitative PET point sampling on the registered grid.

use super::{PreparedImage, RegisteredImage, RegisteredViewer};
use crate::render::fusion::DisplayValueTransform;
use crate::render::reslice::sampling::nearest_voxel;
use crate::render::ResliceError;
use crate::LoadedVolume;
use anyhow::{ensure, Context, Result};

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
        let Some(voxel @ [z, y, x]) = prepared.nearest_source_voxel(volume, reference)? else {
            return Ok(None);
        };
        let value = volume.pixel_at(z, y, x);
        if !value.is_finite() || volume.is_padding_at(voxel) {
            return Ok(None);
        }
        Ok(finite_suv(transform, volume, voxel, value))
    }
}
