//! Adapt the viewer's calibrated scalar data and reslice boundary rules.
use crate::geometry::affine::AffineTransform as Grid;
use crate::render::reslice::sampling::sample_volume;
use crate::render::{ResliceError, ResliceInterpolation};
use crate::LoadedVolume;
use anyhow::Result;
use ritk_registration::physical::{self, ScalarGrid};
use ritk_registration::AffineTransform;
use std::sync::atomic::AtomicBool;

pub(super) struct Image<'a>(pub(super) &'a LoadedVolume, pub(super) Grid);

impl ScalarGrid for Image<'_> {
    fn shape(&self) -> [usize; 3] {
        self.0.shape
    }

    fn data(&self) -> &[f32] {
        self.0.data.as_slice()
    }

    fn modality(&self) -> Option<&str> {
        self.0.modality.as_deref()
    }

    fn voxel_to_patient(&self, index: [f64; 3]) -> [f64; 3] {
        self.1.voxel_to_patient(index)
    }

    fn patient_to_voxel(&self, point: [f64; 3]) -> [f64; 3] {
        self.1.patient_to_voxel(point)
    }

    fn sample(&self, index: [f64; 3], linear: bool) -> Result<Option<f32>> {
        let interpolation = if linear {
            ResliceInterpolation::Linear
        } else {
            ResliceInterpolation::Nearest
        };
        match sample_volume(self.0, index, interpolation) {
            Ok(value) => Ok(Some(value)),
            Err(ResliceError::OutOfVolume { .. }) => Ok(None),
            Err(error) => Err(error.into()),
        }
    }

    fn has_padding(&self) -> bool {
        !self.0.padding.is_empty()
    }

    fn is_padding(&self, index: usize) -> bool {
        self.0.padding.is_padding(index) != Some(false)
    }
}

pub(crate) fn estimate(
    fixed: &LoadedVolume,
    moving: &LoadedVolume,
    fixed_grid: Grid,
    moving_grid: Grid,
    shared_frame: bool,
    cancelled: &AtomicBool,
) -> Result<AffineTransform> {
    physical::estimate(
        &Image(fixed, fixed_grid),
        &Image(moving, moving_grid),
        shared_frame,
        cancelled,
    )
}
