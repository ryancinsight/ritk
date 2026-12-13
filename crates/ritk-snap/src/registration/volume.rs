//! Prepare a scalar registration input in its calibrated patient coordinates.
use crate::geometry::affine::AffineTransform as Grid;
use crate::render::reslice::sampling::validate_volume;
use crate::LoadedVolume;
use anyhow::{ensure, Result};
use std::sync::Arc;

/// Capture the scalar image and geometry without duplicating a study's DICOM headers.
pub(crate) fn scalar_input(source: &LoadedVolume) -> Result<LoadedVolume> {
    validate_volume(source)?;
    ensure!(
        source.shape.iter().all(|&n| n > 1),
        "Registration requires two 3D series."
    );
    if let Some(meta) = source.metadata.as_deref() {
        // Only the reader can qualify a rectified grid. Raw IPP steps
        // include in-plane shear, so use its orthogonal reconstruction
        // only when every plane retains a one-to-one source witness.
        let rectified = meta.modality.as_deref() == Some("CT")
            && meta.slice_sources.as_ref().is_some_and(|sources| {
                sources.len() == source.shape[0]
                    && sources
                        .iter()
                        .enumerate()
                        .all(|(i, s)| *s == ritk_io::SliceSource::Rectified(i))
            });
        if rectified {
            let [depth, rows, cols] = source.shape;
            ensure!(
                meta.dimensions == [rows, cols, depth]
                    && meta.origin_mm() == source.origin
                    && meta.spacing_mm() == source.spacing
                    && ritk_spatial::Direction::<3>::from_column_major(meta.direction)
                        .to_row_major()
                        == source.direction
                    && source.measurement_pixel_spacing().is_some()
                    && meta
                        .slices
                        .iter()
                        .all(|s| s.image_position_patient.is_some()
                            && s.image_orientation_patient.is_some()),
                "Rectified grid does not match its DICOM reconstruction."
            );
        } else {
            ensure!(
            matches!(source.measurement_spacing(), Some((_, Some(_)))),
            "Registration needs consistent DICOM slice positions, orientations and pixel spacing."
        );
        }
        ensure!(
            meta.slices.len() == source.shape[0],
            "Slice geometry is incomplete for this volume."
        );
    }
    Ok(LoadedVolume {
        data: Arc::clone(&source.data),
        shape: source.shape,
        channels: 1,
        spacing: source.spacing,
        origin: source.origin,
        direction: source.direction,
        modality: source.modality,
        metadata: None,
        acquired_planes: crate::AcquiredPlanes::Unqualified,
        source: None,
        patient_name: None,
        patient_id: None,
        study_date: None,
        series_description: None,
        series_time: None,
        patient_weight_kg: None,
        injected_dose_bq: None,
        radionuclide_half_life_s: None,
        radiopharmaceutical_start_time: None,
        decay_correction: None,
        padding: source.padding.clone(),
    })
}

pub(super) fn center(volume: &LoadedVolume, grid: Grid) -> [f64; 3] {
    grid.voxel_to_patient(volume.shape.map(|n| (n - 1) as f64 * 0.5))
}
