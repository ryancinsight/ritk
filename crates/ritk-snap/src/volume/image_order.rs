//! Reorder acquired planes with the library image-sort permutation.

use anyhow::{anyhow, Result};
use ritk_io::format::dicom::{
    image_sort_permutation, parse_dicom_time_of_day, DicomSliceMetadata, DicomTag, ImageSortMode,
    ImageSortRecord,
};

use super::super::AcquiredPlanes;
use super::super::LoadedVolume;

/// Reorder axis-0 source instances. A resampled or unqualified volume is left
/// unchanged and reported as an error, because its planes are not the files.
pub(crate) fn reorder_acquired_planes(
    volume: &mut LoadedVolume,
    mode: ImageSortMode,
) -> Result<()> {
    if volume.acquired_planes != AcquiredPlanes::SourceInstances {
        return Err(anyhow!(
            "image sort applies to one source instance per plane"
        ));
    }
    let depth = volume.shape[0];
    let rows = volume.shape[1];
    let cols = volume.shape[2];
    let channels = volume.channels;
    let permutation = {
        let metadata = volume
            .metadata
            .as_ref()
            .ok_or_else(|| anyhow!("image sort requires DICOM slice metadata"))?;
        if metadata.slices.len() != depth || metadata.slice_sources.is_some() {
            return Err(anyhow!(
                "image sort applies to one source instance per plane"
            ));
        }
        let records = metadata.slices.iter().map(sort_record).collect::<Vec<_>>();
        image_sort_permutation(&records, mode)
    };
    if permutation
        .iter()
        .enumerate()
        .all(|(index, source)| *source == index)
    {
        return Ok(());
    }
    let voxels = rows
        .checked_mul(cols)
        .and_then(|plane| plane.checked_mul(usize::from(channels)))
        .ok_or_else(|| anyhow!("image plane size overflows"))?;
    let mut ordered = Vec::new();
    ordered
        .try_reserve_exact(volume.data.len())
        .map_err(|_| anyhow!("image sort allocation failed"))?;
    for source in &permutation {
        let start = source
            .checked_mul(voxels)
            .ok_or_else(|| anyhow!("image plane offset overflows"))?;
        let end = start
            .checked_add(voxels)
            .ok_or_else(|| anyhow!("image plane offset overflows"))?;
        let frame = volume
            .data
            .get(start..end)
            .ok_or_else(|| anyhow!("image plane is outside the volume"))?;
        ordered.extend_from_slice(frame);
    }
    *std::sync::Arc::make_mut(&mut volume.data) = ordered;
    let metadata = volume
        .metadata
        .as_mut()
        .ok_or_else(|| anyhow!("image sort requires DICOM slice metadata"))?;
    let mut slices: Vec<Option<_>> = std::mem::take(&mut metadata.slices)
        .into_iter()
        .map(Some)
        .collect();
    metadata.slices = permutation
        .into_iter()
        .map(|index| slices.get_mut(index).and_then(|slice| slice.take()))
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| anyhow!("image sort index is outside the series"))?;
    let position = metadata
        .slices
        .first()
        .and_then(|slice| slice.image_position_mm());
    if let Some(position) = position {
        volume.origin = position;
    }
    Ok(())
}

fn sort_record(slice: &DicomSliceMetadata) -> ImageSortRecord {
    ImageSortRecord {
        instance_number: slice.instance_number,
        position: slice.image_position_patient,
        orientation: slice.image_orientation_patient,
        acquisition_time: acquisition_time(slice),
        file_name: slice
            .path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned()),
    }
}

fn acquisition_time(slice: &DicomSliceMetadata) -> Option<aequitas::systems::si::quantities::Time> {
    for element in [0x0033_u16, 0x0032] {
        let text = slice
            .preservation
            .object
            .get(DicomTag::new(0x0008, element))
            .and_then(|node| node.value.as_text());
        if let Some(time) = text.and_then(parse_dicom_time_of_day) {
            return Some(time);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::reorder_acquired_planes;
    use crate::{AcquiredPlanes, LoadedVolume};
    use ritk_io::format::dicom::{DicomReadMetadata, DicomSliceMetadata, ImageSortMode};
    use std::path::PathBuf;
    use std::sync::Arc;

    #[test]
    fn instance_number_order_moves_the_source_planes() {
        let mut first = DicomSliceMetadata::default();
        first.instance_number = Some(2);
        first.path = PathBuf::from("b.dcm");
        let mut second = DicomSliceMetadata::default();
        second.instance_number = Some(1);
        second.path = PathBuf::from("a.dcm");
        let mut volume = LoadedVolume {
            data: Arc::new(vec![10.0, 20.0]),
            shape: [2, 1, 1],
            channels: 1,
            spacing: [1.0, 1.0, 1.0],
            origin: [0.0, 0.0, 0.0],
            direction: [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0],
            metadata: Some(Box::new(DicomReadMetadata {
                slices: vec![first, second],
                ..DicomReadMetadata::default()
            })),
            acquired_planes: AcquiredPlanes::SourceInstances,
            source: None,
            modality: None,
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
        };
        reorder_acquired_planes(&mut volume, ImageSortMode::InstanceNumber)
            .expect("source instances can be reordered");
        assert_eq!(volume.data.as_slice(), &[20.0, 10.0]);
        let slices = &volume.metadata.expect("metadata").slices;
        assert_eq!(slices[0].instance_number, Some(1));
        assert_eq!(slices[1].instance_number, Some(2));
    }

    #[test]
    fn a_resampled_volume_is_not_reordered() {
        let mut volume = LoadedVolume {
            data: Arc::new(vec![1.0]),
            shape: [1, 1, 1],
            channels: 1,
            spacing: [1.0, 1.0, 1.0],
            origin: [0.0, 0.0, 0.0],
            direction: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            metadata: None,
            acquired_planes: AcquiredPlanes::Unqualified,
            source: None,
            modality: None,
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
        };
        assert!(reorder_acquired_planes(&mut volume, ImageSortMode::FileName).is_err());
        assert_eq!(volume.data.as_slice(), &[1.0]);
    }
}
