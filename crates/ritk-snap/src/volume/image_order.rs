//! Browse order for acquired planes. The spatial volume stays canonical.

#[cfg(any(windows, target_arch = "wasm32", test))]
use anyhow::{anyhow, Result};
#[cfg(any(windows, target_arch = "wasm32", test))]
use ritk_io::format::dicom::{
    image_sort_permutation, parse_dicom_time_of_day, DicomClockTime, DicomSliceMetadata, DicomTag,
    ImageSortMode, ImageSortRecord,
};

#[cfg(any(windows, target_arch = "wasm32", test))]
use super::super::AcquiredPlanes;
#[cfg(any(windows, target_arch = "wasm32", test))]
use super::super::LoadedVolume;

#[must_use]
#[cfg(any(windows, target_arch = "wasm32", test))]
pub(crate) fn physical_plane(browse_to_physical: &[usize], axis: usize, index: usize) -> usize {
    if axis == 0 {
        browse_to_physical.get(index).copied().unwrap_or(index)
    } else {
        index
    }
}

#[must_use]
#[cfg(any(windows, target_arch = "wasm32", test))]
pub(crate) fn browse_index(browse_to_physical: &[usize], physical: usize) -> usize {
    browse_to_physical
        .iter()
        .position(|&plane| plane == physical)
        .unwrap_or(physical)
}

/// Permutation from browse index to physical plane. The volume is not changed.
#[cfg(any(windows, target_arch = "wasm32", test))]
pub(crate) fn image_browse_order(volume: &LoadedVolume, mode: ImageSortMode) -> Result<Vec<usize>> {
    if volume.acquired_planes != AcquiredPlanes::SourceInstances {
        return Err(anyhow!(
            "image sort applies to one source instance per plane"
        ));
    }
    let metadata = volume
        .metadata
        .as_ref()
        .ok_or_else(|| anyhow!("image sort requires DICOM slice metadata"))?;
    if metadata.slices.len() != volume.shape[0] || metadata.slice_sources.is_some() {
        return Err(anyhow!(
            "image sort applies to one source instance per plane"
        ));
    }
    let records = metadata.slices.iter().map(sort_record).collect::<Vec<_>>();
    Ok(image_sort_permutation(&records, mode))
}

/// Validate every loaded panel before any of them receives a browse map.
#[cfg(any(windows, target_arch = "wasm32", test))]
pub(crate) fn plan_image_browse(
    volumes: &[Option<&LoadedVolume>],
    mode: ImageSortMode,
) -> Result<Vec<Option<Vec<usize>>>> {
    volumes
        .iter()
        .map(|volume| {
            volume
                .map(|volume| image_browse_order(volume, mode))
                .transpose()
        })
        .collect()
}

#[cfg(test)]
pub(crate) struct BrowseVisit {
    pub intensity: f32,
    pub patient_mm: [f64; 3],
    pub window_center: Option<f32>,
}

#[cfg(test)]
pub(crate) fn visit_browse_plane(
    volume: &LoadedVolume,
    browse_to_physical: &[usize],
    browse: usize,
) -> Result<BrowseVisit> {
    let physical = physical_plane(browse_to_physical, 0, browse);
    let voxels = plane_voxels(volume)?;
    let start = physical
        .checked_mul(voxels)
        .ok_or_else(|| anyhow!("image plane offset overflows"))?;
    let intensity = volume
        .data
        .get(start)
        .copied()
        .ok_or_else(|| anyhow!("image plane is outside the volume"))?;
    let patient_mm = crate::ui::cursor_info::voxel_to_lps(
        [physical, 0, 0],
        volume.origin,
        volume.direction,
        volume.spacing,
    );
    let window_center = crate::render::grayscale::file_window_for_plane(volume, 0, physical)
        .map(|window| window.center);
    Ok(BrowseVisit {
        intensity,
        patient_mm,
        window_center,
    })
}

#[cfg(test)]
fn plane_voxels(volume: &LoadedVolume) -> Result<usize> {
    volume.shape[1]
        .checked_mul(volume.shape[2])
        .and_then(|plane| plane.checked_mul(usize::from(volume.channels)))
        .ok_or_else(|| anyhow!("image plane size overflows"))
}

#[cfg(any(windows, target_arch = "wasm32", test))]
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

#[cfg(any(windows, target_arch = "wasm32", test))]
fn acquisition_time(slice: &DicomSliceMetadata) -> Option<DicomClockTime> {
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
#[path = "image_order_tests.rs"]
mod tests;
