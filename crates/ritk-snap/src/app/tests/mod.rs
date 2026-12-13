//! Domain-partitioned test modules for `SnapApp`.
//!
//! Each submodule exercises one cohesive domain: action adaptation, browser
//! semantics and slice selection, navigation, measurement, colormap, file
//! windows, load tasks, PET timing, and presentation snapshots.
#![expect(clippy::unwrap_used, reason = "ratchet RITK-UNWRAP-1")]

use crate::app::state::SnapApp;
use crate::render::NamedColorMap;

use crate::LoadedVolume;

use arrayvec::ArrayString;
use std::sync::Arc;

#[cfg(test)]
mod action_adapter;
#[cfg(test)]
mod browser_semantics;
#[cfg(test)]
mod browser_slice_selection;
#[cfg(test)]
mod colormap;
#[cfg(test)]
mod file_window;
mod initial_contrast;
#[cfg(not(target_arch = "wasm32"))]
mod load_tasks;
#[cfg(test)]
mod measurement;
#[cfg(test)]
mod navigation;
mod pet_timing;
#[cfg(test)]
mod presentation_snapshot;
#[cfg(not(target_arch = "wasm32"))]
mod seg_grid;
#[cfg(test)]
#[cfg(not(target_arch = "wasm32"))]
mod seg_load;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod seg_reference;

/// Constructs a zero-filled `LoadedVolume` with the given shape and identity
/// spatial metadata.  Used across all test modules as a minimal fixture.
pub(crate) fn test_volume(shape: [usize; 3]) -> LoadedVolume {
    let voxel_count = shape[0] * shape[1] * shape[2];
    LoadedVolume {
        data: Arc::new(vec![0.0; voxel_count]),
        shape,
        channels: 1,
        spacing: [1.0, 1.0, 1.0],
        origin: [0.0, 0.0, 0.0],
        direction: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        metadata: None,
        acquired_planes: crate::AcquiredPlanes::Unqualified,
        source: None,
        modality: Some(ArrayString::from("CT").unwrap()),
        patient_name: None,
        patient_id: None,
        study_date: None,
        series_description: Some("Test".to_string()),
        series_time: None,
        patient_weight_kg: None,
        injected_dose_bq: None,
        radionuclide_half_life_s: None,
        radiopharmaceutical_start_time: None,
        decay_correction: None,
        padding: ritk_io::StoredPaddingMask::new(0),
    }
}
