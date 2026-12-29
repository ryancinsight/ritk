//! Enhanced PET reconstruction selection in the viewer.

use super::state::SnapApp;
use crate::tools::interaction::{Annotation, AnnotationLocation, RoiIntensity, RoiShape};

/// The session record stays tied to the acquisition. A phase owns a distinct
/// projection for each existing ROI. New and edited bounds have fresh values.
pub(super) struct Reading {
    index: usize,
    location: AnnotationLocation,
    shape: RoiShape,
    stats: RoiIntensity,
}

/// Only the active readings are observable. Swap two bounded sets of ROI
/// summaries and reuse the point buffer across gates. Drop all on study load.
#[derive(Default)]
pub(super) struct Readings {
    active: Vec<Reading>,
    pending: Vec<Reading>,
    points: Vec<(usize, f32)>,
}

impl Readings {
    pub(super) fn polygon_removed(&mut self, index: usize) {
        for entry in &mut self.active {
            if entry.index > index {
                entry.index -= 1;
            }
        }
    }
}

mod refresh;
#[cfg(test)]
mod regression;

impl SnapApp {
    pub(crate) fn enhanced_pet_selection(&self) -> Option<&ritk_io::EnhancedPetSelection> {
        self.loaded
            .as_ref()?
            .metadata
            .as_deref()?
            .enhanced_pet_selection
            .as_ref()
    }

    pub(crate) fn select_enhanced_pet_phase(&mut self, index: usize) -> bool {
        // A comparison owns both phase snapshots. Selecting a source phase
        // must never move or recalibrate an existing fused measurement.
        #[cfg(not(target_arch = "wasm32"))]
        if self.overlays.has_fusion() {
            return false;
        }
        let Some(current) = self.loaded.as_ref() else {
            return false;
        };
        let Some(previous) = self.enhanced_pet_selection() else {
            return false;
        };
        let mut selection = previous.clone();
        let Some(next) = selection.select(index) else {
            return false;
        };
        if current.channels != 1
            || next.shape.contains(&0)
            || next.shape.into_iter().try_fold(1usize, usize::checked_mul) != Some(next.data.len())
        {
            return false;
        }

        // Inferred coordinates can equal acquired ones numerically. A change
        // of evidence must recheck edits and reinitialize measurement spacing.
        if next.shape == current.shape
            && next.spacing.to_array() == current.spacing
            && next.origin.to_array() == current.origin
            && next.direction.to_row_major() == current.direction
            && previous.selected_has_patient_geometry() == selection.selected_has_patient_geometry()
            && (!selection.selected_has_patient_geometry()
                || (0..current.shape[0]).all(|k| {
                    previous.selected_frame_origin(k) == selection.selected_frame_origin(k)
                }))
        {
            // Clone only the two shared selection handles. Never duplicate
            // the source datasets, pixel buffer or packed mask words.
            if refresh::stage(&self.annotations, &selection, &mut self.phase_readings).is_none() {
                self.status_message = "PET phase unchanged: invalid retained measurement".into();
                return false;
            }
            let Some(volume) = self.loaded.as_mut() else {
                return false;
            };
            if volume.select_enhanced_pet_volume(index).is_none() {
                return false;
            }
            // Acquired VOI tables depend on the same source objects and
            // depth, neither of which changes on this path.
            let readings = &mut self.phase_readings;
            std::mem::swap(&mut readings.pending, &mut readings.active);
            for &(i, sample) in &readings.points {
                if let Annotation::HuPoint { value, .. } = &mut self.annotations[i] {
                    *value = sample;
                }
            }
            self.cancel_presentation_gesture();
            self.refresh_histogram();
            self.pointer_suv = None;
            self.pointer_intensity = 0.;
            use std::fmt::Write;
            self.status_message.clear();
            let _ = write!(self.status_message, "PET volume {} selected", index + 1);
            self.bump_visual_revision();
        } else {
            if !self.can_replace_grid() {
                self.status_message =
                    "PET volume uses a different grid. Current edits kept.".into();
                return false;
            }
            let mut volume = current.clone();
            if volume.select_enhanced_pet_volume(index).is_none() {
                return false;
            }
            self.load_volume(volume, format!("PET volume {} selected", index + 1));
        }
        true
    }

    /// Geometry guards against deleted, moved and recycled annotation slots.
    pub(crate) fn phase_reading(
        &self,
        index: usize,
        annotation: &Annotation,
    ) -> Option<RoiIntensity> {
        let slot = self
            .phase_readings
            .active
            .binary_search_by_key(&index, |r| r.index)
            .ok()?;
        let r = &self.phase_readings.active[slot];
        (annotation.location() == Some(r.location)
            && RoiShape::retained(annotation) == Some(r.shape))
        .then_some(r.stats)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ritk_io::{DicomReadMetadata, EnhancedPetSelection, EnhancedPetVolume};
    use ritk_spatial::{Direction, Point, Spacing};
    use std::sync::Arc;
    use tracing_subscriber::fmt::format::FmtSpan;

    #[test]
    fn enhanced_pet_phase_switch_changes_voxels_and_preserves_compatible_cursor() {
        let _trace = tracing::subscriber::set_default(
            tracing_subscriber::fmt()
                .with_span_events(FmtSpan::FULL)
                .with_test_writer()
                .finish(),
        );
        let (mut app, phase_data) = tracing::info_span!("arrange").in_scope(|| {
            let mut app = SnapApp::default();
            let mut loaded = super::super::tests::test_volume([2, 1, 1]);
            let phase_data = Arc::new(vec![2.5, 7.5]);
            let phase = |data, slice_provenance| EnhancedPetVolume {
                dimensions: Vec::new(),
                data,
                suv_bw: None,
                slice_provenance,
                shape: [2, 1, 1],
                origin: Point::new(loaded.origin),
                spacing: Spacing::new(loaded.spacing),
                direction: Direction::identity(),
            };
            loaded.metadata = Some(Box::new(DicomReadMetadata {
                enhanced_pet_selection: EnhancedPetSelection::new(vec![
                    phase(Arc::clone(&loaded.data), None),
                    phase(
                        Arc::clone(&phase_data),
                        Some(vec![
                            ritk_io::SliceProvenance::Acquired,
                            ritk_io::SliceProvenance::Interpolated,
                        ]),
                    ),
                ]),
                ..DicomReadMetadata::default()
            }));
            app.load_volume(loaded, String::new());
            (app, phase_data)
        });
        assert_eq!(
            app.loaded
                .as_ref()
                .expect("the study remains loaded")
                .enhanced_pet_slice_label(0, 1),
            None
        );
        let original_revision = app.visual_revision;
        let cursor = app.viewer_state.slice_index;
        let selected = tracing::info_span!("act").in_scope(|| app.select_enhanced_pet_phase(1));
        let _assert = tracing::info_span!("assert").entered();
        assert!(selected);
        let volume = app.loaded.as_ref().expect("the study remains loaded");
        assert!(Arc::ptr_eq(&volume.data, &phase_data));
        assert_eq!(volume.pixel_at(1, 0, 0), 7.5);
        assert_eq!(
            volume.enhanced_pet_slice_label(0, 1),
            Some("Interpolated PET slice")
        );
        assert_eq!(volume.enhanced_pet_slice_label(0, 0), None);
        assert_eq!(volume.enhanced_pet_slice_label(1, 1), None);
        assert_eq!(
            app.enhanced_pet_selection()
                .expect("retain the PET phase selection")
                .selected_index(),
            1
        );
        assert_eq!(app.viewer_state.slice_index, cursor);
        assert!(app.visual_revision > original_revision);
        assert!(!app.select_enhanced_pet_phase(2));
        assert_eq!(
            app.enhanced_pet_selection()
                .expect("retain the PET phase selection")
                .selected_index(),
            1
        );
    }
}
