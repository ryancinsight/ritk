//! Generic volume loading (file/bytes), study lifecycle, and histogram cache.

#[cfg(target_arch = "wasm32")]
use std::sync::Arc;
#[cfg(target_arch = "wasm32")]
use tracing::error;
use tracing::info;

use super::state::{MeasurementSpacingState, SnapApp};

use crate::dicom::select_hanging_protocol;
use crate::label::{
    brush::{Brush, BrushRadius},
    LabelEditor,
};
use aequitas::systems::si::{quantities::Length, units::Millimeter};

use crate::tools::interaction::{ToolState, ViewportOffset};
#[cfg(target_arch = "wasm32")]
use crate::ui::DroppedInputAction;
use crate::ui::LinkedCursor;
use crate::LoadedVolume;
use crate::ViewerState;

pub(super) mod histogram;

impl SnapApp {
    /// Recheck the acquisition on selection and each dab. Display fallback
    /// geometry and single-plane ruler calibration cannot qualify a volume.
    pub(crate) fn label_brush(&self, radius: BrushRadius) -> Option<Brush> {
        let volume = self.loaded.as_ref()?;
        let mm = match radius {
            BrushRadius::Voxels(r) => return Some(Brush::Voxels(r)),
            BrushRadius::Millimeters(mm) => mm,
        };
        let MeasurementSpacingState::Qualified { in_plane, slice } = self.measurement_pixel_spacing
        else {
            return None;
        };
        if !ritk_spatial::Direction::from_row_major(volume.direction).is_orthogonal()
            || volume
                .shape
                .iter()
                .any(|&n| n == 0 || u32::try_from(n - 1).is_err())
        {
            return None;
        }
        // No depth displacement exists on a single-plane grid.
        let depth = if volume.shape[0] == 1 {
            Length::from_unit::<Millimeter>(0.0)
        } else {
            slice?
        };
        let pitch = [depth, in_plane.row, in_plane.column];
        for (n, step) in volume.shape.into_iter().zip(pitch) {
            let value = crate::geometry::length_mm(step);
            if !value.is_finite() || (n > 1 && value <= 0.0) {
                return None;
            }
        }
        Some(Brush::Physical {
            radius: Length::from_unit::<Millimeter>(f64::from(mm)),
            pitch,
        })
    }

    /// Materialize the panel's default map only for a paint or creation request.
    pub(crate) fn ensure_label_editor(&mut self) -> Option<&mut LabelEditor> {
        let shape = self.loaded.as_ref()?.shape;
        Some(
            self.label_editor
                .get_or_insert_with(|| LabelEditor::new(shape)),
        )
    }

    /// Within a study, switching grids must never silently discard edits
    /// or reinterpret a measurement at a different patient location.
    pub(crate) fn can_replace_grid(&self) -> bool {
        self.annotations.is_empty()
            && self.label_editor.is_none()
            && self.length_calibrations.is_empty()
            && self.tool_state.is_idle()
    }

    /// A new grid in this viewer retains saved presets. Replacing the entire
    /// pane discards them along with the edits tied to the old grid.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn can_replace_pane(&self) -> bool {
        self.can_replace_grid() && self.custom_presets.iter().all(Option::is_none)
    }

    /// Apply a newly loaded [`LoadedVolume`] to the viewer state.
    ///
    /// Sets up the viewer state (slice index, W/L, axis selection, multi-planar),
    /// clears annotations, advances the visual revision, and updates the
    /// status message.
    pub(crate) fn load_volume(&mut self, vol: LoadedVolume, status_msg: String) {
        let histogram = histogram::measure(vol.data.iter().copied(), &vol.padding);
        self.install_volume(vol, status_msg);
        self.cached_histogram = histogram;
    }

    pub(super) fn opening_display(vol: &LoadedVolume) -> (usize, crate::render::FileWindow) {
        let protocol = select_hanging_protocol(
            vol.modality.as_deref(),
            vol.series_description.as_deref(),
            vol.shape,
        );
        let axis = protocol.preferred_axis.min(2);
        let window =
            crate::render::grayscale::opening_window(vol, axis, vol.shape[axis] / 2, protocol);
        (axis, window)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn load_comparison_grid(&mut self, source: &Self) -> anyhow::Result<()> {
        use anyhow::Context;
        let volume = source
            .loaded
            .as_ref()
            .context("missing primary volume")?
            .clone();
        let status = "Fusion 50%. Measurements use the primary image.".to_owned();
        // The populations are identical. Never block View on a whole-volume
        // histogram, including while the source worker is still running.
        if let Some(histogram) = source.cached_histogram.as_ref() {
            self.install_volume(volume, status);
            self.cached_histogram = Some(histogram.clone());
        } else {
            self.load_interactive(volume, status);
        }
        Ok(())
    }

    fn install_volume(&mut self, vol: LoadedVolume, status_msg: String) {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.histogram_job = None;
        }
        self.cached_histogram = None;
        let shape = vol.shape;
        let (axis, window) = Self::opening_display(&vol);
        let mut state = ViewerState::new();
        state.slice_index = shape[0] / 2;
        state.window = Some(window);

        self.cine.stop();

        self.measurement_pixel_spacing = vol
            .measurement_spacing()
            .map_or(MeasurementSpacingState::Unavailable, |(in_plane, slice)| {
                MeasurementSpacingState::Qualified { in_plane, slice }
            });
        {
            self.patient_stacks =
                crate::geometry::patient_stack::PatientStack::displayed_planes(&vol);
        }
        let status_msg = vol.load_status(status_msg);
        self.jpeg2000_sign_conflict = vol.jpeg2000_sign_conflict();
        self.voi_tables = crate::render::grayscale::acquired_voi_luts(&vol);
        self.loaded = Some(vol);
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.overlays = super::overlays::Overlays::default();
        }
        // Browse indices are tied to the volume that produced the permutation.
        self.image_browse = Vec::new();
        self.viewer_state = state;
        self.window_source = super::window_level::WindowSource::FileFollow;
        self.axis = axis;
        self.coronal_slice = shape[1] / 2;
        self.sagittal_slice = shape[2] / 2;

        self.linked_cursor = Some(LinkedCursor::from_slices(
            shape,
            self.viewer_state.slice_index,
            self.coronal_slice,
            self.sagittal_slice,
        ));
        self.annotations.clear();
        self.roi_undo = None;
        self.phase_readings = Default::default();
        self.length_calibrations.clear();
        self.pointer.selected_annotation = None;
        // A reading-only Métis session does not need a dense u32 volume
        // of background labels. Allocate on the first paint or label creation.
        self.label_editor = None;
        self.label_brush_radius = BrushRadius::default();
        self.tool_state = ToolState::Idle;
        self.pointer.abandon();
        self.pan_offset = ViewportOffset::new(0.0, 0.0);
        self.zoom = 1.0;
        self.pointer_intensity = 0.0;
        self.pointer_suv = None;
        self.colormap =
            Self::colormap_for_modality(self.loaded.as_ref().and_then(|v| v.modality.as_deref()));
        self.bump_visual_revision();

        self.status_message = status_msg;
        info!("{}", self.status_message);
    }

    /// Load a medical image volume from pathless dropped bytes.
    #[cfg(target_arch = "wasm32")]
    pub(crate) fn load_volume_bytes(&mut self, name_hint: String, bytes: &[u8]) {
        match crate::dicom::loader::load_volume_from_bytes(&name_hint, bytes) {
            Ok(vol) => {
                let msg = format!(
                    "Loaded dropped in-memory volume '{}' — shape {:?} — protocol {}",
                    name_hint,
                    vol.shape,
                    select_hanging_protocol(
                        vol.modality.as_deref(),
                        vol.series_description.as_deref(),
                        vol.shape,
                    )
                    .protocol_name
                );
                self.load_volume(vol, msg);
            }
            Err(e) => {
                self.status_message =
                    format!("Volume load failed for dropped '{}': {e:#}", name_hint);
                error!("{}", self.status_message);
            }
        }
    }

    /// Load a DICOM series from pathless dropped named byte payloads.
    #[cfg(target_arch = "wasm32")]
    pub(crate) fn load_dicom_series_bytes(&mut self, files: Vec<(String, Arc<[u8]>)>) {
        let borrowed: Vec<(String, &[u8])> = files
            .iter()
            .map(|(name, bytes)| (name.clone(), bytes.as_ref()))
            .collect();

        match crate::dicom::loader::load_dicom_series_from_named_bytes(&borrowed) {
            Ok(vol) => {
                let msg = format!(
                    "Loaded dropped in-memory DICOM series ({} files) — shape {:?} — protocol {}",
                    files.len(),
                    vol.shape,
                    select_hanging_protocol(
                        vol.modality.as_deref(),
                        vol.series_description.as_deref(),
                        vol.shape,
                    )
                    .protocol_name
                );
                self.load_volume(vol, msg);
            }
            Err(e) => {
                self.status_message =
                    format!("Volume load failed for dropped in-memory DICOM series: {e:#}");
                error!("{}", self.status_message);
            }
        }
    }

    /// Applies one dropped-input decision to the RITK-owned load state.
    ///
    /// Both the native shell and the Métis browser canvas use this reducer so
    /// pathless browser bytes and native paths cannot diverge in DICOM
    /// classification or replacement semantics.
    #[cfg(target_arch = "wasm32")]
    pub(crate) fn apply_dropped_input_action(&mut self, action: DroppedInputAction) {
        match action {
            #[cfg(target_arch = "wasm32")]
            DroppedInputAction::QueueDicom(path) => {
                self.status_message = format!(
                    "Browser drop cannot supply a filesystem path: {}",
                    path.display()
                );
            }

            #[cfg(target_arch = "wasm32")]
            DroppedInputAction::LoadVolume(path) => {
                self.status_message = format!(
                    "Browser drop cannot supply a filesystem path: {}",
                    path.display()
                );
            }
            DroppedInputAction::LoadVolumeBytes { name, bytes } => {
                self.load_volume_bytes(name, bytes.as_ref());
            }
            DroppedInputAction::LoadDicomSeriesBytes { files } => {
                self.load_dicom_series_bytes(files);
            }
            DroppedInputAction::Message(msg) => {
                self.status_message = msg;
            }
            DroppedInputAction::None => {}
        }
    }
}
