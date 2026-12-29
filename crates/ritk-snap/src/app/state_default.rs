//! Default RITK viewer state construction.
//!
//! The [Default] implementation lives beside the state definition without
//! growing it past the file budget; [SnapApp] and its helper types stay in
//! [super::state].

use super::state::{MeasurementSpacingState, SnapApp};

use crate::presentation::PresentationDispatcher;
use crate::render::NamedColorMap;
use crate::tools::interaction::{ToolState, ViewportOffset};
use crate::tools::kind::ToolKind;
use crate::ui::{CinePlayback, ViewTransform};
use crate::ViewerState;

impl Default for SnapApp {
    fn default() -> Self {
        Self {
            loaded: None,
            #[cfg(not(target_arch = "wasm32"))]
            overlays: Default::default(),
            jpeg2000_sign_conflict: false,
            patient_stacks: [None, None, None],
            measurement_pixel_spacing: MeasurementSpacingState::Uninitialized,

            viewer_state: ViewerState::new(),
            image_browse: Vec::new(),
            voi_tables: Vec::new(),
            window_source: super::window_level::WindowSource::FileFollow,
            visual_revision: 0,
            navigation_revision: 0,

            colormap: NamedColorMap::Grayscale,

            axis: 0,
            active_tool: ToolKind::WindowLevel,
            tool_state: ToolState::Idle,
            pointer: Default::default(),
            presentation_dispatcher: PresentationDispatcher::new(),
            annotations: Vec::new(),
            phase_readings: Default::default(),
            roi_undo: None,
            length_calibrations: Vec::new(),
            label_editor: None,
            label_brush_radius: crate::label::brush::BrushRadius::default(),

            coronal_slice: 0,
            sagittal_slice: 0,

            pan_offset: ViewportOffset::new(0.0, 0.0),
            zoom: 1.0,
            view_transform: ViewTransform::default(),
            invert_display: false,
            custom_presets: [None; super::state::MAX_CUSTOM_PRESETS],
            show_overlay: true,
            show_graphic_overlays: true,
            show_crosshair: false,
            linked_cursor: None,
            cine: CinePlayback::default(),

            pointer_intensity: 0.0,
            pointer_suv: None,
            cached_histogram: None,
            #[cfg(not(target_arch = "wasm32"))]
            histogram_job: None,

            status_message: "No study loaded — use File > Open to load a DICOM folder.".to_owned(),
            #[cfg(not(target_arch = "wasm32"))]
            pending_load: None,

            #[cfg(not(target_arch = "wasm32"))]
            load_generations: [0; 2],
            #[cfg(not(target_arch = "wasm32"))]
            load_tasks: std::array::from_fn(|_| None),
        }
    }
}
