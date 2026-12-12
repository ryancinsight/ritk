//! ritk-snap viewer application state and desktop-shell adapters.
//!
//! Owns the top-level `SnapApp` struct and optional desktop-shell adapters. All
//! domain logic (intensity mapping, slice extraction, annotation computation)
//! lives in the `render` and `tools` sub-modules; this module wires events and
//! drives state transitions. The format-neutral presentation module supplies
//! the Métis native host without moving DICOM or viewer state into that host.
//!
//! # Layout modes
//!
//! | `multi_planar` | Layout |
//! |----------------|---------------------------------------------|
//! | `false`        | Single viewport — current axis fills panel. |
//! | `true`         | 2×2 grid: Axial / Coronal / Sagittal / 3D-MIP, with Info below.|

#[cfg(any(windows, target_arch = "wasm32"))]
pub(crate) const PRODUCT_NAME: &str = "AsterSlice";

pub(crate) mod action_adapter;
mod annotation_edit;
#[cfg(any(windows, target_arch = "wasm32"))]
mod calibration;
#[cfg(any(windows, target_arch = "wasm32"))]
pub(crate) use calibration::{CalibrationInputError, CalibrationUnit, LengthCalibrationReference};
#[cfg(any(target_arch = "wasm32", test))]
mod browser_cine;
#[cfg(any(target_arch = "wasm32", test))]
mod browser_crosshair;
#[cfg(any(target_arch = "wasm32", test))]
mod browser_geometry;
#[cfg(any(target_arch = "wasm32", test))]
mod browser_projection;
#[cfg(any(target_arch = "wasm32", test))]
mod browser_semantics;
#[cfg(any(target_arch = "wasm32", test))]
mod browser_slice_selection;
#[cfg(any(target_arch = "wasm32", test))]
mod browser_tool;
mod polygon_selection;
// Window/level preset tables route browser and native sessions;
// the selection logic is host-independent, so the module ships on every
// target (only the wasm ABI error variants stay gated).
mod browser_window_preset;

#[cfg(not(target_arch = "wasm32"))]
mod load_tasks;

#[cfg(all(not(target_arch = "wasm32"), test))]
mod oblique_viewport;

#[cfg(any(windows, target_arch = "wasm32", test))]
mod pet_volume;
pub(crate) mod pointer_bindings;
mod pointer_ops;
#[cfg(any(target_arch = "wasm32", windows, test))]
mod presentation_snapshot;

mod screen_image_geometry;

// Label-file admission against the loaded lattice. No host opens label files
// yet, so the shared logic ships with its tests for a future Métis importer.
#[cfg(all(not(target_arch = "wasm32"), test))]
mod segmentation;
mod slice_ops;
pub(crate) mod state;
mod state_default;

pub(crate) mod viewer_viewport;

#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod volume_input;
#[cfg(not(target_arch = "wasm32"))]
mod volume_ops;
mod volume_state;
// Window/level state transitions serve browser and native hosts alike.
mod window_level;

#[cfg(target_arch = "wasm32")]
mod browser_canvas;
#[cfg(target_arch = "wasm32")]
mod browser_input;
#[cfg(target_arch = "wasm32")]
mod web_render;
#[cfg(target_arch = "wasm32")]
mod web_responsive;
#[cfg(target_arch = "wasm32")]
mod web_surface;
#[cfg(target_arch = "wasm32")]
mod web_viewer;

#[cfg(test)]
pub(crate) mod tests;

#[cfg(any(windows, target_arch = "wasm32"))]
pub(crate) use slice_ops::CineTick;
pub(crate) use state::SnapApp;

#[cfg(target_arch = "wasm32")]
pub(crate) use web_viewer::{
    select_web_slice, select_web_tool, set_web_cine_rate, set_web_window_preset, start_web_canvas,
    start_web_canvas_gpu, start_web_orthogonal_canvases, start_web_orthogonal_canvases_gpu,
    start_web_orthogonal_canvases_gpu_with_projection,
    start_web_orthogonal_canvases_with_projection, start_web_responsive_canvases, stop_web_canvas,
    toggle_web_cine, toggle_web_crosshair, web_canvas_listener_count, web_tool_count,
    web_tool_name, web_window_preset_count, web_window_preset_name,
};
