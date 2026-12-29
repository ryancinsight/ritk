//! AsterSlice workstation, shared by native, offscreen, and browser hosts.
//! All hosts submit the same client-coordinate events and present the same
//! composed framebuffer. File access and window lifecycle belong to the host.

#[cfg(all(test, not(target_arch = "wasm32")))]
use crate::app::SnapApp;
#[cfg(any(windows, target_os = "macos", target_os = "linux"))]
use crate::app::PRODUCT_NAME;
#[cfg(not(target_arch = "wasm32"))]
use crate::launch::{NativePresentationMode, NativePresentationSelection};
#[cfg(not(target_arch = "wasm32"))]
use anyhow::{anyhow, Result};
#[cfg(windows)]
use metis_platform::native::WindowVisibility;
#[cfg(any(windows, target_os = "macos", target_os = "linux"))]
use metis_platform::native::{run_native_application, WindowConfig};
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::Ordering;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::Arc;
#[cfg(any(windows, target_os = "macos", target_os = "linux"))]
use std::time::Duration;

mod compare;
mod composition;
#[cfg(not(target_arch = "wasm32"))]
mod deidentify;
#[cfg(not(target_arch = "wasm32"))]
mod dialog;
mod display_link;
mod events;
mod export_profile;
mod frame;
#[cfg(not(target_arch = "wasm32"))]
mod fusion;
#[cfg(not(target_arch = "wasm32"))]
pub use fusion::run_native_fusion_viewer;
mod grid_cursor;
mod labels;
mod layout;
mod mask_preview;
mod pressed_buttons;
mod projection;
mod reference_lines;
#[cfg(not(target_arch = "wasm32"))]
mod registered;
#[cfg(not(target_arch = "wasm32"))]
mod registered_controls;
#[cfg(not(target_arch = "wasm32"))]
mod registration;
#[cfg(not(target_arch = "wasm32"))]
mod repair;
mod routing;
mod series;
mod series_browser;
#[cfg(not(target_arch = "wasm32"))]
mod series_loads;
mod slice_scrollbar;
#[cfg(not(target_arch = "wasm32"))]
mod startup;
#[cfg(not(target_arch = "wasm32"))]
mod study_open;
#[cfg(target_arch = "wasm32")]
mod web_export;
mod window_actions;
mod window_controls;
#[cfg(not(target_arch = "wasm32"))]
use super::capture::save_capture;
use series_browser::SeriesBrowser;
#[cfg(all(test, not(target_arch = "wasm32")))]
use startup::prepare_initial_study;
use window_controls::{WindowAction, WindowChrome};

mod observation;
mod panels;
#[cfg(not(target_arch = "wasm32"))]
mod patient;
mod planes;
mod session;
mod session_chrome;
mod synchronization;
use observation::{record_state, NativeViewerError, NativeViewerObservation};
use session::NativeViewerSession;

const INITIAL_WIDTH: u32 = 1_280;
const INITIAL_HEIGHT: u32 = 800;
#[cfg(any(windows, target_os = "macos", target_os = "linux"))]
const EVENT_WAIT: Duration = Duration::from_millis(16);
const VIRTUAL_KEY_OPEN_STUDY: u32 = 0x4f;

#[cfg(not(target_arch = "wasm32"))]
mod outcome;
#[cfg(not(target_arch = "wasm32"))]
pub use outcome::NativeViewerOutcome;

#[cfg(not(target_arch = "wasm32"))]
mod desktop;
#[cfg(all(not(windows), not(target_arch = "wasm32")))]
mod headless;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use desktop::run_native_session;
#[cfg(not(target_arch = "wasm32"))]
pub use desktop::{
    run_native_comparison_viewer, run_native_patient_viewer, run_native_responsive_viewer,
    run_native_viewer,
};

#[cfg(target_arch = "wasm32")]
mod browser;
#[cfg(not(target_arch = "wasm32"))]
mod plan;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
#[cfg(not(target_arch = "wasm32"))]
pub use plan::run_study_plan;
#[cfg(not(target_arch = "wasm32"))]
mod overlays;
#[cfg(not(target_arch = "wasm32"))]
mod review;
#[cfg(not(target_arch = "wasm32"))]
pub use review::run_review;
