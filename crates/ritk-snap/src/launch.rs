use serde::{Deserialize, Serialize};
use std::path::PathBuf;

use crate::render::{ProjectionKind, ProjectionStatistic};

#[cfg(not(target_arch = "wasm32"))]
mod series_comparison;
#[cfg(not(target_arch = "wasm32"))]
pub use series_comparison::run_app_with_series_comparison;
#[cfg(not(target_arch = "wasm32"))]
mod responsive;
#[cfg(not(target_arch = "wasm32"))]
pub use responsive::run_responsive_native_app_with_options;

/// Native Métis framebuffer layout selected at application startup.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
pub enum NativePresentationMode {
    /// Three spacing-aware orthogonal panels.
    #[default]
    #[value(name = "orthogonal")]
    Orthogonal,
    /// Orthogonal panels plus the RITK axial maximum-intensity projection.
    #[value(name = "orthogonal-with-mip")]
    OrthogonalWithMip,
    /// Orthogonal panels plus the RITK axial minimum-intensity projection.
    #[value(name = "orthogonal-with-minip")]
    OrthogonalWithMinip,
    /// Orthogonal panels plus the RITK axial average-intensity projection.
    #[value(name = "orthogonal-with-average")]
    OrthogonalWithAverage,
    /// Orthogonal panels plus the RITK axial front-to-back volume rendering.
    #[value(name = "orthogonal-with-vr")]
    OrthogonalWithVr,
}

impl NativePresentationMode {
    /// Return the projection content used by a projection layout, if any.
    #[must_use]
    pub const fn projection_kind(self) -> Option<ProjectionKind> {
        match self {
            Self::Orthogonal => None,
            Self::OrthogonalWithMip => Some(ProjectionKind::Slab(ProjectionStatistic::Maximum)),
            Self::OrthogonalWithMinip => Some(ProjectionKind::Slab(ProjectionStatistic::Minimum)),
            Self::OrthogonalWithAverage => Some(ProjectionKind::Slab(ProjectionStatistic::Average)),
            Self::OrthogonalWithVr => Some(ProjectionKind::VolumeRender),
        }
    }
}

/// Internal native presentation selection used by the host entrypoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NativePresentationSelection {
    /// Use one of the stable public fixed presentation modes.
    Fixed(NativePresentationMode),
    /// Select one, two or four panes from the current native surface extent.
    Responsive,
}

#[cfg(any(windows, target_arch = "wasm32"))]
impl NativePresentationSelection {
    pub(crate) const fn projection_kind(self) -> Option<ProjectionKind> {
        match self {
            Self::Fixed(mode) => mode.projection_kind(),
            Self::Responsive => Some(ProjectionKind::Slab(ProjectionStatistic::Maximum)),
        }
    }
}

/// Startup configuration for the native `ritk-snap` application.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(not(windows), derive(Default))]
pub struct AppLaunchOptions {
    /// Optional DICOM folder or medical image file to load at startup.
    pub initial_path: Option<PathBuf>,
    /// Optional SeriesInstanceUID selected from the startup DICOM input.
    ///
    /// This is required when a directory contains more than one acquisition
    /// and keeps native startup on the same explicit-selection path.
    #[serde(default)]
    pub initial_series_uid: Option<String>,
    /// Save the rendered application frame as PNG and exit.
    ///
    /// A supplied initial study must load successfully. Capture failure is
    /// returned to the caller; closing the window early does not report success.
    #[serde(default)]
    pub capture: Option<PathBuf>,
    /// Include the bounded RITK application overlay in a Métis capture.
    ///
    /// This affects only the Métis native capture content. Operating-system
    /// decorations are outside the framebuffer contract.
    #[serde(default)]
    pub capture_application: bool,
    /// Use the Métis native host. On Windows this defaults to `true`; it is
    /// the only native shell. An omitted path opens an empty workspace.
    #[serde(default)]
    pub metis_native: bool,
    /// Native Métis layout. Non-default values require `metis_native`.
    #[serde(default)]
    pub native_presentation_mode: NativePresentationMode,
}

#[cfg(windows)]
impl Default for AppLaunchOptions {
    fn default() -> Self {
        Self {
            initial_path: None,
            initial_series_uid: None,
            capture: None,
            capture_application: false,
            metis_native: cfg!(windows),
            native_presentation_mode: NativePresentationMode::default(),
        }
    }
}

/// Launch the `ritk-snap` native GUI application.
///
/// Initialises the default desktop shell with a 1280×800 viewport, constructs
/// the default viewer state, and enters the platform event loop. Windows uses
/// the Métis native host by default; it is the only native shell. This
/// function blocks until the window is closed.
///
/// # Errors
/// Returns an error if the selected shell cannot create a window or encounters
/// a fatal platform error during the event loop.
#[cfg(not(target_arch = "wasm32"))]
pub fn run_app() -> anyhow::Result<()> {
    run_app_with_options(AppLaunchOptions::default())
}

/// Launch the `ritk-snap` native GUI application with startup options.
///
/// With `metis_native`, `initial_path` is opened by RITK before the interactive
/// Métis host starts. Without a path the viewer starts empty. The user can
/// open a study from the File menu or with Ctrl+O. `initial_series_uid`
/// selects one acquisition after RITK discovery when the path contains several
/// series. On Windows, the default launch uses the Métis host.
/// Directory paths are also scanned for the DICOM
/// series browser before the first frame; a requested capture waits for that
/// load to publish before taking its frame.
///
/// # Errors
/// Returns a host creation/event-loop error. With capture requested, also
/// returns an error if the initial study fails, the PNG cannot be saved, the
/// screenshot response exceeds its deadline, or the window closes early.
#[cfg(not(target_arch = "wasm32"))]
pub fn run_app_with_options(options: AppLaunchOptions) -> anyhow::Result<()> {
    let presentation_selection =
        NativePresentationSelection::Fixed(options.native_presentation_mode);
    run_native_app_with_selection(options, presentation_selection, None)
}

#[cfg(not(target_arch = "wasm32"))]
fn run_native_app_with_selection(
    options: AppLaunchOptions,
    presentation_selection: NativePresentationSelection,
    comparison_series_uid: Option<String>,
) -> anyhow::Result<()> {
    if options.metis_native {
        #[cfg(windows)]
        {
            crate::presentation::run_native_session(
                options.initial_path.as_deref(),
                options.initial_series_uid.as_deref(),
                options.capture.as_deref(),
                presentation_selection,
                options.capture_application,
                comparison_series_uid.as_deref(),
            )?;
            return Ok(());
        }
        #[cfg(not(windows))]
        {
            let _ = options.capture;
            let _ = options.capture_application;
            let _ = presentation_selection;
            let _ = comparison_series_uid;
            anyhow::bail!("--metis-native requires a Windows Métis native host");
        }
    }

    let _ = options;
    let _ = comparison_series_uid;
    anyhow::bail!("the Métis native host is the only native shell; it requires Windows")
}

/// Stub launcher for non-native targets.
///
/// On wasm targets, use [`start_web`] or [`start_web_canvas`] to launch
/// `ritk-snap` in a browser.
#[cfg(target_arch = "wasm32")]
pub fn run_app_with_options(_options: AppLaunchOptions) -> anyhow::Result<()> {
    anyhow::bail!(
        "run_app_with_options is native-only; use start_web() or start_web_canvas() on wasm32"
    )
}

#[cfg(target_arch = "wasm32")]
mod web;
#[cfg(target_arch = "wasm32")]
pub use web::{
    select_web_slice, select_web_tool, set_web_cine_rate, set_web_window_preset, start_web,
    start_web_canvas, start_web_canvas_gpu, start_web_orthogonal_canvases,
    start_web_orthogonal_canvases_gpu, start_web_orthogonal_canvases_gpu_with_projection,
    start_web_orthogonal_canvases_with_projection, start_web_responsive_canvases, stop_web_canvas,
    toggle_web_cine, toggle_web_crosshair, web_canvas_listener_count, web_tool_count,
    web_tool_name, web_window_preset_count, web_window_preset_name,
};
