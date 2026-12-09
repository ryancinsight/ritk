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
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct AppLaunchOptions {
    /// Optional DICOM folder or medical image file to load at startup.
    pub initial_path: Option<PathBuf>,
    /// Optional SeriesInstanceUID selected from the startup DICOM input.
    ///
    /// This is required when a directory contains more than one acquisition
    /// and keeps native startup on the explicit-selection path.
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
    /// Native Métis layout.
    #[serde(default)]
    pub native_presentation_mode: NativePresentationMode,
}

/// Open the Métis desktop viewer with default settings on Windows.
#[cfg(not(target_arch = "wasm32"))]
pub fn run_app() -> anyhow::Result<()> {
    run_app_with_options(AppLaunchOptions::default())
}

/// Open a study or an empty workspace in the Windows Métis desktop viewer.
///
/// The optional series UID selects one acquisition from a multi-series study.
/// A requested capture returns an error if the study or screenshot fails.
#[cfg(not(target_arch = "wasm32"))]
pub fn run_app_with_options(options: AppLaunchOptions) -> anyhow::Result<()> {
    let selection = NativePresentationSelection::Fixed(options.native_presentation_mode);
    run_metis_session(options, selection, None)
}

#[cfg(not(target_arch = "wasm32"))]
fn run_metis_session(
    options: AppLaunchOptions,
    selection: NativePresentationSelection,
    comparison_series_uid: Option<String>,
) -> anyhow::Result<()> {
    #[cfg(windows)]
    {
        crate::presentation::run_native_session(
            options.initial_path.as_deref(),
            options.initial_series_uid.as_deref(),
            options.capture.as_deref(),
            selection,
            options.capture_application,
            comparison_series_uid.as_deref(),
        )?;
        Ok(())
    }
    #[cfg(not(windows))]
    {
        let _ = (options, selection, comparison_series_uid);
        anyhow::bail!("the Métis desktop host requires Windows. Use the Métis browser viewer on this platform");
    }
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
