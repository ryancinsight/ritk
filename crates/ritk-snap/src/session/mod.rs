//! Viewer session snapshot persistence.
//!
//! A session snapshot captures the primary study reference and presentation
//! state including navigation, window/level, colormap, annotations, and tools.
//! Registered workspaces additionally retain verified image, label and mesh
//! references and directed frame relations, never pixel data or render caches.
//!
//! # SSOT file I/O
//!
//! [`save_to_file`] and [`load_from_file`] are the canonical implementations
//! for session serialization. The app delegates to these functions; no JSON
//! serialization logic appears outside this module.

use crate::render::NamedColorMap;
use crate::tools::interaction::Annotation;
use crate::tools::kind::ToolKind;
use crate::ui::sidebar::SidebarTab;
use crate::ViewerState;
use anyhow::{Context, Result};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::path::Path;
mod annotation_wire;
#[cfg(not(target_arch = "wasm32"))]
pub mod patients;
mod representation;
mod source;
pub mod workspace;
pub(crate) use annotation_wire::{deserialize_annotation, serialize_annotation};
pub use source::{SessionFormat, StudySource};
pub use workspace::RegisteredWorkspace;

/// Serializable viewer state used for save/load session workflows.
///
/// # Invariants
///
/// - `axis ∈ [0, 2]` — clamped to 2 on restore.
/// - `zoom ∈ [MIN_ZOOM, MAX_ZOOM]` — clamped on restore.
/// - `cine_fps > 0` — not validated here; validation is the caller's
///   responsibility on restore.
/// - `annotations` contains only complete (committed) annotations; in-progress
///   gesture state is never captured.
#[derive(Debug, Clone, PartialEq)]
pub struct ViewerSessionSnapshot {
    /// Format version; legacy unversioned snapshots migrate on deserialization.
    pub format: SessionFormat,
    /// Primary study reference, revalidated before session restoration.
    pub source: Option<StudySource>,
    /// Version 4 registered workspace; absent for legacy single-study sessions.
    pub registered_workspace: Option<RegisteredWorkspace>,
    /// Primary viewer navigation and window/level state.
    pub viewer_state: ViewerState,
    /// Active colormap.
    pub colormap: NamedColorMap,
    /// Primary axis: 0 axial, 1 coronal, 2 sagittal.
    pub axis: usize,
    /// Active interaction tool.
    pub active_tool: ToolKind,
    /// Whether 2×2 MPR layout is active.
    pub multi_planar: bool,
    /// Overlay visibility.
    pub show_overlay: bool,
    /// Crosshair visibility.
    pub show_crosshair: bool,
    /// RT-STRUCT overlay visibility.
    pub show_rt_struct_overlay: bool,
    /// RT-DOSE overlay visibility.
    pub show_rt_dose_overlay: bool,
    /// RT-DOSE overlay opacity.
    pub rt_dose_opacity: f32,
    /// Stored graphic overlay (60xx) visibility.
    pub show_graphic_overlays: bool,
    /// Series browser visibility.
    pub show_series_browser: bool,
    /// Sidebar tab.
    pub sidebar_tab: SidebarTab,
    /// Coronal slice index.
    pub coronal_slice: usize,
    /// Sagittal slice index.
    pub sagittal_slice: usize,
    /// Viewport pan offset in screen pixels.
    pub pan_offset: [f32; 2],
    /// Viewport zoom multiplier.
    pub zoom: f32,
    /// Cine playback enabled state.
    pub cine_enabled: bool,
    /// Cine playback target frame rate.
    pub cine_fps: f32,
    /// Completed measurement and ROI annotations.
    ///
    /// Image-space measurements and regions retain their pixel coordinates
    /// and stored physical results. Patient-space lengths retain validated
    /// millimetre endpoints and derive their three-dimensional distance, so
    /// that measurement remains meaningful without the volume loaded.
    pub annotations: Vec<Annotation>,
}

impl Serialize for ViewerSessionSnapshot {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        self.validate_workspace()
            .map_err(serde::ser::Error::custom)?;
        representation::ViewerSessionRepresentation::from(self).serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for ViewerSessionSnapshot {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        representation::ViewerSessionRepresentation::<StudySource, Vec<Annotation>>::deserialize(
            deserializer,
        )
        .and_then(|wire| wire.try_into().map_err(serde::de::Error::custom))
    }
}

impl ViewerSessionSnapshot {
    fn validate_workspace(&self) -> Result<()> {
        if let Some(workspace) = &self.registered_workspace {
            workspace.validate()?;
            anyhow::ensure!(
                self.source.as_ref() == Some(&workspace.primary.source),
                "session primary source does not match registered workspace"
            );
        }
        Ok(())
    }

    /// Construct an empty default snapshot.
    pub fn empty() -> Self {
        Self {
            format: SessionFormat,
            source: None,
            registered_workspace: None,
            viewer_state: ViewerState::new(),
            colormap: NamedColorMap::Grayscale,
            axis: 0,
            active_tool: ToolKind::WindowLevel,
            multi_planar: false,
            show_overlay: true,
            show_crosshair: false,
            show_rt_struct_overlay: true,
            show_rt_dose_overlay: false,
            rt_dose_opacity: 0.5,
            show_graphic_overlays: true,
            show_series_browser: true,
            sidebar_tab: SidebarTab::Series,
            coronal_slice: 0,
            sagittal_slice: 0,
            pan_offset: [0.0, 0.0],
            zoom: 1.0,
            cine_enabled: false,
            cine_fps: 12.0,
            annotations: Vec::new(),
        }
    }
}

impl Default for ViewerSessionSnapshot {
    fn default() -> Self {
        Self::empty()
    }
}

/// Serialize `snapshot` as pretty-printed JSON and write to `path`.
///
/// # Errors
/// Returns an error when JSON serialization fails or `path` cannot be written.
pub fn save_to_file(snapshot: &ViewerSessionSnapshot, path: &Path) -> Result<()> {
    let json = serde_json::to_string_pretty(snapshot)
        .context("JSON serialization of ViewerSessionSnapshot failed")?;
    if let Some(workspace) = &snapshot.registered_workspace {
        workspace.verify_revisions(path)?;
        return workspace::write_manifest(path, json.as_bytes(), workspace);
    }
    std::fs::write(path, json).with_context(|| format!("writing session file {}", path.display()))
}

/// Deserialize a [`ViewerSessionSnapshot`] from the JSON file at `path`.
///
/// # Errors
/// Returns an error when `path` cannot be read or its content is not valid
/// JSON matching the `ViewerSessionSnapshot` schema. Image-annotation coordinates
/// and cached results must remain finite in their stored representation;
/// deserialization rejects numbers that overflow that representation.
pub fn load_from_file(path: &Path) -> Result<ViewerSessionSnapshot> {
    let snapshot = read_snapshot(path)?;
    if let Some(workspace) = &snapshot.registered_workspace {
        workspace.verify_revisions(path)?;
    }
    Ok(snapshot)
}

fn read_snapshot(path: &Path) -> Result<ViewerSessionSnapshot> {
    let json = std::fs::read_to_string(path)
        .with_context(|| format!("reading session file {}", path.display()))?;
    serde_json::from_str(&json)
        .with_context(|| format!("deserializing session from {}", path.display()))
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
