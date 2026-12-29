#[cfg(not(target_arch = "wasm32"))]
use super::volume_input::VolumeInput;
use crate::geometry::PixelSpacing;
use crate::label::LabelEditor;
use crate::presentation::PresentationDispatcher;
use crate::render::FileWindow;
use crate::render::NamedColorMap;
use crate::tools::interaction::{Annotation, ToolState, ViewportOffset};
use crate::tools::kind::ToolKind;

use crate::ui::{CinePlayback, LinkedCursor, ViewTransform};
use crate::{LoadedVolume, ViewerState};
use aequitas::systems::si::quantities::Length;

/// Numbered custom window/level slots offered by the native Display menu.
///
/// The shared workstation exposes these slots in its Display menu.
pub(crate) const MAX_CUSTOM_PRESETS: usize = 4;

/// Static Display-menu labels for the custom window/level slots.
pub(crate) const CUSTOM_PRESET_LABELS: [&str; MAX_CUSTOM_PRESETS] =
    ["Custom 1", "Custom 2", "Custom 3", "Custom 4"];

// ── Helper types ──────────────────────────────────────────────────────────────

// ── SnapApp ───────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum MeasurementSpacingState {
    Uninitialized,
    Qualified {
        in_plane: PixelSpacing,
        slice: Option<Length>,
    },
    Unavailable,
}

pub(crate) struct SnapApp {
    // ── Volume ────────────────────────────────────────────────────────────────
    /// Currently loaded volume, if any.
    pub(crate) loaded: Option<LoadedVolume>,
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) overlays: super::overlays::Overlays,
    /// Cache the series warning so redraws never rescan the source instances.
    pub(crate) jpeg2000_sign_conflict: bool,
    pub(crate) patient_stacks: [Option<crate::geometry::patient_stack::PatientStack>; 3],
    /// Source-qualified in-plane spacing for the currently displayed grid.
    ///
    /// This app-owned value is cleared when a filter changes the voxel grid;
    /// retained DICOM metadata remains the immutable source record.
    pub(crate) measurement_pixel_spacing: MeasurementSpacingState,

    /// Viewer navigation state (slice index, W/L).
    pub(crate) viewer_state: ViewerState,
    /// Browse index to physical axis-0 plane. Empty means the stored order.
    pub(super) image_browse: Vec<usize>,
    /// Authored VOI LUT of each acquired axis-0 plane with no usable window.
    pub(crate) voi_tables: Vec<Option<std::sync::Arc<ritk_io::VoiLut>>>,
    /// Whether axis-0 slice changes keep reading the displayed file window.
    pub(crate) window_source: super::window_level::WindowSource,
    /// Monotonic revision for transitions that invalidate retained render resources.
    ///
    /// Host adapters use this value to invalidate their own retained render
    /// resources. It is deliberately independent of any GUI texture type.
    pub(crate) visual_revision: u64,
    /// An explicit scroll transfers control even at a clamped stack edge.
    pub(crate) navigation_revision: u64,

    /// Active colormap for intensity mapping.
    pub(crate) colormap: NamedColorMap,

    /// Primary MPR axis for single-viewport and tool operations:
    /// 0 = axial, 1 = coronal, 2 = sagittal.
    pub(crate) axis: usize,

    // ── Tools ─────────────────────────────────────────────────────────────────
    /// Active interaction tool.
    pub(crate) active_tool: ToolKind,
    /// In-progress gesture state for the active tool.
    pub(crate) tool_state: ToolState,
    /// Pointer button assignments and the gesture in progress.
    pub(crate) pointer: super::pointer_bindings::PointerGestures,
    /// Stateful reducer for host pointer gestures at the presentation seam.
    pub(crate) presentation_dispatcher: PresentationDispatcher,
    /// Completed measurement annotations.
    pub(crate) annotations: Vec<Annotation>,
    pub(super) phase_readings: Vec<super::pet_volume::Reading>,
    pub(super) roi_undo: Option<super::annotation_edit::region::Undo>,
    pub(super) length_calibrations: Vec<(crate::tools::interaction::AnnotationLocation, f64)>,

    /// Segmentation label editor for the currently loaded volume.
    pub(crate) label_editor: Option<LabelEditor>,
    /// Brush radius with explicit units for paint/erase tools.
    pub(crate) label_brush_radius: crate::label::brush::BrushRadius,

    // ── Texture cache — coronal / sagittal ────────────────────────────────────
    /// Current coronal slice index (fixed row `r`).
    pub(crate) coronal_slice: usize,
    /// Current sagittal slice index (fixed column `c`).
    pub(crate) sagittal_slice: usize,

    // ── Surface mesh overlay ──────────────────────────────────────────────────

    // ── Viewport ──────────────────────────────────────────────────────────────
    /// Viewport pan offset in screen pixels.
    pub(crate) pan_offset: ViewportOffset,
    /// Viewport zoom multiplier (1.0 = fit-to-panel).
    pub(crate) zoom: f32,
    /// Viewport image orientation transform (flip/rotate).
    pub(crate) view_transform: ViewTransform,
    /// Negative display: presented RGB channels are inverted (`255 - c`).
    pub(crate) invert_display: bool,
    /// Numbered custom window/level slots, empty until the viewer saves one.
    pub(crate) custom_presets: [Option<FileWindow>; MAX_CUSTOM_PRESETS],

    // ── UI state ──────────────────────────────────────────────────────────────
    /// `true` when the DICOM 4-corner overlay is drawn on viewports.
    /// Both shells honor this flag.
    pub(crate) show_overlay: bool,
    /// `true` when stored DICOM graphic overlay planes (60xx) are composited
    /// into rendered slices.
    pub(crate) show_graphic_overlays: bool,
    /// `true` when crosshair lines are drawn on viewports.
    pub(crate) show_crosshair: bool,
    /// Shared voxel cursor used to synchronize all MPR viewports.
    pub(crate) linked_cursor: Option<LinkedCursor>,
    /// Cine playback controller for automatic slice stepping.
    pub(crate) cine: CinePlayback,

    /// Current voxel intensity value under the pointer (HU or relative).
    pub(crate) pointer_intensity: f32,
    /// SUVbw value under the pointer for PET volumes; `None` for non-PET or unavailable params.
    pub(crate) pointer_suv: Option<f32>,
    /// Cached voxel intensity histogram for the loaded volume.
    ///
    /// Pending interactive loads clear the old bins before publishing new ones.
    /// Used to render the W/L histogram panel in the sidebar and the native
    /// window panel overlay.
    pub(crate) cached_histogram: Option<crate::render::histogram::Histogram>,
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) histogram_job: Option<super::volume_state::histogram::Job>,

    // ── Series browser ────────────────────────────────────────────────────────

    // ── Status ────────────────────────────────────────────────────────────────
    /// Message shown in the bottom status bar.
    pub(crate) status_message: String,
    #[cfg(not(target_arch = "wasm32"))]
    /// Path queued for loading on the next native host update cycle.
    pub(crate) pending_load: Option<VolumeInput>,

    /// Monotonic publication generations for primary and secondary loads.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) load_generations: [u64; 2],
    /// At most one bounded decode task per viewer target.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) load_tasks: [Option<super::load_tasks::LoadTask>; 2],
    // ── PACS panel ────────────────────────────────────────────────────────────

    // ── GPU renderer (native only) ────────────────────────────────────────────
}

impl SnapApp {
    /// Advance the render revision after a state transition changes pixels.
    pub(crate) fn bump_visual_revision(&mut self) {
        self.visual_revision = self.visual_revision.saturating_add(1);
    }
}
