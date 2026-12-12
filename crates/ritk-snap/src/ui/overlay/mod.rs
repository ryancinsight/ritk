//! DICOM-style 4-corner information overlay and patient-orientation labels.
//!
//! # Overlay layout
//!
//! ```text
//! ┌─────────────────────────────────────────┐
//! │ Patient Name          Series Desc       │
//! │ Patient ID            Modality / Date   │
//! │                                         │
//! │                                         │
//! │ Slice N/M             W: WWWW C: CCCC   │
//! │ Spacing               Zoom: ZZZ%        │
//! │ Dimensions            Value: VVVV          │
//! └─────────────────────────────────────────┘
//! ```
//!
//! Orientation letters use the LPS patient-coordinate convention: the
//! dominant direction-cosine component selects L/R, A/P, or S/I, and its sign
//! selects the facing edge.

use egui::{Align2, Color32, FontId, Painter, Pos2, Rect};

mod details;

use super::anatomical_label_for_axis;
use super::coordinate_system::{
    edge_slot, orientation_labels, remap_labels_by_slots, OrientationLabels,
};
use crate::render::WindowLevel;
use crate::ui::{axis_slice_dimensions, ViewTransform};
use crate::LoadedVolume;

// ── constants ──────────────────────────────────────────────────────────────────

/// Font size for overlay text (points).
const OVERLAY_FONT_SIZE: f32 = 12.0;

/// Colour for all overlay text.
const OVERLAY_TEXT_COLOR: Color32 = Color32::from_rgb(255, 255, 160); // warm yellow

/// Colour for orientation labels (brighter white for visibility).
const ORIENT_LABEL_COLOR: Color32 = Color32::WHITE;

/// Margin from the viewport edge (pixels).
const MARGIN: f32 = 6.0;

/// Backing inset keeps antialiased glyph edges away from image pixels.
const TEXT_PADDING: f32 = 2.0;
const ORIENTATION_FONT_SIZE: f32 = 14.0;

// ── OverlayRenderer ───────────────────────────────────────────────────────────

/// Per-frame display state passed to `OverlayRenderer::draw`.
///
/// Groups axis/slice/WL/zoom/cursor parameters so the function stays within
/// the argument limit.
pub struct OverlayContext {
    pub axis: usize,
    pub slice_index: usize,
    pub wl: WindowLevel,
    pub zoom: f32,
    pub cursor_value: Option<f32>,
    pub stored_value: Option<String>,
    pub pointer_intensity: f32,
    pub pointer_suv: Option<f32>,
    pub cursor_suv: Option<f32>,
    /// Transform applied to the source slice before it is displayed.
    pub view_transform: ViewTransform,
}

/// Renders DICOM-style information overlays on a viewport rectangle.
///
/// All methods are stateless; call them with the current render state on
/// every frame.
pub struct OverlayRenderer;

impl OverlayRenderer {
    // ── Public API ────────────────────────────────────────────────────────────

    /// Draw the standard 4-corner DICOM text overlay.
    ///
    /// Corner assignments:
    ///
    /// | Corner      | Content                                          |
    /// |-------------|--------------------------------------------------|
    /// | Top-left    | Patient Name, Patient ID                         |
    /// | Top-right   | Series description, Modality, Study date         |
    /// | Bottom-left | Slice N/M, Voxel spacing, Image dimensions       |
    /// | Bottom-right| Window width/centre, Zoom %, cursor value    |
    ///
    /// # Parameters
    /// - `painter`      — egui painter for the viewport.
    /// - `rect`         — viewport rectangle in screen coordinates.
    /// - `volume`       — loaded volume supplying metadata.
    /// - `ctx`          — axis, slice, presentation and sampled-value context.
    ///
    /// Returns all annotation text when the measured layout cannot fit without
    /// overlap. The caller must expose it with [`Self::show_details`]. Orientation
    /// labels participate in this same layout, rather than painting independently.
    #[must_use]
    pub fn draw(
        painter: &Painter,
        rect: Rect,
        volume: &LoadedVolume,
        ctx: OverlayContext,
    ) -> Option<String> {
        let rect = rect.intersect(painter.clip_rect());
        let OverlayContext {
            axis,
            slice_index,
            wl,
            zoom,
            cursor_value,
            stored_value,
            pointer_intensity,
            pointer_suv,
            cursor_suv,
            view_transform,
        } = ctx;
        let [depth, rows, cols] = volume.shape;

        // ── Top-left: patient information ──────────────────────────────────
        let patient_name = volume
            .patient_name
            .as_deref()
            .unwrap_or("(no name)")
            .to_string();
        let patient_id = volume.patient_id.as_deref().unwrap_or("").to_string();

        let tl_text = if patient_id.is_empty() {
            patient_name
        } else {
            format!("{}\nID: {}", patient_name, patient_id)
        };
        // ── Top-right: series / modality / date ────────────────────────────
        let series_desc = volume
            .series_description
            .as_deref()
            .unwrap_or("")
            .to_string();
        let modality = volume.modality.as_deref().unwrap_or("").to_string();
        let study_date = volume.study_date.as_deref().unwrap_or("").to_string();

        let mut tr_lines: Vec<String> = Vec::new();
        if !series_desc.is_empty() {
            tr_lines.push(series_desc);
        }
        if !modality.is_empty() {
            tr_lines.push(modality);
        }
        if !study_date.is_empty() {
            tr_lines.push(format!("Date: {}", study_date));
        }
        // ── Bottom-left: slice, spacing, dimensions ────────────────────────
        let (total_slices, dim_w, dim_h) = match axis {
            0 => (depth, cols, rows),
            1 => (rows, cols, depth),
            _ => (cols, rows, depth),
        };
        let axis_name = anatomical_label_for_axis(Some(volume), axis);

        let [dz, dy, dx] = volume.spacing;
        let spacing_str = format!("{:.2} × {:.2} × {:.2} mm", dx, dy, dz);
        let dims_str = format!("{}×{}×{}", cols, rows, depth);
        let slice_str = format!(
            "{}: {}/{}   {}×{}",
            axis_name,
            slice_index + 1,
            total_slices,
            dim_w,
            dim_h
        );
        let mut bl_text = format!(
            "{}\nSpacing: {}\nDims: {}",
            slice_str, spacing_str, dims_str
        );
        if let Some(label) = volume.reconstructed_slice_label(axis, slice_index) {
            bl_text.push('\n');
            bl_text.push_str(label);
        }
        // ── Bottom-right: W/L, zoom, cursor, pointer ──────────────────────
        let wl_str = format!("W:{:.0} C:{:.0}", wl.width, wl.center);
        let zoom_str = format!("Zoom: {:.0}%", zoom * 100.0);
        let mut cursor_val_str = format_cursor_str(cursor_value, cursor_suv);
        if let Some(value) = stored_value {
            cursor_val_str.push_str(&format!("  Stored value: {value}"));
        }
        let pointer_val_str = format_pointer_str(pointer_intensity, pointer_suv);
        let br_lines: Vec<&str> = [
            &wl_str as &str,
            &zoom_str as &str,
            &cursor_val_str as &str,
            &pointer_val_str as &str,
        ]
        .iter()
        .filter(|s| !s.is_empty())
        .copied()
        .collect();
        let labels =
            orientation_labels_for_transform(axis, &volume.direction, volume.shape, view_transform);
        let blocks = [
            (Align2::LEFT_TOP, tl_text),
            (Align2::RIGHT_TOP, tr_lines.join("\n")),
            (Align2::LEFT_BOTTOM, bl_text),
            (Align2::RIGHT_BOTTOM, br_lines.join("\n")),
        ];
        let mut layout = Vec::with_capacity(8);
        for (anchor, text) in &blocks {
            if !text.is_empty() {
                let galley = Self::layout_corner(painter, rect, text, OVERLAY_TEXT_COLOR);
                let bounds = anchor.anchor_size(Self::anchor_pos(rect, *anchor), galley.size());
                layout.push((bounds, galley, OVERLAY_TEXT_COLOR));
