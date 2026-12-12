//! Per-axis viewport renderer for [`SnapApp`].
//
//! Builds or refreshes GPU textures, computes spacing-aware fit scales,
//! paints overlays (DICOM 4-corner, crosshair, annotations), and dispatches
//! pointer / wheel events to the active tool.
//
//! The secondary / fused-compare viewport lives in [`super::viewport_compare`].
use super::eframe::EguiApp;
use super::image_placement::ImagePlacement;
use crate::tools::interaction::{Annotation, ToolState};
use crate::ui::overlay::{OverlayContext, OverlayRenderer};
use crate::{
    app::viewer_viewport::ViewerViewport,
    presentation::{PointerButton, PresentationEvent, PresentationModifiers, ViewportPoint},
};
// ── Overlay label constants ──────────────────────────────────────────────────

/// Pixel inset from the viewport corner for overlay text labels.
pub(crate) const OVERLAY_LABEL_INSET: f32 = 6.0;

/// Font size for viewport overlay text labels (proportional points).
pub(crate) const OVERLAY_LABEL_FONT_SIZE: f32 = 12.0;

/// Colour for viewport overlay text labels (white @ 82 % opacity, premultiplied).
pub(crate) const OVERLAY_LABEL_COLOR: egui::Color32 =
    egui::Color32::from_rgba_premultiplied(210, 210, 210, 210);

use crate::ui::{axis_slice_dimensions, ViewTransform};

fn source_point_to_screen(
    point: egui::Pos2,
    origin: egui::Pos2,
    texel_size: egui::Vec2,
    transform: ViewTransform,
    source_size: [usize; 2],
) -> egui::Pos2 {
    let output = transform.source_to_output(point, source_size);
    egui::pos2(
        origin.x + output.x * texel_size.x,
        origin.y + output.y * texel_size.y,
    )
}

fn screen_point_to_source(
    point: egui::Pos2,
    origin: egui::Pos2,
    texel_size: egui::Vec2,
    transform: ViewTransform,
    source_size: [usize; 2],
    output_size: [usize; 2],
) -> egui::Pos2 {
    let output = egui::pos2(
        ((point.x - origin.x) / texel_size.x).clamp(0.0, output_size[0] as f32 * 0.999_999),
        ((point.y - origin.y) / texel_size.y).clamp(0.0, output_size[1] as f32 * 0.999_999),
    );
    transform.output_to_source(output, source_size)
}

fn client_point(point: egui::Pos2) -> Option<ViewportPoint> {
    if !point.x.is_finite() || !point.y.is_finite() {
        return None;
    }
    Some(ViewportPoint::new(f64::from(point.x), f64::from(point.y)))
}

fn map_input_modifiers(input: egui::Modifiers) -> PresentationModifiers {
    // `command` is egui's logical shortcut alias: it mirrors Ctrl on
    // Windows/Linux and Command on macOS. The RITK contract carries the
    // physical Meta state separately, so only `mac_cmd` maps to `meta`.
    PresentationModifiers::new(input.ctrl, input.shift, input.alt, input.mac_cmd)
}

impl EguiApp {
    /// Render one MPR viewport for the given `axis` into `ui`.
    ///
    /// # Responsibilities
    ///
    /// 1. Rebuild the texture for this axis if absent after shell invalidation.
    /// 2. Fit physical slice extents to available space, then apply zoom.
    /// 3. Display the image widget with click-and-drag sensing.
    /// 4. Draw compact axis and slice labels when the full overlay is disabled.
    /// 5. Draw the DICOM 4-corner overlay when `show_overlay` is set.
    /// 6. Draw crosshair lines when `show_crosshair` is set.
    /// 7. Dispatch pointer and wheel events through the shared action adapter.
    pub(crate) fn render_axis_viewport(
        &mut self,
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        axis: usize,
    ) {
        // ── 1. Rebuild texture if stale ────────────────────────────────────────
        let needs_rebuild = match axis {
            0 => self.render.texture.is_none(),
            1 => self.render.coronal_tex.is_none(),
            _ => self.render.sagittal_tex.is_none(),
        };

        if needs_rebuild && self.loaded.is_some() {
            self.rebuild_texture_for_axis(ctx, axis);
        }

        // ── 2. Extract texture ID and size (copy, releases borrow) ─────────────
        let tex_info: Option<(egui::TextureId, [usize; 2])> = match axis {
            0 => self.render.texture.as_ref().map(|t| (t.id(), t.size())),
            1 => self.render.coronal_tex.as_ref().map(|t| (t.id(), t.size())),
            _ => self
                .render
                .sagittal_tex
                .as_ref()
                .map(|t| (t.id(), t.size())),
        };

        let (tex_id, [tex_w_usize, tex_h_usize]) = match tex_info {
            Some(info) => info,
            None => {
                ui.centered_and_justified(|ui| {
                    let label = self.axis_label(axis);
                    ui.label(format!("{label} — open a volume to begin"));
                });
                return;
            }
        };

        // ── 3. Compute spacing-aware fit and render image ─────────────────────
        let Some(volume) = self.loaded.as_ref() else {
            return;
        };
        let placement = match ImagePlacement::show(
            ui,
            egui::load::SizedTexture::new(
                tex_id,
                egui::vec2(tex_w_usize as f32, tex_h_usize as f32),
            ),
            volume,
            axis,
            self.view_transform,
            self.zoom,
            egui::Sense::click_and_drag(),
        ) {
            Ok(placement) => placement,
            Err(error) => {
                self.status_message = format!("Image placement failed: {error}");
                ui.label(&self.status_message);
                return;
            }
        };
        let scale_x = placement.texel_size.x;
        let scale_y = placement.texel_size.y;
        let response = placement.response;
        let Some((source_width, source_height)) = axis_slice_dimensions(volume.shape, axis) else {
            return;
        };
        let source_size = [source_width, source_height];
        let view_transform = self.view_transform;
        let output_size = view_transform.output_size(source_size);
        debug_assert_eq!(output_size, [tex_w_usize, tex_h_usize]);
        let origin = response.rect.min;
        let source_to_screen = |point| {
            source_point_to_screen(
                point,
                origin,
                egui::vec2(scale_x, scale_y),
                view_transform,
                source_size,
            )
        };
        let screen_to_source = |point| {
            screen_point_to_source(
                point,
                origin,
                egui::vec2(scale_x, scale_y),
                view_transform,
                source_size,
                output_size,
            )
        };

        // Track which axis is currently hovered for status/info display
        if response.hovered() || response.has_focus() || response.clicked() {
            self.status_axis = axis;
        }

        // ── 4–6. Overlay text, DICOM overlay, crosshair ────────────────────────
        // Painter::new clones the Arc<Context>; it does not hold a borrow on ui.
        let painter = ui.painter_at(response.rect);

        let (slice_idx, total) = self.axis_slice_info(axis);
        if !self.show_overlay {
            let mut slice_label = format!("{}/{}", slice_idx + 1, total);
            if let Some(label) = self
                .loaded
                .as_ref()
                .and_then(|volume| volume.reconstructed_slice_label(axis, slice_idx))
            {
                slice_label.push('\n');
                slice_label.push_str(label);
            }
            OverlayRenderer::draw_text_anchored(
                &painter,
                response.rect,
                egui::Align2::LEFT_TOP,
                self.axis_label(axis),
                OVERLAY_LABEL_COLOR,
            );
            OverlayRenderer::draw_text_anchored(
                &painter,
                response.rect,
                egui::Align2::RIGHT_TOP,
                &slice_label,
                OVERLAY_LABEL_COLOR,
            );
        }

        // DICOM 4-corner overlay.
        if self.show_overlay
            && let Some(vol) = &self.loaded
        {
            let wl = self.viewer_state.window_level();

            let cursor_value = self.current_cursor_value();

            let details = OverlayRenderer::draw(
                &painter,
                response.rect,
                vol,
                OverlayContext {
                    axis,
                    slice_index: slice_idx,
                    wl,
                    zoom: self.zoom,
                    cursor_value,
                    stored_value: self
                        .linked_cursor
                        .and_then(|cursor| vol.exact_stored_value(cursor.voxel()))
                        .map(|v| v.to_string()),
                    pointer_intensity: self.pointer_intensity,
                    cursor_suv: self.current_cursor_suv(),
                    pointer_suv: self.pointer_suv,
                    view_transform,
                },
            );
            if let Some(details) = details {
                OverlayRenderer::show_details(ui, response.rect, &details);
