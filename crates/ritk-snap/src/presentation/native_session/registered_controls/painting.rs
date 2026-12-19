//! Registered pane and camera presentation.

use super::super::layout::{text_style, NativeViewport, OverlayCommands};
use super::{
    image_index, image_name, paint_row, paint_selector, paint_slider, surface_controls, DragKind,
    Layout, RegisteredControls, ACTIVE, BG, BTN, FG, HEIGHT,
};
use crate::render::registered_slice::RegisteredViewer;
use anyhow::Result;
use metis_platform::{Framebuffer, Rect};

impl RegisteredControls {
    pub(in crate::presentation::native_session) fn render(
        &self,
        framebuffer: &mut Framebuffer,
        viewports: &[NativeViewport],
        model: &RegisteredViewer,
        camera: Option<[f64; 2]>,
        anonymize: bool,
    ) -> Result<()> {
        let style = text_style(FG, 13)?;
        for (pane, viewport) in viewports.iter().take(3).enumerate() {
            let Some(layout) = Layout::for_pane(viewport) else {
                continue;
            };
            let Some(settings) = model.viewport(pane) else {
                continue;
            };
            let mut overlay = OverlayCommands::with_capacity(25)?;
            let name = |image| image_name(model, image, anonymize);
            let base = name(settings.base);
            let caption = match settings.overlay {
                Some(image) if settings.opacity > 0. => format!(
                    "{} {} + {} @ {:.0}%",
                    if self.open[pane] { "[-]" } else { "[+]" },
                    image_index(settings.base) + 1,
                    image_index(image) + 1,
                    settings.opacity * 100.
                ),
                _ => format!("{} | {}", if self.open[pane] { "[-]" } else { "[+]" }, base),
            };
            paint_row(&mut overlay, layout.header, &caption, ACTIVE, style);
            if self.open[pane] {
                let secondary = settings.overlay.map_or_else(|| "None".to_owned(), name);
                paint_selector(
                    &mut overlay,
                    layout.rows[0],
                    &format!("Image: {base}"),
                    style,
                );
                paint_selector(
                    &mut overlay,
                    layout.rows[1],
                    &format!("Overlay: {secondary}"),
                    style,
                );
                paint_slider(
                    &mut overlay,
                    &layout,
                    DragKind::Image,
                    settings.opacity,
                    style,
                );
                paint_row(
                    &mut overlay,
                    layout.rows[3],
                    if settings.labels_visible {
                        "[x] Canonical labels"
                    } else {
                        "[ ] Canonical labels"
                    },
                    BTN,
                    style,
                );
                paint_slider(
                    &mut overlay,
                    &layout,
                    DragKind::Label,
                    settings.label_opacity,
                    style,
                );
            }
            overlay.into_display_list().render_to(framebuffer);
        }
        if let Some(camera) = camera
            && let Some(rects) = surface_controls(viewports)
        {
            let mut overlay = OverlayCommands::with_capacity(12)?;
            let labels = ["Az -", "Az +", "El -", "El +"];
            for (rect, label) in rects.into_iter().zip(labels) {
                paint_row(&mut overlay, rect, label, ACTIVE, style);
            }
            let first = rects[0];
            let last = rects[3];
            paint_row(
                &mut overlay,
                Rect::new(
                    first.x,
                    first.y + HEIGHT,
                    last.x + last.width - first.x,
                    HEIGHT,
                ),
                &format!("Surface | Az {:.0} / El {:.0}", camera[0], camera[1]),
                BG,
                style,
            );
            overlay.into_display_list().render_to(framebuffer);
        }
        Ok(())
    }
}
