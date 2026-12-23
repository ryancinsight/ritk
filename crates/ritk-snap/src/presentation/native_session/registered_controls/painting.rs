//! Registered pane and camera presentation.

use super::super::layout::text::{fit_text, text_command};
use super::super::layout::{text_style, NativeViewport, OverlayCommands};
use super::{
    image_index, image_name, surface_controls, DragKind, Layout, RegisteredControls, HEIGHT,
};
use crate::render::registered_slice::RegisteredViewer;
use anyhow::Result;
use metis_platform::rasterizer::CornerRadius;
use metis_platform::{Color, Framebuffer, Rect};
use metis_ui_lang::DisplayCommand;

const BG: Color = Color::rgb(35, 40, 47);
const BTN: Color = Color::rgb(56, 63, 72);
const ACTIVE: Color = Color::rgb(32, 105, 145);
const FG: Color = Color::rgb(232, 239, 245);

impl RegisteredControls {
    pub(in crate::presentation::native_session) fn render(
        &self,
        framebuffer: &mut Framebuffer,
        viewports: &[NativeViewport],
        model: &RegisteredViewer,
        points: [Option<[usize; 3]>; 3],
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
            let short_name = |image| {
                let index = image_index(image);
                let unit = if model.image_uses_suv(index) {
                    " SUVbw"
                } else {
                    ""
                };
                format!("{}{unit}", index + 1)
            };
            let caption = match settings.overlay {
                Some(image) if settings.opacity > 0. => format!(
                    "{} {} + {} @ {:.0}%",
                    if self.open[pane] { "[-]" } else { "[+]" },
                    short_name(settings.base),
                    short_name(image),
                    settings.opacity * 100.
                ),
                _ => format!("{} | {}", if self.open[pane] { "[-]" } else { "[+]" }, base),
            };
            paint_row(&mut overlay, layout.header, &caption, ACTIVE, style);
            if let Some(list) = self.lists[pane] {
                let count = model.image_count();
                for (row, rect) in layout.rows.into_iter().enumerate() {
                    let (label, color) = if let Some(slot) = list.choice(row, count) {
                        let (image, current) = if list.overlay {
                            (
                                super::selection::overlay_at(slot, settings.base),
                                settings.overlay,
                            )
                        } else {
                            (
                                Some(super::selection::from_index(slot)),
                                Some(settings.base),
                            )
                        };
                        let label = image.map_or_else(|| "None".to_owned(), name);
                        let color = if image == current { ACTIVE } else { BTN };
                        (label, color)
                    } else if row == 0 {
                        let title = if list.overlay { "< Overlay" } else { "< Image" };
                        (title.to_owned(), BG)
                    } else if row == 4 && count > super::AcquisitionList::PAGE {
                        let first = list.start + 1;
                        let last = count.min(list.start + super::AcquisitionList::PAGE);
                        (format!("Next page >  {first}-{last} / {count}"), BG)
                    } else {
                        (String::new(), BG)
                    };
                    paint_row(&mut overlay, rect, &label, color, style);
                }
            } else if self.open[pane] {
                let secondary = settings.overlay.map_or_else(|| "None".to_owned(), name);
                paint_selector(
                    &mut overlay,
                    layout.rows[0],
                    &format!("v Image: {base}"),
                    style,
                );
                paint_selector(
                    &mut overlay,
                    layout.rows[1],
                    &format!("v Overlay: {secondary}"),
                    style,
                );
                paint_slider(
                    &mut overlay,
                    &layout,
                    DragKind::Image,
                    settings.opacity,
                    style,
                );
                let mut row = layout.rows[3];
                let mark = if settings.labels_visible {
                    "[x]"
                } else {
                    "[ ]"
                };
                let title = if self.has_pet {
                    let button = layout.pet_button();
                    row.width -= button.width;
                    let palette = match model.pet_maps[pane] {
                        crate::render::NamedColorMap::Hot => "PET Hot",
                        _ => "PET Gray",
                    };
                    paint_row(&mut overlay, button, palette, ACTIVE, style);
                    "Labels"
                } else {
                    "Canonical labels"
                };
                paint_row(&mut overlay, row, &format!("{mark} {title}"), BTN, style);
                paint_slider(
                    &mut overlay,
                    &layout,
                    DragKind::Label,
                    settings.label_opacity,
                    style,
                );
            } else if let Some(point) = points[pane] {
                let layers = [
                    ("Base", Some(settings.base)),
                    ("Mix", settings.overlay.filter(|_| settings.opacity > 0.)),
                ];
                let mut rows = layout.rows.into_iter();
                for (role, image) in layers {
                    let Some(image) = image else {
                        continue;
                    };
                    let index = image_index(image);
                    if !model.image_uses_suv(index) {
                        continue;
                    }
                    let value = model.sample_suvbw(image, point)?;
                    let label = uptake_label(role, index, value);
                    // Never ellipsize a number, sign or exponent.
                    if let Some(rect) = rows.next()
                        && fit_text(&label, rect.width - 10, style) == label
                    {
                        paint_row(&mut overlay, rect, &label, BG, style);
                    }
                }
            }
            overlay.into_display_list().render_to(framebuffer);
        }
        if let Some(camera) = camera
            && let Some(rects) = surface_controls(viewports)
        {
            let mut overlay = OverlayCommands::with_capacity(26)?;
            let labels = ["Az -", "Az +", "El -", "El +"];
            for (rect, label) in rects.into_iter().zip(labels) {
                paint_row(&mut overlay, rect, label, ACTIVE, style);
            }
            for (rect, label, control) in super::surface_presets(&rects) {
                let selected = matches!(
                    control,
                    super::Control::SurfacePreset(preset) if preset.angles() == camera
                );
                let color = if selected { ACTIVE } else { BTN };
                // These fixed labels fit even the minimum layout. Generic
                // ellipsis measurement can discard single glyphs entirely.
                fill(&mut overlay, rect, color);
                if let Some(bounds) = style.extent(0, 0, label) {
                    let inset = if label.len() == 1 {
                        (rect.width - 10) / 2
                    } else {
                        5
                    };
                    overlay.push(text_command(
                        label,
                        rect.x + inset - bounds.x,
                        rect.y + (rect.height - bounds.height) / 2 - bounds.y,
                        style,
                    ));
                }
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
                &format!("View from  •  Az {:.0} / El {:.0}", camera[0], camera[1]),
                BG,
                style,
            );
            overlay.into_display_list().render_to(framebuffer);
        }
        Ok(())
    }
}

pub(super) fn uptake_label(role: &str, index: usize, value: Option<f64>) -> String {
    let number = match value {
        None => "N/A".to_owned(),
        Some(v) if v != 0. && !(0.001..10_000.0).contains(&v.abs()) => format!("{v:.2e}"),
        Some(v) => format!("{v:.3}"),
    };
    format!("{role} {} SUVbw {number}", index + 1)
}

fn fill(commands: &mut OverlayCommands, rect: Rect, color: Color) {
    commands.push(DisplayCommand::FillRect {
        rect,
        radius: CornerRadius::SQUARE,
        color,
    });
}

pub(in crate::presentation::native_session) fn paint_row(
    commands: &mut OverlayCommands,
    rect: Rect,
    label: &str,
    color: Color,
    style: super::super::layout::TextStyle,
) {
    fill(commands, rect, color);
    let label = fit_text(label, rect.width - 10, style);
    if let Some(bounds) = style.extent(0, 0, &label) {
        commands.push(text_command(
            label.into_owned(),
            rect.x + 5 - bounds.x,
            rect.y + (rect.height - bounds.height) / 2 - bounds.y,
            style,
        ));
    }
}

fn paint_selector(
    commands: &mut OverlayCommands,
    rect: Rect,
    label: &str,
    style: super::super::layout::TextStyle,
) {
    let h = rect.height;
    paint_row(
        commands,
        Rect::new(rect.x, rect.y, HEIGHT, h),
        "<",
        ACTIVE,
        style,
    );
    paint_row(
        commands,
        Rect::new(rect.x + HEIGHT, rect.y, rect.width - 2 * HEIGHT, h),
        label,
        BTN,
        style,
    );
    paint_row(
        commands,
        Rect::new(rect.x + rect.width - HEIGHT, rect.y, HEIGHT, h),
        ">",
        ACTIVE,
        style,
    );
}

fn paint_slider(
    commands: &mut OverlayCommands,
    layout: &Layout,
    kind: DragKind,
    value: f32,
    style: super::super::layout::TextStyle,
) {
    let row = layout.rows[match kind {
        DragKind::Image => 2,
        DragKind::Label => 4,
    }];
    let prefix = match kind {
        DragKind::Image => "Mix",
        DragKind::Label => "Labels",
    };
    paint_row(
        commands,
        row,
        &format!("{prefix} {:.0}%", value * 100.),
        BG,
        style,
    );
    let track = layout.slider(kind);
    fill(commands, track, BTN);
    let width = (f64::from(value) * f64::from(track.width)).round() as i32;
    if width > 0 {
        fill(
            commands,
            Rect::new(track.x, track.y, width, track.height),
            ACTIVE,
        );
    }
}
