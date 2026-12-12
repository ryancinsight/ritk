//! Voxel intensity histogram widget and rendering utilities.
//!
//! # Overview
//!
//! Provides [`draw_histogram`], a stateless function that renders an
//! intensity histogram bar chart with a W/L range overlay into any egui
//! `Ui`. The histogram bars use a log₁₊₁ scale so that high-count bins
//! (e.g. air background in CT) do not visually dominate the display.
//!
//! # Pure helper functions (tested independently)
//!
//! | Function | Contract |
//! |----------|---------|
//! | [`bar_height_log`] | log₁₊₁-scaled bar height from count and peak |
//! | [`wl_to_x`] | linear mapping of an intensity value to an x-pixel |
//!
//! Both functions are O(1), allocation-free, and deterministic; they are
//! suitable for per-frame calls in the egui render loop.
//!
//! # ITK-SNAP parity
//!
//! ITK-SNAP displays a histogram with the current W/L window shaded.
//! [`draw_histogram`] reproduces this with: grey bars (log-scaled) + blue
//! semi-transparent W/L band + orange centre line.

use egui::{Color32, Painter, Pos2, Rect, Stroke, Ui};

use crate::render::histogram::{
    bar_height_log, endpoint_label, histogram_peak_count, positive_span, wl_to_x, Histogram,
};
use crate::ui::histogram_interact::{
    wl_center_from_click, wl_from_histogram_drag, HistogramCanvasGeometry,
};

// ── visual constants ───────────────────────────────────────────────────────────

/// Background fill for the histogram canvas.
const BACKGROUND_COLOR: Color32 = Color32::from_gray(20);

/// Fill colour for histogram bars.
const BAR_COLOR: Color32 = Color32::from_gray(160);

/// Fill colour for the W/L range band (semi-transparent blue).
const WL_BAND_COLOR: Color32 = Color32::from_rgba_premultiplied(40, 100, 200, 50);

/// Stroke colour for the W/L range border.
const WL_BORDER_COLOR: Color32 = Color32::from_rgb(80, 150, 255);

/// Stroke colour for the W/L centre line.
const WL_CENTER_COLOR: Color32 = Color32::from_rgb(255, 190, 60);

/// Height in pixels allocated for the histogram canvas.
const CANVAS_HEIGHT: f32 = 80.0;

// ── draw_histogram ─────────────────────────────────────────────────────────────

/// Render an intensity histogram with a W/L range overlay into `ui`.
///
/// Allocates a rectangle of height `CANVAS_HEIGHT` and full available
/// width, then:
///
/// 1. Fills the background.
/// 2. Draws one bar per bin (log₁₊₁-scaled height).
/// 3. Overlays the W/L window band (centre ± width/2) as a semi-transparent
///    blue rectangle with an orange centre line.
/// 4. Draws `min` and `max` intensity labels below the canvas.
///
/// Does nothing if the histogram is empty (zero bins).
///
/// # Return value
///
/// Returns `Some((new_center, new_width))` when the user has interacted
/// with the canvas during this frame (drag or click), and `None` otherwise.
/// The caller is responsible for clamping and applying the returned values.
pub fn draw_histogram(
    histogram: &Histogram,
    window_center: f32,
    window_width: f32,
    ui: &mut Ui,
) -> Option<(f32, f32)> {
    if histogram.bins == 0 {
        ui.label("(no histogram — load a study first)");
        return None;
    }

    let avail_width = ui.available_width().max(1.0);
    let (rect, response) = ui.allocate_exact_size(
        egui::vec2(avail_width, CANVAS_HEIGHT),
        egui::Sense::click_and_drag(),
    );

    let painter: Painter = ui.painter_at(rect);

    // ── background ────────────────────────────────────────────────────────────
    painter.rect_filled(rect, 2.0, BACKGROUND_COLOR);

    // ── bars ──────────────────────────────────────────────────────────────────
    let peak = histogram_peak_count(histogram);
    let n = histogram.bins;
    let bar_w = rect.width() / n as f32;

    for (i, &count) in histogram.counts.iter().enumerate() {
        let h = bar_height_log(count, peak, rect.height());
        if h <= 0.0 {
            continue;
        }
        let x0 = rect.left() + i as f32 * bar_w;
        let x1 = (x0 + bar_w).min(rect.right());
        let bar_rect = Rect::from_min_max(
            Pos2::new(x0, rect.bottom() - h),
            Pos2::new(x1, rect.bottom()),
        );
        painter.rect_filled(bar_rect, 0.0, BAR_COLOR);
    }

    // ── W/L range overlay ─────────────────────────────────────────────────────
    let hist_min = histogram.min();
    let hist_max = histogram.max();
    if positive_span(hist_min, hist_max).is_some() {
        let l_val = window_center - window_width / 2.0;
        let r_val = window_center + window_width / 2.0;

        let x_l = wl_to_x(l_val, hist_min, hist_max, rect.left(), rect.right());
        let x_r = wl_to_x(r_val, hist_min, hist_max, rect.left(), rect.right());
        let x_c = wl_to_x(window_center, hist_min, hist_max, rect.left(), rect.right());

        // Semi-transparent band
        if (x_r - x_l).abs() > 0.5 {
            let band =
                Rect::from_min_max(Pos2::new(x_l, rect.top()), Pos2::new(x_r, rect.bottom()));
            painter.rect_filled(band, 0.0, WL_BAND_COLOR);
            painter.rect_stroke(band, 0.0, Stroke::new(1.0_f32, WL_BORDER_COLOR));
        }

        // Centre line
        painter.line_segment(
            [Pos2::new(x_c, rect.top()), Pos2::new(x_c, rect.bottom())],
            Stroke::new(1.0_f32, WL_CENTER_COLOR),
        );
    }

    // ── axis labels ───────────────────────────────────────────────────────────
    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new(endpoint_label(hist_min))
                .size(10.0)
                .color(Color32::GRAY),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(
                egui::RichText::new(endpoint_label(hist_max))
                    .size(10.0)
                    .color(Color32::GRAY),
            );
        });
    });

    // ── interaction ───────────────────────────────────────────────────────────
    if response.dragged() {
        let delta = response.drag_delta();
        let (new_c, new_w) = wl_from_histogram_drag(
            delta.x,
            delta.y,
            HistogramCanvasGeometry {
                canvas_width: rect.width(),
                canvas_height: rect.height(),
                hist_min,
                hist_max,
            },
            window_center,
            window_width,
        );
        return Some((new_c, new_w));
    }
    if response.clicked()
        && let Some(pos) = response.interact_pointer_pos()
    {
        let new_c = wl_center_from_click(pos.x, hist_min, hist_max, rect.left(), rect.right());
        return Some((new_c, window_width));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn histogram_scale_overlay_and_labels() {
        let _trace = crate::tests::trace();
        for hi in [1.0, 2.4, 0.003, 1e-9, f32::EPSILON] {
            let h = tracing::info_span!("arrange", hi)
                .in_scope(|| crate::render::histogram::compute_histogram(&[0.0, hi], 0.0, hi, 2));
            let output = tracing::info_span!("act").in_scope(|| {
                egui::Context::default().run(egui::RawInput::default(), |ctx| {
                    egui::CentralPanel::default().show(ctx, |ui| {
                        draw_histogram(&h, hi / 2.0, hi / 2.0, ui);
                    });
                })
            });
            let _check = tracing::info_span!("assert", hi).entered();
            let mut labels = Vec::new();
            let mut band = None;
            let mut center = None;
            for shape in output.shapes {
                match shape.shape {
                    egui::Shape::Text(text) => labels.push(text.galley.text().parse::<f32>()),
                    egui::Shape::Rect(rect) if rect.fill == WL_BAND_COLOR => band = Some(rect.rect),
                    egui::Shape::LineSegment { points, stroke }
                        if matches!(
                            stroke.color,
                            egui::epaint::ColorMode::Solid(WL_CENTER_COLOR)
                        ) =>
                    {
                        center = Some(points[0].x)
                    }
                    _ => {}
                }
            }
            let band = band.expect("visible window band");
            assert_eq!(center, Some(band.center().x));
            assert_eq!(labels, [Ok(0.0), Ok(hi)]);
        }
    }
}
