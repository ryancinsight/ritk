//! Pixel composition for native presentation layouts.

use anyhow::{anyhow, bail, Result};
use metis_platform::{Color, Framebuffer};

use super::super::frame::RenderedView;
use super::super::projection::RenderedProjection;
use super::geometry::{
    placement_geometry, placement_with_bounds, NativeViewport, ScreenRect, ViewportArea,
    VIEW_GAP_PIXELS,
};
use super::overlay::{application_overlay, projection_overlay, ClinicalOverlay};
use crate::presentation::PresentationFrame;
use crate::tools::interaction::ViewportOffset;

/// Compose the three views into one bounded Métis framebuffer.
pub(crate) fn surface_frames(
    views: &[RenderedView; 3],
    surface_width: u32,
    surface_height: u32,
    viewport_area: ViewportArea,
    zoom: f32,
    pan_offset: ViewportOffset,
    cine_enabled: bool,
    cine_fps: f32,
    show_application_overlay: bool,
    clinical: Option<&ClinicalOverlay<'_>>,
) -> Result<(Framebuffer, [NativeViewport; 3])> {
    if surface_width == 0 || surface_height == 0 {
        bail!("native surface dimensions must be nonzero while rendering");
    }
    if !zoom.is_finite() || zoom <= 0.0 {
        bail!("native viewer zoom must be finite and positive");
    }
    let gaps = VIEW_GAP_PIXELS
        .checked_mul(2)
        .ok_or_else(|| anyhow!("native view gap arithmetic overflows"))?;
    let available_width = viewport_area
        .width
        .checked_sub(gaps)
        .ok_or_else(|| anyhow!("native viewport area is narrower than its view separators"))?;
    if available_width < 3 {
        bail!("native surface cannot allocate three orthogonal view panels");
    }
    let base_width = available_width / 3;
    let remainder = available_width % 3;
    let panel_widths = [
        base_width + u32::from(remainder > 0),
        base_width + u32::from(remainder > 1),
        base_width,
    ];
    let third_panel_offset = panel_widths[0]
        .checked_add(VIEW_GAP_PIXELS)
        .and_then(|x| x.checked_add(panel_widths[1]))
        .and_then(|x| x.checked_add(VIEW_GAP_PIXELS))
        .ok_or_else(|| anyhow!("native third panel offset overflows"))?;
    let panel_x1 = viewport_area
        .x
        .checked_add(panel_widths[0])
        .and_then(|x| x.checked_add(VIEW_GAP_PIXELS))
        .ok_or_else(|| anyhow!("native second panel x overflows"))?;
    let panel_x2 = viewport_area
        .x
        .checked_add(third_panel_offset)
        .ok_or_else(|| anyhow!("native third panel x overflows"))?;
    let mut framebuffer = Framebuffer::new(surface_width, surface_height)
        .map_err(|error| anyhow!("allocate native viewer framebuffer: {error}"))?;
    framebuffer.clear(Color::BLACK);
    let viewports = [
        placement_with_bounds(
            &views[0],
            viewport_area.x,
            viewport_area.y,
            panel_widths[0],
            viewport_area.height,
            zoom,
            pan_offset,
        )?,
        placement_with_bounds(
            &views[1],
            panel_x1,
            viewport_area.y,
            panel_widths[1],
            viewport_area.height,
            zoom,
            pan_offset,
        )?,
        placement_with_bounds(
            &views[2],
            panel_x2,
            viewport_area.y,
            panel_widths[2],
            viewport_area.height,
            zoom,
            pan_offset,
        )?,
    ];
    for (view, viewport) in views.iter().zip(&viewports) {
        blit_frame(
            &mut framebuffer,
            view,
            viewport,
            surface_width,
            surface_height,
        )?;
    }
    if show_application_overlay {
        let overlay = application_overlay(views, &viewports, cine_enabled, cine_fps, clinical)?;
        overlay.into_display_list().render_to(&mut framebuffer);
    }
    Ok((framebuffer, viewports))
}

/// Compose orthogonal planes and a RITK scalar projection in a bounded 2×2 layout.
pub(crate) fn surface_frames_with_projection(
    views: &[RenderedView; 3],
    projection: &RenderedProjection,
    surface_width: u32,
    surface_height: u32,
    viewport_area: ViewportArea,
    zoom: f32,
    pan_offset: ViewportOffset,
    cine_enabled: bool,
    cine_fps: f32,
    show_application_overlay: bool,
    clinical: Option<&ClinicalOverlay<'_>>,
) -> Result<(Framebuffer, [NativeViewport; 3])> {
    let mut composition = compose_four_panel(
        views,
        &projection.frame,
        [surface_width, surface_height],
        viewport_area,
        PaneNavigation { zoom, pan_offset },
        if projection.registered_surface {
            PaneNavigation {
                zoom: 1.0,
                pan_offset: ViewportOffset::new(0.0, 0.0),
            }
        } else {
            PaneNavigation { zoom, pan_offset }
        },
    )?;
    if show_application_overlay {
        let mut overlay = application_overlay(
            views,
            &composition.viewports,
            cine_enabled,
            cine_fps,
            clinical,
        )?;
        overlay.extend(projection_overlay(
            projection,
            composition.fourth_panel.x,
            composition.fourth_panel.y,
            composition.fourth_panel.width,
            composition.fourth_panel.height,
        )?)?;
        overlay
            .into_display_list()
            .render_to(&mut composition.framebuffer);
    }
    Ok((composition.framebuffer, composition.viewports))
}

#[derive(Clone, Copy)]
struct PaneNavigation {
    zoom: f32,
    pan_offset: ViewportOffset,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PanelBounds {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
}

impl PanelBounds {
    fn screen_rect(self) -> ScreenRect {
        ScreenRect {
            x: f64::from(self.x),
            y: f64::from(self.y),
            width: f64::from(self.width),
            height: f64::from(self.height),
        }
    }
}

struct FourPanelComposition {
    framebuffer: Framebuffer,
    viewports: [NativeViewport; 3],
    fourth_panel: PanelBounds,
}

/// Place three orthogonal frames and a host-neutral fourth frame in one grid.
fn compose_four_panel(
    views: &[RenderedView; 3],
    fourth_frame: &PresentationFrame,
    surface_size: [u32; 2],
    viewport_area: ViewportArea,
    orthogonal: PaneNavigation,
    fourth: PaneNavigation,
) -> Result<FourPanelComposition> {
    let [surface_width, surface_height] = surface_size;
    if surface_width == 0 || surface_height == 0 {
        bail!("native surface dimensions must be nonzero while rendering");
    }
    if !orthogonal.zoom.is_finite() || orthogonal.zoom <= 0.0 {
        bail!("native viewer zoom must be finite and positive");
    }
    if !fourth.zoom.is_finite() || fourth.zoom <= 0.0 {
        bail!("native fourth-panel zoom must be finite and positive");
    }
    let available_width = viewport_area
        .width
        .checked_sub(VIEW_GAP_PIXELS)
        .ok_or_else(|| anyhow!("native four-panel viewport is narrower than its separator"))?;
    let available_height = viewport_area
        .height
        .checked_sub(VIEW_GAP_PIXELS)
        .ok_or_else(|| anyhow!("native four-panel viewport is shorter than its separator"))?;
    if available_width < 2 || available_height < 2 {
        bail!("native four-panel layout cannot allocate four panels");
    }
    let column_widths = [
        available_width / 2 + available_width % 2,
        available_width / 2,
    ];
    let row_heights = [
        available_height / 2 + available_height % 2,
        available_height / 2,
    ];
    let right_x = viewport_area
        .x
        .checked_add(column_widths[0])
        .and_then(|x| x.checked_add(VIEW_GAP_PIXELS))
        .ok_or_else(|| anyhow!("native right panel x overflows"))?;
    let bottom_y = viewport_area
        .y
        .checked_add(row_heights[0])
        .and_then(|y| y.checked_add(VIEW_GAP_PIXELS))
        .ok_or_else(|| anyhow!("native bottom panel y overflows"))?;
    let viewports = [
        placement_with_bounds(
            &views[0],
            viewport_area.x,
            viewport_area.y,
            column_widths[0],
            row_heights[0],
            orthogonal.zoom,
            orthogonal.pan_offset,
        )?,
        placement_with_bounds(
            &views[1],
            right_x,
            viewport_area.y,
            column_widths[1],
            row_heights[0],
            orthogonal.zoom,
            orthogonal.pan_offset,
        )?,
        placement_with_bounds(
            &views[2],
            viewport_area.x,
            bottom_y,
            column_widths[0],
            row_heights[1],
            orthogonal.zoom,
            orthogonal.pan_offset,
        )?,
    ];
    let fourth_panel = PanelBounds {
        x: right_x,
        y: bottom_y,
        width: column_widths[1],
        height: row_heights[1],
    };
    let fourth_image = placement_geometry(
        [fourth_frame.width(), fourth_frame.height()],
        fourth_frame.display_spacing(),
        fourth_panel.x,
        fourth_panel.y,
        fourth_panel.width,
        fourth_panel.height,
        fourth.zoom,
        fourth.pan_offset,
    )?;
    let mut framebuffer = Framebuffer::new(surface_width, surface_height)
        .map_err(|error| anyhow!("allocate native viewer framebuffer: {error}"))?;
    framebuffer.clear(Color::BLACK);
    for (view, viewport) in views.iter().zip(&viewports) {
        blit_frame(
            &mut framebuffer,
            view,
            viewport,
            surface_width,
            surface_height,
        )?;
    }
    blit_rgba_frame(
        &mut framebuffer,
        fourth_frame,
        fourth_image,
        fourth_panel.screen_rect(),
        surface_width,
        surface_height,
    )?;
    Ok(FourPanelComposition {
        framebuffer,
        viewports,
        fourth_panel,
    })
}

pub(super) fn blit_frame(
    framebuffer: &mut Framebuffer,
    view: &RenderedView,
    viewport: &NativeViewport,
    surface_width: u32,
    surface_height: u32,
) -> Result<()> {
    blit_rgba_frame(
        framebuffer,
        &view.frame,
        viewport.image,
        viewport.panel,
        surface_width,
        surface_height,
    )
}

/// Find the first integer pixel whose center is on or beyond an edge.
/// Binary search retains the exact half-open pixel-center convention without
/// floating-point-to-integer casts or rounding at fractional boundaries.
fn first_center_at_or_after(edge: f64, limit: u32) -> u32 {
    let mut low = 0;
    let mut high = limit;
    while low < high {
        let mid = low + (high - low) / 2;
        if f64::from(mid) + 0.5 < edge {
            low = mid + 1;
        } else {
            high = mid;
        }
    }
    low
}

fn panel_pixel_range(origin: f64, extent: f64, limit: u32) -> std::ops::Range<u32> {
    first_center_at_or_after(origin, limit)..first_center_at_or_after(origin + extent, limit)
}

/// Restrict panel columns to samples accepted by the existing pixel-centre rule.
/// Search the actual floating-point sampling expression, not a reconstructed
/// geometric right edge: rounding at a fractional boundary must not lose a pixel.
fn image_column_range(
    columns: std::ops::Range<u32>,
    origin: f64,
    texel: f64,
    samples: f64,
) -> std::ops::Range<u32> {
    if columns.is_empty() || !origin.is_finite() || !texel.is_finite() || texel <= 0.0 {
        return columns;
    }
    let sample = |x| ((f64::from(x) + 0.5 - origin) / texel).floor();
    let first = |threshold| {
        if sample(columns.start) >= threshold {
            return columns.start;
        }
        if sample(columns.end - 1) < threshold {
            return columns.end;
        }
        let mut low = columns.start;
        let mut high = columns.end;
        while low < high {
            let mid = low + (high - low) / 2;
            if sample(mid) < threshold {
                low = mid + 1;
            } else {
                high = mid;
            }
        }
        low
    };
    first(0.0)..first(samples)
}

pub(super) fn blit_rgba_frame(
    framebuffer: &mut Framebuffer,
    frame: &crate::presentation::PresentationFrame,
    image: ScreenRect,
    panel: ScreenRect,
    surface_width: u32,
    surface_height: u32,
) -> Result<()> {
    let frame_width = f64::from(frame.width());
    let frame_height = f64::from(frame.height());
    let texel_x = image.width / frame_width;
    let texel_y = image.height / frame_height;
    let frame_width_usize = usize::try_from(frame.width())?;
    let frame_height_usize = usize::try_from(frame.height())?;
    let columns = image_column_range(
        panel_pixel_range(panel.x, panel.width, surface_width),
        image.x,
        texel_x,
        frame_width,
    );
    for y in panel_pixel_range(panel.y, panel.height, surface_height) {
        let screen_y = f64::from(y) + 0.5;
        // Preserve the predecessor's bounds checks for malformed geometry.
        if screen_y < panel.y || screen_y >= panel.y + panel.height {
            continue;
        }
        let source_y = ((screen_y - image.y) / texel_y).floor();
        if source_y < 0.0 || source_y >= frame_height {
            continue;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "source coordinate is checked against the bounded frame height"
        )]
        let source_y = source_y as usize;
        for x in columns.clone() {
            let screen_x = f64::from(x) + 0.5;
            if !panel.contains(screen_x, screen_y) {
                continue;
            }
            let source_x = ((screen_x - image.x) / texel_x).floor();
            if source_x < 0.0 || source_x >= frame_width {
                continue;
            }
            #[expect(
                clippy::cast_possible_truncation,
                reason = "source coordinate is checked against the bounded frame width"
            )]
            let source_x = source_x as usize;
            let offset = source_y
                .checked_mul(frame_width_usize)
                .and_then(|row| row.checked_add(source_x))
                .and_then(|pixel| pixel.checked_mul(4))
                .ok_or_else(|| anyhow!("native viewer frame offset overflows"))?;
            let pixel = frame
                .rgba()
                .get(offset..offset + 4)
                .ok_or_else(|| anyhow!("native viewer frame storage is truncated"))?;
            let x = i32::try_from(x)?;
            let y = i32::try_from(y)?;
            framebuffer.set_pixel(x, y, Color::rgba(pixel[0], pixel[1], pixel[2], pixel[3]));
        }
    }
    debug_assert_eq!(
        frame_height_usize.checked_mul(frame_width_usize),
        Some(frame.rgba().len() / 4)
    );
    Ok(())
}

#[cfg(test)]
#[path = "composition/tests.rs"]
mod tests;
