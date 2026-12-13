//! Per-pane slice navigation using Métis scrollbar geometry.

use anyhow::{anyhow, Result};
use metis_platform::rasterizer::{fill_rect, CornerRadius};
use metis_platform::{Color, Rect};
use metis_ui_lang::{ScrollbarAxis, ScrollbarGeometry};

use super::layout::NativeViewport;
use super::NativeViewerSession;

const MIN_PANEL_WIDTH: i32 = 24;
const BASE_DPI: u32 = 96;
const MAX_DPI: u32 = 2 * BASE_DPI;
const TRACK_POINTS: u32 = 12;
const EDGE_POINTS: u32 = 1;
const GAP_POINTS: u32 = 2;

// Keep label and histogram placement stable across scale changes, reserving
// the maximum occupied width. Paint and hit testing use the current density.
pub(super) const RIGHT_GUTTER: i32 = 2 * (TRACK_POINTS + EDGE_POINTS + GAP_POINTS) as i32;

#[derive(Debug, Clone, Copy)]
pub(super) struct SliceRail {
    width: i32,
    edge: i32,
    pub(super) gutter: i32,
}

impl SliceRail {
    pub(super) fn for_dpi(dpi: u32) -> Result<Self> {
        let density = dpi.clamp(BASE_DPI, MAX_DPI);
        let pixels = |points: u32| i32::try_from((points * density).div_ceil(BASE_DPI));
        let width = pixels(TRACK_POINTS)?;
        let edge = pixels(EDGE_POINTS)?;
        Ok(Self {
            width,
            edge,
            gutter: width + edge + pixels(GAP_POINTS)?,
        })
    }
}

const VERTICAL_INSET: i32 = 28;
const TRACK_COLOR: Color = Color::rgb(47, 55, 64);
const THUMB_COLOR: Color = Color::rgb(77, 207, 255);

#[derive(Debug, Clone, Copy)]
pub(super) struct SliceScrollbar {
    pub(super) geometry: ScrollbarGeometry,
    pub(super) offset: u64,
}

impl NativeViewerSession {
    pub(super) fn render_slice_scrollbars(&mut self) -> Result<()> {
        let rail = SliceRail::for_dpi(self.dpi)?;
        for (index, viewport) in self.viewports.iter_mut().enumerate() {
            let app = if self.workspace_layout.is_grid() && index > 0 {
                &self
                    .compare_panels
                    .get(index - 1)
                    .ok_or_else(|| anyhow!("series panel state is missing"))?
                    .app
            } else {
                &self.app
            };
            if app.loaded.is_none() {
                viewport.scrollbar = None;
                continue;
            }
            let (slice, total) = app.axis_slice_info(viewport.axis());
            viewport.scrollbar = geometry(viewport, slice, total, rail)?;
            if let Some(scrollbar) = viewport.scrollbar {
                for (rect, color) in [
                    (scrollbar.geometry.track(), TRACK_COLOR),
                    (scrollbar.geometry.thumb(), THUMB_COLOR),
                ] {
                    fill_rect(&mut self.framebuffer, rect, CornerRadius::SQUARE, color);
                }
            }
        }
        Ok(())
    }
}

fn geometry(
    viewport: &NativeViewport,
    slice: usize,
    total: usize,
    rail: SliceRail,
) -> Result<Option<SliceScrollbar>> {
    let width = i32::try_from(viewport.panel_width)?;
    let height = i32::try_from(viewport.panel_height)?;
    if width < MIN_PANEL_WIDTH || total <= 1 || height <= 2 * VERTICAL_INSET {
        return Ok(None);
    }
    let track_width = rail.width.min(width / 3);
    let track = Rect::new(
        i32::try_from(viewport.panel_x)? + width - rail.edge - track_width,
        i32::try_from(viewport.panel_y)? + VERTICAL_INSET,
        track_width,
        height - 2 * VERTICAL_INSET,
    );
    let offset = u64::try_from(slice)?;
    // Keep the Métis offset range exactly 0..=last. For track height H,
    // choose the smallest span s with floor(H*s/(last+s)) >= target.
    // Bound the target to half the track so compact grids keep drag travel.
    let last = u64::try_from(total - 1)?;
    let target = (2 * ScrollbarGeometry::MIN_THUMB_EXTENT).min(track.height / 2);
    let span = (u128::from(last) * u128::try_from(target)?)
        .div_ceil(u128::try_from(track.height - target)?);
    let span = u32::try_from(span.max(1))?;
    Ok(ScrollbarGeometry::new(
        ScrollbarAxis::Vertical,
        track,
        last.checked_add(u64::from(span))
            .ok_or_else(|| anyhow!("slice scrollbar extent overflow"))?,
        span,
        offset,
    )
    .map(|geometry| SliceScrollbar { geometry, offset }))
}
