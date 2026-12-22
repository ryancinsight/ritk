//! Drawing for the native viewer workspace.

use super::super::super::labels::LabelAction;
use super::super::super::layout::{draw_text, text_style};
use super::super::super::layout::{text::fit_text, WorkspaceLayout};
use super::super::series;
use super::*;
use crate::app::SnapApp;
use crate::presentation::PresentationFrame;
use crate::tools::kind::ToolKind;
use anyhow::{anyhow, Result};
use arrayvec::ArrayString;
use metis_platform::rasterizer::{fill_rect, CornerRadius};
use metis_platform::{Color, Framebuffer, Rect};
use std::fmt::Write as _;

const SURFACE_BACKGROUND: Color = Color::rgb(35, 40, 47);
const TOOLBAR_BACKGROUND: Color = Color::rgb(43, 49, 57);
const STATUS_BACKGROUND: Color = Color::rgb(35, 40, 47);
const CONTROL_BACKGROUND: Color = Color::rgb(56, 63, 72);
const CONTROL_ACTIVE: Color = Color::rgb(32, 105, 145);
const CONTROL_TEXT: Color = Color::rgb(221, 228, 235);
const POPUP_BACKGROUND: Color = Color::rgb(43, 49, 57);
const ICON_COLOR: Color = Color::rgb(190, 202, 213);
const ICON_ACTIVE: Color = Color::rgb(250, 252, 254);
const DIVIDER: Color = Color::rgb(79, 88, 98);
const STATUS_TEXT: Color = Color::rgb(183, 194, 204);

pub(super) fn render(
    layout: &ChromeLayout,
    framebuffer: &mut Framebuffer,
    app: &SnapApp,
    series_previews: &[Option<&PresentationFrame>],
    browser: Option<&SeriesBrowser>,
    workspace_layout: WorkspaceLayout,
    active_panel: usize,
    displayed_series: &[Option<usize>],
) -> Result<()> {
    fill_rect(
        framebuffer,
        layout.geometry.menu_bar,
        CornerRadius::SQUARE,
        SURFACE_BACKGROUND,
    );
    fill_rect(
        framebuffer,
        layout.geometry.toolbar,
        CornerRadius::SQUARE,
        TOOLBAR_BACKGROUND,
    );
    fill_rect(
        framebuffer,
        Rect::new(
            layout.geometry.menu_bar.x,
            layout.geometry.menu_bar.y + layout.geometry.menu_bar.height - 1,
            layout.geometry.menu_bar.width,
            1,
        ),
        CornerRadius::SQUARE,
        DIVIDER,
    );
    fill_rect(
        framebuffer,
        Rect::new(
            layout.geometry.toolbar.x,
            layout.geometry.toolbar.y + layout.geometry.toolbar.height - 1,
            layout.geometry.toolbar.width,
            1,
        ),
        CornerRadius::SQUARE,
        DIVIDER,
    );
    if layout.geometry.series_preview.width > 0 {
        series::render(
            framebuffer,
            layout.geometry.series_preview,
            browser,
            series_previews,
            active_panel,
            displayed_series,
        )?;
    }
    clear_status(layout, framebuffer);
    if let Some(popup) = layout.grid_popup {
        fill_rect(framebuffer, popup, CornerRadius::SQUARE, POPUP_BACKGROUND);
        let border = DIVIDER;
        fill_rect(
            framebuffer,
            Rect::new(popup.x, popup.y, popup.width, 1),
            CornerRadius::SQUARE,
            border,
        );
        fill_rect(
            framebuffer,
            Rect::new(
                popup.x,
                popup.y.saturating_add(popup.height).saturating_sub(1),
                popup.width,
                1,
            ),
            CornerRadius::SQUARE,
            border,
        );
        fill_rect(
            framebuffer,
            Rect::new(popup.x, popup.y, 1, popup.height),
            CornerRadius::SQUARE,
            border,
        );
        fill_rect(
            framebuffer,
            Rect::new(
                popup.x.saturating_add(popup.width).saturating_sub(1),
                popup.y,
                1,
                popup.height,
            ),
            CornerRadius::SQUARE,
            border,
        );
        let picker_style = text_style(CONTROL_TEXT, 12)?;
        draw_text(
            framebuffer,
            popup.x.saturating_add(10),
            popup.y.saturating_add(11),
            "PANEL LAYOUT  |  COLUMNS x ROWS",
            picker_style,
        );
    }

    let control_style = text_style(CONTROL_TEXT, 12)?;
    let active_control_style = text_style(Color::rgb(250, 252, 254), 12)?;
    let menu_item_style = text_style(CONTROL_TEXT, 13)?;
    let toolbar_y = i32::try_from(layout.geometry.menu_height)
        .map_err(|_| anyhow!("native toolbar y exceeds i32"))?;
    for separator in &layout.separators {
        fill_rect(
            framebuffer,
            Rect::new(
                separator.x - 8,
                toolbar_y.saturating_add(8),
                1,
                layout.geometry.toolbar.height.saturating_sub(16),
            ),
            CornerRadius::SQUARE,
            DIVIDER,
        );
    }
    for control in &layout.controls {
        let background = match control.kind {
            ControlKind::MenuTab | ControlKind::Toolbar if control.active => Some(CONTROL_ACTIVE),
            ControlKind::MenuItem | ControlKind::Grid => Some(if control.active {
                CONTROL_ACTIVE
            } else {
                CONTROL_BACKGROUND
            }),
            _ => None,
        };
        if let Some(background) = background {
            fill_rect(framebuffer, control.rect, CornerRadius::SQUARE, background);
        }
        if matches!(control.kind, ControlKind::Toolbar) {
            draw_control_icon(framebuffer, control, app.cine.enabled);
        }
        let x = control
            .rect
            .x
            .checked_add(if matches!(control.kind, ControlKind::MenuTab) {
                12
            } else if matches!(control.kind, ControlKind::Toolbar) {
                30
            } else if matches!(control.kind, ControlKind::Grid) {
                7
            } else {
                10
            })
            .ok_or_else(|| anyhow!("native control text x overflows"))?;
        let y = control
            .rect
            .y
            .checked_add((control.rect.height - 14).max(0) / 2)
            .ok_or_else(|| anyhow!("native control text y overflows"))?;
        let style = if control.active {
            active_control_style
        } else if matches!(control.kind, ControlKind::MenuItem) {
            menu_item_style
        } else {
            control_style
        };
        if let WindowAction::Labels(LabelAction::Select(id)) = control.action
            && let Some(editor) = app.label_editor.as_ref()
            && let Some(entry) = editor.current_map().table.get_label(id)
        {
            let [r, g, b, _] = entry.color.0;
            fill_rect(
                framebuffer,
                Rect::new(x, y, 14, 14),
                CornerRadius::SQUARE,
                Color::rgb(r, g, b),
            );
            let caption = format!("{id}  {}", entry.name);
            let title = fit_text(&caption, control.rect.width - 42, style);
            draw_text(framebuffer, x + 22, y, &title, style);
        } else {
            draw_text(framebuffer, x, y, control.label, style);
        }
    }

    status(layout, framebuffer, app, workspace_layout, active_panel)
}

pub(super) fn clear_status(layout: &ChromeLayout, framebuffer: &mut Framebuffer) {
    fill_rect(
        framebuffer,
        layout.geometry.status_bar,
        CornerRadius::SQUARE,
        STATUS_BACKGROUND,
    );
}

pub(super) fn status(
    layout: &ChromeLayout,
    framebuffer: &mut Framebuffer,
    app: &SnapApp,
    workspace_layout: WorkspaceLayout,
    active_panel: usize,
) -> Result<()> {
    #[cfg(not(target_arch = "wasm32"))]
    let progress = layout.progress.map(|counts| counts.scanning());
    #[cfg(not(target_arch = "wasm32"))]
    let study_status = progress.as_deref().unwrap_or(&app.status_message);
    #[cfg(target_arch = "wasm32")]
    let study_status = app.status_message.as_str();
    let right_status = match (
        workspace_layout.is_grid(),
        app.show_crosshair,
        app.cine.enabled,
    ) {
        (true, _, true) => "Cine: Playing",
        (true, _, false) => "Cine: Paused",
        (false, true, true) => "Crosshair: On  |  Cine: Playing",
        (false, true, false) => "Crosshair: On  |  Cine: Paused",
        (false, false, true) => "Crosshair: Off  |  Cine: Playing",
        (false, false, false) => "Crosshair: Off  |  Cine: Paused",
    };
    let mut layout_status = ArrayString::<48>::new();
    if let Some(grid) = workspace_layout.grid() {
        write!(
            &mut layout_status,
            "Panel {} of {}",
            active_panel.saturating_add(1),
            grid.panel_count()
        )
        .map_err(|_| anyhow!("native panel status exceeds its display buffer"))?;
    } else {
        layout_status
            .try_push_str("MPR workspace")
            .map_err(|_| anyhow!("native layout status exceeds its display buffer"))?;
    }
    let status_y = layout
        .geometry
        .status_bar
        .y
        .checked_add((layout.geometry.status_bar.height - 14).max(0) / 2)
        .ok_or_else(|| anyhow!("native status text y overflows"))?;
    let status_style = text_style(STATUS_TEXT, 12)?;
    let width = i32::try_from(framebuffer.width())
        .map_err(|_| anyhow!("native status width exceeds i32"))?;
    let layout_width = status_style
        .extent(0, status_y, layout_status.as_str())
        .ok_or_else(|| anyhow!("native layout status has no visible extent"))?
        .width;
    let layout_x = width
        .saturating_sub(layout_width)
        .checked_div(2)
        .ok_or_else(|| anyhow!("native layout status x calculation failed"))?;
    series::draw_fit(
        framebuffer,
        12,
        status_y,
        study_status,
        status_style,
        layout_x.saturating_sub(24),
    );
    draw_text(
        framebuffer,
        layout_x,
        status_y,
        layout_status.as_str(),
        status_style,
    );
    if app.jpeg2000_sign_conflict {
        let left = layout_x + layout_width + 12;
        series::draw_fit(
            framebuffer,
            left,
            status_y,
            "J2K sign conflict | Using codestream sign | Check measurements",
            status_style,
            width.saturating_sub(left + 12),
        );
        return Ok(());
    }
    let text_width = status_style
        .extent(0, status_y, right_status)
        .ok_or_else(|| anyhow!("native status text has no visible extent"))?
        .width;
    let x = width.saturating_sub(text_width).saturating_sub(12).max(12);
    draw_text(framebuffer, x, status_y, right_status, status_style);
    Ok(())
}

fn draw_control_icon(framebuffer: &mut Framebuffer, control: &ChromeControl, cine_enabled: bool) {
    let x = control.rect.x.saturating_add(9);
    let y = control
        .rect
        .y
        .saturating_add((control.rect.height.saturating_sub(14)) / 2);
    let color = if control.active {
        ICON_ACTIVE
    } else {
        ICON_COLOR
    };
    match control.action {
        WindowAction::OpenStudy => {
            icon_bar(framebuffer, x, y + 2, 7, 2, color);
            icon_bar(framebuffer, x, y + 4, 14, 2, color);
            icon_bar(framebuffer, x, y + 6, 2, 6, color);
            icon_bar(framebuffer, x + 12, y + 6, 2, 6, color);
            icon_bar(framebuffer, x + 2, y + 10, 11, 2, color);
        }
        WindowAction::TogglePositionSync => {
            for (left, top) in [(0, 6), (6, 0)] {
                for offset in [0, 6] {
                    icon_bar(framebuffer, x + left, y + top + offset, 8, 2, color);
                    icon_bar(framebuffer, x + left + offset, y + top, 2, 8, color);
                }
            }
        }
        WindowAction::AlignCurrentSlices => {
            for left in [1, 9] {
                for top in [1, 10] {
                    icon_bar(framebuffer, x + left, y + top, 4, 3, color);
                }
            }
            icon_bar(framebuffer, x, y + 6, 14, 2, color);
        }
        WindowAction::OpenSeriesPicker => {
            for (x_offset, y_offset) in [(1, 1), (8, 1), (1, 8), (8, 8)] {
                icon_bar(framebuffer, x + x_offset, y + y_offset, 5, 5, color);
            }
        }
        WindowAction::ToggleSeriesPreview => {
            icon_bar(framebuffer, x + 1, y + 1, 4, 12, color);
            icon_bar(framebuffer, x + 7, y + 1, 6, 3, color);
            icon_bar(framebuffer, x + 7, y + 6, 6, 3, color);
            icon_bar(framebuffer, x + 7, y + 11, 6, 2, color);
        }
        WindowAction::SelectTool(ToolKind::WindowLevel) => {
            icon_bar(framebuffer, x + 2, y + 2, 2, 10, color);
            icon_bar(framebuffer, x + 10, y + 2, 2, 10, color);
            icon_bar(framebuffer, x + 4, y + 2, 6, 2, color);
            icon_bar(framebuffer, x + 4, y + 6, 6, 2, color);
            icon_bar(framebuffer, x + 4, y + 10, 6, 2, color);
        }
        WindowAction::SelectTool(ToolKind::Pan) => {
            icon_bar(framebuffer, x + 6, y + 2, 2, 10, color);
            icon_bar(framebuffer, x + 2, y + 6, 10, 2, color);
            icon_bar(framebuffer, x + 5, y, 4, 2, color);
            icon_bar(framebuffer, x + 5, y + 12, 4, 2, color);
            icon_bar(framebuffer, x, y + 5, 2, 4, color);
            icon_bar(framebuffer, x + 12, y + 5, 2, 4, color);
        }
        WindowAction::SelectTool(ToolKind::Zoom) => {
            icon_bar(framebuffer, x + 1, y + 1, 9, 2, color);
            icon_bar(framebuffer, x + 1, y + 3, 2, 7, color);
            icon_bar(framebuffer, x + 8, y + 3, 2, 7, color);
            icon_bar(framebuffer, x + 3, y + 8, 7, 2, color);
            icon_bar(framebuffer, x + 9, y + 9, 5, 2, color);
            icon_bar(framebuffer, x + 12, y + 11, 2, 2, color);
        }
        WindowAction::SelectTool(ToolKind::MeasureLength) => {
            icon_bar(framebuffer, x + 2, y + 6, 11, 2, color);
            icon_bar(framebuffer, x + 1, y + 4, 2, 6, color);
            icon_bar(framebuffer, x + 12, y + 4, 2, 6, color);
        }
        WindowAction::SelectTool(ToolKind::MeasureAngle) => {
            icon_bar(framebuffer, x + 2, y + 10, 11, 2, color);
            icon_bar(framebuffer, x + 2, y + 3, 2, 7, color);
            icon_bar(framebuffer, x + 4, y + 8, 2, 2, color);
            icon_bar(framebuffer, x + 6, y + 6, 2, 2, color);
            icon_bar(framebuffer, x + 8, y + 5, 2, 2, color);
            icon_bar(framebuffer, x + 10, y + 4, 2, 2, color);
        }
        WindowAction::SelectTool(ToolKind::Crosshair) | WindowAction::ToggleCrosshair => {
            icon_bar(framebuffer, x + 6, y + 1, 2, 12, color);
            icon_bar(framebuffer, x + 1, y + 6, 12, 2, color);
            icon_bar(framebuffer, x + 4, y + 4, 6, 6, color);
        }
        WindowAction::ToggleOverlay => {
            icon_bar(framebuffer, x + 1, y + 1, 5, 2, color);
            icon_bar(framebuffer, x + 1, y + 1, 2, 5, color);
            icon_bar(framebuffer, x + 10, y + 1, 5, 2, color);
            icon_bar(framebuffer, x + 13, y + 1, 2, 5, color);
            icon_bar(framebuffer, x + 1, y + 11, 5, 2, color);
            icon_bar(framebuffer, x + 1, y + 8, 2, 5, color);
            icon_bar(framebuffer, x + 10, y + 11, 5, 2, color);
            icon_bar(framebuffer, x + 13, y + 8, 2, 5, color);
        }
        WindowAction::ToggleAnonymizedOverlay => {
            icon_bar(framebuffer, x + 1, y + 1, 5, 2, color);
            icon_bar(framebuffer, x + 1, y + 1, 2, 5, color);
            icon_bar(framebuffer, x + 10, y + 1, 5, 2, color);
            icon_bar(framebuffer, x + 13, y + 1, 2, 5, color);
            icon_bar(framebuffer, x + 1, y + 11, 5, 2, color);
            icon_bar(framebuffer, x + 1, y + 8, 2, 5, color);
            icon_bar(framebuffer, x + 10, y + 11, 5, 2, color);
            icon_bar(framebuffer, x + 13, y + 8, 2, 5, color);
            icon_bar(framebuffer, x + 5, y + 5, 5, 5, color);
        }
        WindowAction::ToggleCine => {
            if cine_enabled {
                icon_bar(framebuffer, x + 3, y + 2, 3, 10, color);
                icon_bar(framebuffer, x + 9, y + 2, 3, 10, color);
            } else {
                for (row, width) in [(0, 3), (2, 6), (4, 9), (6, 6), (8, 3)] {
                    icon_bar(framebuffer, x + 3, y + 2 + row, width, 2, color);
                }
            }
        }
        WindowAction::OpenMenu(super::super::Menu::GridPicker) => {
            icon_bar(framebuffer, x + 1, y + 1, 5, 12, color);
            icon_bar(framebuffer, x + 8, y + 1, 5, 12, color);
            icon_bar(framebuffer, x + 6, y + 1, 1, 12, color);
        }
        _ => {}
    }
}

fn icon_bar(framebuffer: &mut Framebuffer, x: i32, y: i32, width: i32, height: i32, color: Color) {
    fill_rect(
        framebuffer,
        Rect::new(x, y, width, height),
        CornerRadius::SQUARE,
        color,
    );
}
