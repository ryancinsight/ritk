use super::super::super::layout::{PanelGrid, WorkspaceLayout, MAX_GRID_COLUMNS, MAX_GRID_ROWS};
use super::super::{Menu, WindowAction};
use super::construction_menus::{menu_item, menu_item_count, menu_tab_geometry, MENU_TABS};
use super::{
    ChromeControl, ChromeGeometry, ChromeLayout, ControlKind, ToolbarSeparator, CONTROL_CAPACITY,
};
use crate::app::SnapApp;
use crate::tools::kind::ToolKind;
use anyhow::{anyhow, Result};
use arrayvec::ArrayVec;
use metis_platform::Rect;
mod label_list;
const MENU_ROW_HEIGHT: u32 = 28;
const CONTROL_GAP: u32 = 6;
const GRID_CELL_WIDTH: u32 = 50;
const GRID_CELL_HEIGHT: u32 = 34;
const GRID_CELL_GAP: u32 = 4;
const GRID_POPUP_PADDING: u32 = 8;
const GRID_POPUP_HEADER_HEIGHT: u32 = 38;
const GRID_POPUP_WIDTH: u32 = GRID_POPUP_PADDING * 2
    + MAX_GRID_COLUMNS * GRID_CELL_WIDTH
    + (MAX_GRID_COLUMNS - 1) * GRID_CELL_GAP;
const GRID_POPUP_HEIGHT: u32 = GRID_POPUP_PADDING * 2
    + GRID_POPUP_HEADER_HEIGHT
    + MAX_GRID_ROWS * GRID_CELL_HEIGHT
    + (MAX_GRID_ROWS - 1) * GRID_CELL_GAP;

const TOOLBAR_ITEMS: [(&str, u32, WindowAction, &str); 13] = [
    ("Open Study...", 114, WindowAction::OpenStudy, "Study"),
    (
        "Open multiple series",
        180,
        WindowAction::OpenSeriesPicker,
        "Study",
    ),
    (
        "Link slices",
        124,
        WindowAction::TogglePositionSync,
        "Study",
    ),
    ("Align here", 116, WindowAction::AlignCurrentSlices, "Study"),
    (
        "W/L",
        58,
        WindowAction::SelectTool(ToolKind::WindowLevel),
        "Navigate",
    ),
    (
        "Pan",
        58,
        WindowAction::SelectTool(ToolKind::Pan),
        "Navigate",
    ),
    (
        "Zoom",
        64,
        WindowAction::SelectTool(ToolKind::Zoom),
        "Navigate",
    ),
    (
        "Length",
        76,
        WindowAction::SelectTool(ToolKind::MeasureLength),
        "Measure",
    ),
    (
        "Angle",
        64,
        WindowAction::SelectTool(ToolKind::MeasureAngle),
        "Measure",
    ),
    (
        "Crosshair",
        90,
        WindowAction::SelectTool(ToolKind::Crosshair),
        "Display",
    ),
    ("Cine", 60, WindowAction::ToggleCine, "Display"),
    (
        "Split screen",
        116,
        WindowAction::OpenMenu(Menu::GridPicker),
        "Layout",
    ),
    (
        "Series bar",
        104,
        WindowAction::ToggleSeriesPreview,
        "Layout",
    ),
];

impl ChromeLayout {
    pub(in crate::presentation::native_session::window_controls) fn new(
        width: u32,
        height: u32,
        open_menu: Option<Menu>,
        app: &SnapApp,
        show_series_preview: bool,
        workspace_layout: WorkspaceLayout,
    ) -> Result<Self> {
        let geometry = ChromeGeometry::new(width, height, show_series_preview)?;
        let mut controls = ArrayVec::new();
        let mut separators = ArrayVec::new();
        let mut tab_x = 8_u32;
        for (menu, label, requested_width) in MENU_TABS.iter().copied() {
            if matches!(menu, Menu::Labels(_)) && app.loaded.is_none() {
                continue;
            }
            let menu = match (menu, open_menu) {
                (Menu::Labels(_), Some(current @ Menu::Labels(_))) => current,
                _ => menu,
            };
            let tab_width = requested_width.min(width.saturating_sub(tab_x));
            if tab_width > 0 && geometry.menu_height > 0 {
                push_control(
                    &mut controls,
                    ChromeControl {
                        rect: make_rect(tab_x, 0, tab_width, geometry.menu_height)?,
                        label,
                        action: WindowAction::OpenMenu(menu),
                        kind: ControlKind::MenuTab,
                        active: open_menu.map(Menu::tab) == Some(menu),
                    },
                )?;
            }
            tab_x = tab_x.saturating_add(requested_width);
        }

        let mut control_x = 12_u32;
        let button_height = geometry.toolbar_height.saturating_sub(12).min(36);
        let button_y = geometry
            .menu_height
            .saturating_add(geometry.toolbar_height.saturating_sub(button_height) / 2);
        let mut previous_group = None;
        for (label, requested_width, action, group) in TOOLBAR_ITEMS {
            if !workspace_layout.is_grid()
                && matches!(
                    action,
                    WindowAction::TogglePositionSync | WindowAction::AlignCurrentSlices
                )
            {
                continue;
            }
            let (label, requested_width) =
                if workspace_layout.is_grid() && action == WindowAction::OpenSeriesPicker {
                    ("Compare...", 112)
                } else {
                    (label, requested_width)
                };
            let label = if workspace_layout.is_grid()
                && action == WindowAction::SelectTool(ToolKind::Crosshair)
            {
                "3D cursor"
            } else {
                label
            };
            let control_width = requested_width.min(width.saturating_sub(control_x));
            if control_width == 0 || button_height == 0 {
                break;
            }
            if previous_group != Some(group) {
                if previous_group.is_some() {
                    separators
                        .try_push(ToolbarSeparator {
                            x: i32::try_from(control_x)
                                .map_err(|_| anyhow!("native toolbar group x exceeds i32"))?,
                        })
                        .map_err(|_| anyhow!("native toolbar group capacity exceeded"))?;
                }
                previous_group = Some(group);
            }
            let active = match action {
                WindowAction::SelectTool(tool) => app.active_tool == tool,
                WindowAction::ToggleCine => app.cine.enabled,
                WindowAction::ToggleSeriesPreview => show_series_preview,
                WindowAction::OpenMenu(Menu::GridPicker) => {
                    workspace_layout.is_grid() || open_menu == Some(Menu::GridPicker)
                }
                _ => false,
            };
            push_control(
                &mut controls,
                ChromeControl {
                    rect: make_rect(control_x, button_y, control_width, button_height)?,
                    label,
                    action,
                    kind: ControlKind::Toolbar,
                    active,
                },
            )?;
            control_x = control_x
                .saturating_add(requested_width)
                .saturating_add(CONTROL_GAP);
        }

        let mut grid_popup = None;
        if open_menu == Some(Menu::GridPicker) {
            let anchor = controls
                .iter()
                .find(|control| control.action == WindowAction::OpenMenu(Menu::GridPicker))
                .map(|control| control.rect)
                .or_else(|| {
                    controls
                        .iter()
                        .find(|control| control.action == WindowAction::OpenMenu(Menu::Window))
                        .map(|control| control.rect)
                });
            if let Some(popup) = grid_popup_bounds(width, height, &geometry, anchor)? {
                grid_popup = Some(popup);
                let (selected_columns, selected_rows) = workspace_layout
                    .grid()
                    .map_or((0, 0), PanelGrid::dimensions);
                for row in 1..=MAX_GRID_ROWS {
                    for column in 1..=MAX_GRID_COLUMNS {
                        let grid = PanelGrid::new(column, row).ok_or_else(|| {
                            anyhow!("panel grid picker generated an invalid grid")
                        })?;
                        let label = grid.menu_label().ok_or_else(|| {
                            anyhow!("panel grid picker label is outside its range")
                        })?;
                        let cell_x = GRID_POPUP_PADDING
                            .checked_add(
                                (column - 1).saturating_mul(GRID_CELL_WIDTH + GRID_CELL_GAP),
                            )
                            .and_then(|offset| offset.checked_add(u32::try_from(popup.x).ok()?))
                            .ok_or_else(|| anyhow!("panel grid picker x overflows"))?;
                        let cell_y = u32::try_from(popup.y)
                            .map_err(|_| anyhow!("panel grid picker y is negative"))?
                            .checked_add(GRID_POPUP_PADDING)
                            .and_then(|value| value.checked_add(GRID_POPUP_HEADER_HEIGHT))
                            .and_then(|value| {
                                value.checked_add(
                                    (row - 1).saturating_mul(GRID_CELL_HEIGHT + GRID_CELL_GAP),
                                )
                            })
                            .ok_or_else(|| anyhow!("panel grid picker y overflows"))?;
                        push_control(
                            &mut controls,
                            ChromeControl {
                                rect: make_rect(cell_x, cell_y, GRID_CELL_WIDTH, GRID_CELL_HEIGHT)?,
                                label,
                                action: WindowAction::SetLayout(WorkspaceLayout::Panels(grid)),
                                kind: ControlKind::Grid,
                                active: workspace_layout.is_grid()
                                    && column <= selected_columns
                                    && row <= selected_rows,
                            },
                        )?;
                    }
                }
            }
        } else if let Some(Menu::Labels(page)) = open_menu {
            label_list::populate(&mut controls, app, page, width, &geometry)?;
        } else if let Some(menu) = open_menu {
            let popup_width = 210_u32.min(width);
            let menu_x = menu_tab_geometry(menu).min(width.saturating_sub(popup_width));
            let count = menu_item_count(menu, app, workspace_layout);
            let available_height = height.saturating_sub(geometry.menu_height);
            let count_u32 =
                u32::try_from(count).map_err(|_| anyhow!("native menu item count exceeds u32"))?;
            let row_height = if count == 0 {
                0
            } else {
                MENU_ROW_HEIGHT.min(available_height / count_u32)
            };
            if popup_width > 0 && row_height > 0 {
                for index in 0..count {
                    let index_u32 =
                        u32::try_from(index).map_err(|_| anyhow!("native menu row exceeds u32"))?;
                    let row_y = geometry
                        .menu_height
                        .checked_add(index_u32.saturating_mul(row_height))
                        .ok_or_else(|| anyhow!("native menu row y overflows"))?;
                    let (label, action, active) = menu_item(menu, index, app, workspace_layout)?;
                    push_control(
                        &mut controls,
                        ChromeControl {
                            rect: make_rect(menu_x, row_y, popup_width, row_height)?,
                            label,
                            action,
                            kind: ControlKind::MenuItem,
                            active,
                        },
                    )?;
                }
            }
        }
        Ok(Self {
            geometry,
            controls,
            separators,
            grid_popup,
            #[cfg(not(target_arch = "wasm32"))]
            progress: None,
        })
    }
}

fn grid_popup_bounds(
    width: u32,
    height: u32,
    geometry: &ChromeGeometry,
    anchor: Option<Rect>,
) -> Result<Option<Rect>> {
    if width < GRID_POPUP_WIDTH || height < GRID_POPUP_HEIGHT {
        return Ok(None);
    }
    let center = anchor.map_or(Ok(width / 2), |anchor| {
        let anchor_x = u32::try_from(anchor.x)
            .map_err(|_| anyhow!("panel grid picker anchor x is negative"))?;
        let anchor_width = u32::try_from(anchor.width)
            .map_err(|_| anyhow!("panel grid picker anchor width is negative"))?;
        anchor_x
            .checked_add(anchor_width / 2)
            .ok_or_else(|| anyhow!("panel grid picker anchor center overflows"))
    })?;
    let x = center
        .saturating_sub(GRID_POPUP_WIDTH / 2)
        .min(width.saturating_sub(GRID_POPUP_WIDTH));
    let y = geometry
        .menu_height
        .checked_add(geometry.toolbar_height)
        .ok_or_else(|| anyhow!("panel grid picker y overflows"))?
        .min(height.saturating_sub(GRID_POPUP_HEIGHT));
    Ok(Some(make_rect(x, y, GRID_POPUP_WIDTH, GRID_POPUP_HEIGHT)?))
}

fn push_control(
    controls: &mut ArrayVec<ChromeControl, CONTROL_CAPACITY>,
    control: ChromeControl,
) -> Result<()> {
    controls
        .try_push(control)
        .map_err(|_| anyhow!("native control capacity exceeded"))
}

fn make_rect(x: u32, y: u32, width: u32, height: u32) -> Result<Rect> {
    Ok(Rect::new(
        i32::try_from(x).map_err(|_| anyhow!("native control x exceeds i32"))?,
        i32::try_from(y).map_err(|_| anyhow!("native control y exceeds i32"))?,
        i32::try_from(width).map_err(|_| anyhow!("native control width exceeds i32"))?,
        i32::try_from(height).map_err(|_| anyhow!("native control height exceeds i32"))?,
    ))
}
