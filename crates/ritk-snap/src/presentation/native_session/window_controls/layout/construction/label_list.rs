//! A page holds at most twelve foreground rows, each with two hit regions.
//! With the add and paging controls this uses at most 27 of the 64 slots,
//! leaving space for all seven tabs and eleven toolbar buttons.
use super::*;
use crate::presentation::native_session::labels::LabelAction;
use ritk_annotation::{LabelId, Visibility};

const PAGE: u32 = 12;
const WIDTH: u32 = 300;
const TOGGLE: u32 = 72;

pub(super) fn populate(
    controls: &mut ArrayVec<ChromeControl, CONTROL_CAPACITY>,
    app: &SnapApp,
    page: usize,
    width: u32,
    geometry: &ChromeGeometry,
) -> Result<()> {
    let w = WIDTH.min(width);
    let left = menu_tab_geometry(Menu::Labels(0)).min(width - w);
    let space = u32::try_from(geometry.status_bar.y)?.saturating_sub(geometry.menu_height);
    let rows = (space / MENU_ROW_HEIGHT).clamp(3, PAGE + 2);
    let h = MENU_ROW_HEIGHT.min(space / rows);
    if app.loaded.is_none() || h < 16 || w <= TOGGLE {
        return Ok(());
    }
    let mut push = |row: u32, x, width, label, action, active| {
        push_control(
            controls,
            ChromeControl {
                rect: make_rect(left + x, geometry.menu_height + row * h, width, h)?,
                label,
                action,
                active,
                kind: ControlKind::MenuItem,
            },
        )
    };
    push(
        0,
        0,
        w,
        "Add label",
        WindowAction::Labels(LabelAction::Add),
        false,
    )?;
    let Some(editor) = &app.label_editor else {
        return Ok(());
    };
    let entries = editor.current_map().table.entries();
    let size = usize::try_from(rows - 2)?;
    let foreground = |offset| {
        entries
            .iter()
            .filter(|entry| entry.id != LabelId::BACKGROUND)
            .skip(offset)
            .peekable()
    };
    // A keyboard undo or a resize can remove the current page.
    let mut items = foreground(page.saturating_mul(size));
    let page = if items.peek().is_none() {
        items = foreground(0);
        0
    } else {
        page
    };
    let mut footer = 1;
    for row in 1..=rows - 2 {
        let Some(entry) = items.next() else { break };
        footer = row + 1;
        let id = entry.id;
        push(
            row,
            0,
            w - TOGGLE,
            "",
            WindowAction::Labels(LabelAction::Select(id)),
            id == editor.active_label_id(),
        )?;
        let (caption, target) = match entry.visible {
            Visibility::Hidden => ("Show", Visibility::Visible),
            Visibility::Visible => ("Hide", Visibility::Hidden),
        };
        push(
            row,
            w - TOGGLE,
            TOGGLE,
            caption,
            WindowAction::Labels(LabelAction::SetVisibility(id, target)),
            false,
        )?;
    }
    let more = items.peek().is_some();
    if page > 0 {
        push(
            footer,
            0,
            if more { w / 2 } else { w },
            "Previous labels",
            WindowAction::OpenMenu(Menu::Labels(page - 1)),
            false,
        )?;
    }
    if more {
        let x = if page > 0 { w / 2 } else { 0 };
        push(
            footer,
            x,
            w - x,
            "Next labels",
            WindowAction::OpenMenu(Menu::Labels(page + 1)),
            false,
        )?;
    }
    Ok(())
}
