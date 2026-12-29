//! The same row data supplies both hit testing and checked presentation.
use super::{Action, Menu, SnapApp, WindowAction};
use crate::app::overlays::fusion::{Adjustment, Opacity, WindowChange};
use crate::presentation::native_session::fusion::Order;
use crate::render::NamedColorMap;
use anyhow::{Context, Result};

type Item = (&'static str, WindowAction);
const fn adjust(setting: Adjustment) -> WindowAction {
    WindowAction::Overlay(Action::Adjust(setting))
}

const ORDERS: [Item; 2] = [
    ("P2 over P1", WindowAction::Fuse(Order::SecondOverFirst)),
    ("P1 over P2", WindowAction::Fuse(Order::FirstOverSecond)),
];
const PICK: Item = ("Open series...  F4", WindowAction::OpenSeriesPicker);
const START: &[Item] = &[ORDERS[0], ORDERS[1], PICK];
const ITEMS: &[Item] = &[
    ORDERS[0],
    ORDERS[1],
    ("Opacity 0%", adjust(Adjustment::Weight(Opacity::Primary))),
    ("Opacity 25%", adjust(Adjustment::Weight(Opacity::Quarter))),
    ("Opacity 50%", adjust(Adjustment::Weight(Opacity::Half))),
    (
        "Opacity 75%",
        adjust(Adjustment::Weight(Opacity::ThreeQuarters)),
    ),
    (
        "Opacity 100%",
        adjust(Adjustment::Weight(Opacity::Secondary)),
    ),
    (
        "Secondary colors...",
        WindowAction::OpenMenu(Menu::FusionPalette),
    ),
    ("Threshold off", adjust(Adjustment::Minimum(0))),
    ("Display code >= 64", adjust(Adjustment::Minimum(64))),
    ("Display code >= 128", adjust(Adjustment::Minimum(128))),
    ("Display code >= 192", adjust(Adjustment::Minimum(192))),
    (
        "Halve width",
        adjust(Adjustment::Window(WindowChange::Narrow)),
    ),
    (
        "Double width",
        adjust(Adjustment::Window(WindowChange::Widen)),
    ),
    (
        "Lower level",
        adjust(Adjustment::Window(WindowChange::Lower)),
    ),
    (
        "Raise level",
        adjust(Adjustment::Window(WindowChange::Raise)),
    ),
    ("Use secondary file VOI", adjust(Adjustment::FollowFile)),
    (
        "Cycle opacity  F",
        WindowAction::Overlay(Action::FusionOpacity),
    ),
    PICK,
];

pub(super) fn items(app: &SnapApp) -> &'static [Item] {
    if app.overlays.has_fusion() {
        ITEMS
    } else {
        START
    }
}

pub(super) fn item(
    menu: Menu,
    app: &SnapApp,
    index: usize,
) -> Result<(&'static str, WindowAction, bool)> {
    let (label, action) = if menu == Menu::FusionPalette {
        let &map = NamedColorMap::ALL
            .get(index)
            .context("Invalid fusion palette")?;
        (map.label(), adjust(Adjustment::Palette(map)))
    } else {
        *items(app).get(index).context("Invalid fusion row")?
    };
    let selected = match action {
        WindowAction::Overlay(Action::Adjust(setting)) => {
            app.overlays.selected_fusion_setting(setting)
        }
        _ => false,
    };
    Ok((label, action, selected))
}
