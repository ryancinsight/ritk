//! Each order is explicit. Neither changes the original source panels.
use super::{Action, SnapApp, WindowAction};
use crate::presentation::native_session::fusion::Order;
use anyhow::{Context, Result};

type Item = (&'static str, WindowAction);
const ITEMS: &[Item] = &[
    ("P2 over P1", WindowAction::Fuse(Order::SecondOverFirst)),
    ("P1 over P2", WindowAction::Fuse(Order::FirstOverSecond)),
    (
        "Cycle opacity  F",
        WindowAction::Overlay(Action::FusionOpacity),
    ),
];

pub(super) fn items(app: &SnapApp) -> &'static [Item] {
    if app.overlays.has_fusion() {
        ITEMS
    } else {
        &ITEMS[..2]
    }
}

pub(super) fn item(app: &SnapApp, index: usize) -> Result<(&'static str, WindowAction, bool)> {
    let &(label, action) = items(app).get(index).context("Invalid fusion row")?;
    Ok((label, action, false))
}
