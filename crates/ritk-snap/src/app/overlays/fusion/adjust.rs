//! Display choices belong to the comparison. Windows use the secondary
//! modality's own unit. A threshold acts only on the resulting display code.
use super::{Fusion, NamedColorMap, Opacity, Overlays, SnapApp, WindowLevel};
use crate::render::grayscale::file_window_for_plane;
use anyhow::{ensure, Context, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Adjustment {
    Weight(Opacity),
    Palette(NamedColorMap),
    Minimum(u8),
    Window(WindowChange),
    FollowFile,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WindowChange {
    Narrow,
    Widen,
    Lower,
    Raise,
}

impl WindowChange {
    // Binary fractions preserve a change of modality scale. Reject overflow,
    // underflow to zero and shifts smaller than the representable spacing.
    fn apply(self, old: WindowLevel) -> Result<WindowLevel> {
        let mut next = old;
        match self {
            Self::Narrow => next.width *= 0.5,
            Self::Widen => next.width *= 2.,
            Self::Lower => next.center -= old.width * 0.25,
            Self::Raise => next.center += old.width * 0.25,
        }
        ensure!(
            next.center.is_finite()
                && next.width.is_finite()
                && next.width > 0.
                && (next.center != old.center || next.width != old.width),
            "Secondary window reached its representable limit"
        );
        Ok(next)
    }
}

impl Overlays {
    pub(crate) fn selected_fusion_setting(&self, setting: Adjustment) -> bool {
        self.fusion.as_ref().is_some_and(|fusion| match setting {
            Adjustment::Weight(weight) => fusion.opacity == weight,
            Adjustment::Palette(map) => fusion.colormap == map,
            Adjustment::Minimum(value) => fusion.minimum == value,
            Adjustment::Window(_) => false,
            Adjustment::FollowFile => fusion.manual.is_none(),
        })
    }
}

impl Fusion {
    pub(super) fn window_for_plane(&self, axis: usize, index: usize) -> WindowLevel {
        self.manual.unwrap_or_else(|| {
            file_window_for_plane(&self.secondary, axis, index)
                .map_or(self.window, |w| w.window_level())
        })
    }
}

impl SnapApp {
    pub(crate) fn adjust_fusion(&mut self, setting: Adjustment) -> Result<String> {
        let axis = self.axis;
        let slice = self.displayed_plane(axis);
        let primary = self.loaded.as_ref().context("Select a loaded comparison")?;
        let fusion = self
            .overlays
            .fusion
            .as_mut()
            .context("Select the fusion pane")?;
        match setting {
            Adjustment::Weight(weight) => fusion.opacity = weight,
            Adjustment::Palette(map) => fusion.colormap = map,
            Adjustment::Minimum(value) => fusion.minimum = value,
            Adjustment::Window(change) => {
                // Resolve the very same validated plane as paint and ROI.
                // Reject an unavailable slice before replacing the window.
                let index = fusion
                    .covered_plane(primary, axis, slice)?
                    .secondary_index();
                let window = change.apply(fusion.window_for_plane(axis, index))?;
                fusion.manual = Some(window);
            }
            Adjustment::FollowFile => fusion.manual = None,
        }
        let window = match fusion.manual {
            Some(w) => format!("W {} L {}", w.width, w.center),
            None => "File VOI".to_owned(),
        };
        Ok(format!(
            "{} • {} • Min {} • {window}",
            fusion.opacity.label(),
            fusion.colormap.label(),
            fusion.minimum
        ))
    }
}
