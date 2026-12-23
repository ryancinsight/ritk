//! Apply a user-selected slice to eligible visible comparison panels.
use super::NativeViewerSession;
use crate::app::SnapApp;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PositionSync {
    Automatic,
    Manual,
    Off,
}

impl PositionSync {
    pub(super) fn matching_plane(self, source: &SnapApp, target: &SnapApp) -> Option<usize> {
        let s = source.patient_stacks[source.axis].as_ref()?;
        let t = target.patient_stacks[target.axis].as_ref()?;
        let index = source.displayed_plane(source.axis);
        match self {
            Self::Automatic => s.corresponding_slice(index, t),
            Self::Manual => s.anchored_slice(index, t),
            Self::Off => None,
        }
    }
}

impl NativeViewerSession {
    pub(super) fn toggle_position_sync(&mut self) {
        self.window_chrome.position_sync = match self.window_chrome.position_sync {
            PositionSync::Off => PositionSync::Automatic,
            PositionSync::Automatic | PositionSync::Manual => PositionSync::Off,
        };
        self.synchronize_position(self.active_panel);
        self.active_app_mut().status_message =
            if self.window_chrome.position_sync == PositionSync::Off {
                "Patient-position synchronization disabled"
            } else {
                "Automatic patient-position synchronization enabled"
            }
            .into();
    }

    pub(super) fn align_current_slices(&mut self) {
        let count = self.workspace_layout.grid().map_or(0, |g| g.panel_count());
        let source = self.active_app().patient_stacks[self.active_app().axis].as_ref();
        let eligible = std::iter::once(&self.app)
            .chain(self.compare_panels.iter().map(|p| &p.app))
            .take(count)
            .enumerate()
            .any(|(i, app)| {
                i != self.active_panel
                    && source
                        .zip(app.patient_stacks[app.axis].as_ref())
                        .is_some_and(|(s, t)| s.can_anchor(t))
            });
        if !eligible {
            self.active_app_mut().status_message =
                "Manual alignment needs two positioned stacks within 30 degrees".into();
            return;
        }
        for (i, app) in std::iter::once(&mut self.app)
            .chain(self.compare_panels.iter_mut().map(|p| &mut p.app))
            .enumerate()
        {
            let index = app.displayed_plane(app.axis);
            for stack in app.patient_stacks.iter_mut().flatten() {
                stack.anchor = None;
            }
            if let Some(stack) = &mut app.patient_stacks[app.axis] {
                stack.anchor = (i < count).then_some(index);
            }
        }
        self.window_chrome.position_sync = PositionSync::Manual;
        self.active_app_mut().status_message = "Manual alignment set at the selected slices".into();
    }

    pub(super) fn synchronize_position(&mut self, source: usize) {
        self.synchronize_targets(source, |_| true);
    }

    pub(super) fn synchronize_targets(&mut self, source: usize, include: impl Fn(usize) -> bool) {
        if self.window_chrome.position_sync == PositionSync::Off {
            return;
        }
        let mode = self.window_chrome.position_sync;
        self.for_each_comparison(source, |panel, source, target| {
            if !include(panel) {
                return;
            }
            if let Some(next) = mode.matching_plane(source, target) {
                target.set_displayed_plane(target.axis, next);
            }
        });
    }

    pub(super) fn for_each_comparison(
        &mut self,
        source: usize,
        mut visit: impl FnMut(usize, &SnapApp, &mut SnapApp),
    ) {
        let Some(grid) = self.workspace_layout.grid() else {
            return;
        };
        let count = grid.panel_count();
        let mut apps = std::iter::once(&mut self.app)
            .chain(self.compare_panels.iter_mut().map(|p| &mut p.app))
            .take(count)
            .enumerate()
            .collect::<arrayvec::ArrayVec<_, { super::layout::MAX_GRID_PANELS }>>();
        let Some((source, before, after)) = apps
            .split_at_mut_checked(source)
            .and_then(|(before, tail)| tail.split_first_mut().map(|(s, after)| (s, before, after)))
        else {
            return;
        };
        for (index, target) in before.iter_mut().chain(after) {
            visit(*index, source.1, target);
        }
    }
}
