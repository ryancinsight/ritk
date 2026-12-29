//! Asynchronous multi-series loading for the native session.
//!
//! After catalog discovery, volume decoding runs on Moirai
//! blocking workers. Each panel owns its decode through its own [`SnapApp`]
//! load slot, so panels publish independently as their workers finish: images
//! already read can be browsed while the remaining series still decode.
//! [`NativeViewerSession::pump_series_loads`] polls every panel once per
//! frame and maintains the loading progress line; cancellation drops every
//! in-flight task through the existing generation guard, so a late worker
//! can never replace newer state.

use super::compare::{ComparePanel, ComparisonPanels};
use super::frame::empty_orthogonal_views;
use super::layout::{PanelGrid, WorkspaceLayout, MAX_COMPARISON_PANELS, MAX_GRID_PANELS};
use super::projection::ProjectionRenderScratch;
use super::session::NativeViewerSession;
use crate::app::volume_input::VolumeInput;
use crate::app::SnapApp;
use crate::render::FrameRenderScratch;
use anyhow::{anyhow, Result};
use arrayvec::ArrayVec;
use std::sync::Arc;

impl NativeViewerSession {
    /// Open every selected series without blocking the UI thread.
    ///
    /// Panels and the grid layout are built immediately; each panel's volume
    /// decodes on a worker and publishes through the per-frame pump. Panels
    /// whose catalog entry is missing still fail fast here, before any panel
    /// is replaced.
    pub(super) fn open_selected_series(&mut self, selected: &[usize]) -> Result<bool> {
        if selected.is_empty() {
            return Ok(false);
        }
        if selected.len() > MAX_GRID_PANELS {
            return Err(anyhow!(
                "selected {} series but the viewer supports at most {MAX_GRID_PANELS} panels",
                selected.len()
            ));
        }
        let browser = self
            .series_browser
            .as_ref()
            .ok_or_else(|| anyhow!("opening multiple series requires a study catalog"))?;
        let mut seen = ArrayVec::<usize, MAX_GRID_PANELS>::new();
        let mut acquisitions = Vec::new();
        acquisitions
            .try_reserve_exact(selected.len())
            .map_err(|_| anyhow!("selected series allocation failed"))?;
        for index in selected.iter().copied() {
            if seen.contains(&index) {
                return Err(anyhow!("series selection contains duplicate index {index}"));
            }
            seen.try_push(index)
                .map_err(|_| anyhow!("series selection exceeds panel capacity"))?;
            let choice = browser
                .choice(index)
                .ok_or_else(|| anyhow!("selected series index {index} is outside the catalog"))?;
            acquisitions.push(Arc::clone(&choice.acquisition));
        }

        // Catalog matching below can retain only indexed source panes.
        // Check every owner, including hidden slots and a maximized fusion,
        // before moving any app or dispatching a decode.
        std::iter::once(&self.app)
            .chain(self.compare_panels.iter().map(|panel| &panel.app))
            .try_for_each(super::series::ensure_series_replacement)?;

        // Complete fallible layout work before moving any live reader.
        let views = empty_orthogonal_views()?;
        let mut compare_panels = ComparisonPanels::default();
        for &index in &selected[1..] {
            let mut panel = ComparePanel::empty()?;
            panel.series_index = Some(index);
            compare_panels.try_push(panel)?;
        }
        let layout = if selected.len() == 1 {
            WorkspaceLayout::Orthogonal
        } else {
            let grid = PanelGrid::containing_panel(selected.len().saturating_sub(1))
                .ok_or_else(|| anyhow!("selected series exceed the supported panel range"))?;
            while compare_panels.len() < grid.panel_count().saturating_sub(1) {
                compare_panels
                    .try_push(ComparePanel::empty()?)
                    .map_err(|_| anyhow!("selected series exceed comparison panel capacity"))?;
            }
            WorkspaceLayout::Panels(grid)
        };

        self.end_held_gestures();
        self.registration = None;
        let mut primary = SnapApp::default();
        let mut retained = None;
        let destinations =
            std::iter::once(&mut primary).chain(compare_panels.iter_mut().map(|p| &mut p.app));
        for (slot, ((&index, acquisition), destination)) in selected
            .iter()
            .zip(acquisitions)
            .zip(destinations)
            .enumerate()
        {
            // Indices are stable for the lifetime of this append-only catalog.
            // Membership matters here: a UID can include independent scouts.
            let live = std::iter::once((self.primary_series_index, &mut self.app))
                .chain(
                    self.compare_panels
                        .iter_mut()
                        .map(|p| (p.series_index, &mut p.app)),
                )
                .enumerate()
                .filter(|(_, (card, app))| *card == Some(index) && app.loaded.is_some())
                .min_by_key(|(panel, _)| *panel != self.active_panel);
            if let Some((panel, (_, app))) = live {
                std::mem::swap(destination, app);
                for stack in destination.patient_stacks.iter_mut().flatten() {
                    stack.anchor = None;
                }
                if panel == self.active_panel || retained.is_none() {
                    retained = Some(slot);
                }
            } else {
                destination.pending_load = Some(VolumeInput::Series(acquisition));
                destination.process_pending_loads();
            }
        }
        self.cancel_series_loads();
        self.reset_comparison();
        self.app = primary;
        self.views = views;
        self.render_scratch = std::array::from_fn(|_| FrameRenderScratch::default());
        self.projection_scratch = ProjectionRenderScratch::default();
        self.projection = None;
        self.compare_panels = compare_panels;
        self.workspace_layout = layout;
        self.active_panel = retained.unwrap_or(0);
        self.primary_series_index = Some(selected[0]);
        self.series_browser
            .as_mut()
            .expect("validated catalog")
            .set_active(selected[self.active_panel]);
        self.series_load_total = selected.len();
        self.series_load_reported = (usize::MAX, usize::MAX);
        self.synchronize_position(self.active_panel);
        self.report_series_loads();
        Ok(true)
    }

    /// Poll every pane, even when another pane has already changed.
    pub(super) fn poll_histograms(&mut self) -> bool {
        let mut changed = self.app.poll_histogram();
        for panel in &mut self.compare_panels {
            changed |= panel.app.poll_histogram();
        }
        changed
    }

    /// A completed panel must wake an otherwise idle viewer as well.
    pub(super) fn series_ready(&self) -> bool {
        std::iter::once(&self.app)
            .chain(self.compare_panels.iter().map(|panel| &panel.app))
            .any(|app| {
                app.load_tasks
                    .iter()
                    .flatten()
                    .any(|task| task.handle.is_finished())
            })
    }

    /// Poll every panel's decode task and maintain the progress line.
    ///
    /// Publication itself happens inside each panel's generation-guarded
    /// task join; this only drives polling, per-panel series messages, and
    /// the aggregate progress state. Panels publish independently, so a
    /// session with a finished first series and pending later series is a
    /// normal observable state, not a transient.
    pub(super) fn pump_series_loads(&mut self) {
        self.publish_series(SnapApp::poll_load_tasks);
    }

    fn publish_series(&mut self, poll: impl Fn(&mut SnapApp)) {
        let primary_was_loaded = self.app.loaded.is_some();
        let mut panels_were_loaded = ArrayVec::<bool, MAX_COMPARISON_PANELS>::new();
        for panel in &self.compare_panels {
            panels_were_loaded
                .try_push(panel.app.loaded.is_some())
                .expect("panel count is bounded by panel capacity");
        }
        poll(&mut self.app);
        for panel in &mut self.compare_panels {
            poll(&mut panel.app);
        }
        if !primary_was_loaded
            && self.app.loaded.is_some()
            && let Some(message) = self.primary_series_message()
        {
            self.app.status_message = message;
        }
        for (index, was_loaded) in panels_were_loaded.iter().copied().enumerate() {
            if was_loaded {
                continue;
            }
            if let Some(message) = self.compare_series_message(index)
                && let Some(panel) = self.compare_panels.get_mut(index)
                && panel.app.loaded.is_some()
            {
                panel.app.status_message = message;
            }
        }
        if self.series_load_total != 0 {
            let existed = |i: usize| {
                if i == 0 {
                    primary_was_loaded
                } else {
                    panels_were_loaded[i - 1]
                }
            };
            let loaded = |i: usize| {
                if i == 0 {
                    self.app.loaded.is_some()
                } else {
                    self.compare_panels[i - 1].app.loaded.is_some()
                }
            };
            // A late publication cannot drive an already usable pane back to
            // the new volume's centre. Prefer the current reader, even in P2+.
            let visible = self.workspace_layout.grid().map_or(1, |g| g.panel_count());
            if (0..visible).any(|i| !existed(i) && loaded(i))
                && let Some(source) = (0..visible)
                    .filter(|&i| loaded(i))
                    .min_by_key(|&i| (!existed(i), i != self.active_panel))
            {
                self.synchronize_targets(source, |i| !existed(i));
            }
            self.report_series_loads();
        }
    }

    fn report_series_loads(&mut self) {
        let total = self.series_load_total;
        let done = self.series_load_done();
        let pending = self.app.primary_load_active()
            || self
                .compare_panels
                .iter()
                .any(|p| p.app.primary_load_active());
        if pending {
            if self.series_load_reported != (done, total)
                && (self.app.loaded.is_some() || self.app.primary_load_active())
            {
                self.series_load_reported = (done, total);
                self.app.status_message = format!("Loading series {done}/{total}\u{2026}");
            }
            return;
        }
        self.series_load_total = 0;
        self.series_load_reported = (usize::MAX, usize::MAX);
        // Release failed assignments so choosing that card again retries it.
        // Keep each worker's specific error, including the primary's.
        let mut failures = Vec::new();
        for (i, (card, app)) in std::iter::once((&mut self.primary_series_index, &self.app))
            .chain(
                self.compare_panels
                    .iter_mut()
                    .map(|p| (&mut p.series_index, &p.app)),
            )
            .enumerate()
        {
            if app.loaded.is_none() && card.take().is_some() {
                failures.push(format!("P{} failed. {}", i + 1, app.status_message));
            }
        }
        if !failures.is_empty() {
            self.app.status_message = format!("{done}/{total} loaded. {}", failures.join(" "));
        } else if let Some(message) = self.primary_series_message() {
            self.app.status_message = message;
        }
    }

    /// Cancel every in-flight series decode.
    ///
    /// Returns whether any load was active. Late workers are discarded by
    /// the bumped generations, so nothing publishes after this returns.
    pub(super) fn cancel_series_loads(&mut self) -> bool {
        let mut active = self.cancel_card() || self.app.primary_load_active();
        if self.app.primary_load_active() && self.app.loaded.is_none() {
            self.primary_series_index = None;
        }
        self.app.cancel_load_tasks();
        for panel in &mut self.compare_panels {
            if panel.app.primary_load_active() {
                active = true;
                if panel.app.loaded.is_none() {
                    panel.series_index = None;
                }
            }
            panel.app.cancel_load_tasks();
        }
        if active {
            self.series_load_total = 0;
            self.series_load_reported = (usize::MAX, usize::MAX);
            self.app.status_message = "Series loading cancelled.".to_owned();
        }
        active
    }

    /// Join every in-flight decode; test-only deterministic drain.
    ///
    /// Production code never blocks on workers: the per-frame pump observes
    /// partial progress instead. Tests use this to reach a chosen
    /// intermediate state deterministically, because publication only
    /// happens through an explicit poll or join.
    #[cfg(test)]
    pub(super) fn wait_for_series_loads(&mut self) {
        self.publish_series(SnapApp::wait_for_load_tasks);
    }

    /// Count panels whose volume has published.
    fn series_load_done(&self) -> usize {
        usize::from(self.app.loaded.is_some())
            + self
                .compare_panels
                .iter()
                .filter(|panel| panel.series_index.is_some() && panel.app.loaded.is_some())
                .count()
    }

    /// Series message for the primary panel, if the catalog still knows it.
    fn primary_series_message(&self) -> Option<String> {
        let browser = self.series_browser.as_ref()?;
        let index = self.primary_series_index?;
        let choice = browser.choice(index)?;
        Some(self.app.loaded.as_ref()?.load_status(format!(
            "Loaded {} series ({} images).",
            choice.modality, choice.image_count
        )))
    }

    /// Series message for one comparison panel, if it shows catalog content.
    fn compare_series_message(&self, panel: usize) -> Option<String> {
        let browser = self.series_browser.as_ref()?;
        let panel = self.compare_panels.get(panel)?;
        let index = panel.series_index?;
        let choice = browser.choice(index)?;
        Some(panel.app.loaded.as_ref()?.load_status(format!(
            "Loaded {} series ({} images).",
            choice.modality, choice.image_count
        )))
    }
}
