//! Explicit two-UID desktop startup with a third patient-space fusion pane.

use super::{
    compare::ComparePanel,
    desktop,
    layout::{PanelGrid, WorkspaceLayout},
    startup, NativePresentationSelection, NativeViewerObservation, NativeViewerSession,
};
use crate::AppLaunchOptions;
use anyhow::{ensure, Context, Result};
use std::sync::Arc;

/// Open two selected DICOM series and an independently navigable 50% fusion.
///
/// Both original series remain available. Measurements and annotations in
/// the third pane refer to the primary image. No registration is estimated.
///
/// # Errors
/// Rejects missing or duplicate UIDs, unqualified geometry, incompatible
/// frames, unmatched planes, disjoint fields and host or capture failures.
pub fn run_native_fusion_viewer(options: AppLaunchOptions, comparison_uid: String) -> Result<()> {
    ensure!(
        options.metis_native,
        "fusion requires the Métis native host"
    );
    let primary = options
        .initial_series_uid
        .as_deref()
        .context("fusion requires a primary series UID")?;
    let observation = Arc::new(NativeViewerObservation::default());
    let mut session = startup::create_session(
        options.initial_path.as_deref(),
        Some(primary),
        options.capture.is_some(),
        NativePresentationSelection::Fixed(options.native_presentation_mode),
        options.capture_application,
        Some(&comparison_uid),
        Arc::clone(&observation),
    )?;
    session.open_fusion()?;
    session.refresh_frame()?;
    desktop::present_session(session, options.capture.as_deref(), &observation)?;
    Ok(())
}

impl NativeViewerSession {
    fn open_fusion(&mut self) -> Result<()> {
        let source = self.app.loaded.as_ref().context("missing primary volume")?;
        let [other] = &self.compare_panels[..] else {
            anyhow::bail!("fusion requires exactly two comparison panes")
        };
        ensure!(
            self.primary_series_index.is_some()
                && other.series_index.is_some()
                && self.primary_series_index != other.series_index,
            "fusion requires distinct series"
        );
        let mut pane = ComparePanel::empty()?;
        pane.replace_volume(
            source.clone(),
            None,
            "Fusion 50%. Measurements use the primary image.".into(),
        )?;
        pane.app.axis = self.app.axis;
        pane.app
            .set_displayed_plane(self.app.axis, self.app.displayed_plane(self.app.axis));
        pane.app.attach_comparison(&other.app)?;
        let grid = PanelGrid::new(3, 1).context("three-panel grid unavailable")?;
        ensure!(
            self.set_workspace_layout(WorkspaceLayout::Panels(grid))?,
            "cannot expand fusion layout"
        );
        self.compare_panels[1] = pane;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
