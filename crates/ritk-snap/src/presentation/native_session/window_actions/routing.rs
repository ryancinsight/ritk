//! Resolve focus and display links before dispatching a menu action.
use super::{NativeViewerError, NativeViewerSession, WindowAction};
impl NativeViewerSession {
    /// Zoom multiplier that undoes the panel's fit scale (1:1 pixels).
    pub(in crate::presentation::native_session) fn one_to_one_zoom(
        &self,
        panel: usize,
    ) -> Option<f32> {
        let index = if self.workspace_layout.is_grid() {
            panel
        } else {
            self.viewports
                .iter()
                .position(|v| v.axis() == self.app.axis)?
        };
        let viewport = self.viewports.get(index)?;
        let view = if self.workspace_layout.is_grid() && index > 0 {
            self.compare_panels.get(index - 1)?.rendered_view()
        } else {
            self.views.iter().find(|v| v.axis == viewport.axis())?
        };
        crate::ui::zoom::one_to_one_zoom(
            [viewport.panel_width, viewport.panel_height],
            [view.frame.width(), view.frame.height()],
            view.frame.display_spacing().values(),
        )
    }

    pub(in crate::presentation::native_session) fn apply_window_action(
        &mut self,
        action: WindowAction,
    ) -> std::result::Result<bool, NativeViewerError> {
        #[cfg(not(target_arch = "wasm32"))]
        if self.registered.is_some() {
            let allowed = match action {
                WindowAction::SelectTool(tool) | WindowAction::AssignPointerTool { tool, .. } => {
                    super::super::registered::navigation_tool(tool)
                }
                WindowAction::OpenMenu(_)
                | WindowAction::OpenStudy
                | WindowAction::OpenRegisteredWorkspace
                | WindowAction::Registered { .. }
                | WindowAction::Exit
                | WindowAction::CloseActivePanel
                | WindowAction::CloseAllPanels
                | WindowAction::ClosePanel { .. }
                | WindowAction::CancelInteraction
                | WindowAction::SelectSlice { .. }
                | WindowAction::SetPlane(_)
                | WindowAction::ToggleSeriesPreview
                | WindowAction::ToggleCrosshair
                | WindowAction::ToggleAnonymizedOverlay
                | WindowAction::ToggleOverlay
                | WindowAction::ToggleCine
                | WindowAction::ResetView
                | WindowAction::RestoreFileWindow
                | WindowAction::ApplyWindowPreset { .. }
                | WindowAction::SetColormap(_)
                | WindowAction::RotateCw
                | WindowAction::RotateCcw
                | WindowAction::RotateHalfTurn
                | WindowAction::FlipHorizontal
                | WindowAction::FlipVertical
                | WindowAction::ResetOrientation
                | WindowAction::ZoomFit
                | WindowAction::ZoomOneToOne
                | WindowAction::ApplyCustomPreset { .. }
                | WindowAction::SaveCustomPreset { .. } => true,
                _ => false,
            };
            if !allowed {
                self.app.status_message = "Unavailable in registered review; canonical labels and quantitative source tools are read-only.".into();
                return Ok(true);
            }
        }
        self.focus_menu_pane(action);
        let display_action = matches!(
            action,
            WindowAction::ZoomFit
                | WindowAction::ZoomOneToOne
                | WindowAction::ResetView
                | WindowAction::ApplyCustomPreset { .. }
                | WindowAction::ApplyWindowPreset { .. }
        );
        let before = display_action
            .then(|| super::super::display_link::DisplayState::read(self.active_app()));
        let result = self.execute_window_action(action)?;
        if let Some(before) = before {
            self.link_display(
                self.active_panel,
                before,
                super::super::display_link::DisplayState::read(self.active_app()),
            );
        }
        Ok(result)
    }
}
