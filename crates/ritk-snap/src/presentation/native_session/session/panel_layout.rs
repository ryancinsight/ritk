//! Workspace layout transitions and bounded comparison-panel admission.

use super::super::compare::ComparePanel;
use super::super::layout::WorkspaceLayout;
use super::NativeViewerSession;
use anyhow::{anyhow, Result};

impl NativeViewerSession {
    pub(in crate::presentation::native_session) fn set_workspace_layout(
        &mut self,
        layout: WorkspaceLayout,
    ) -> Result<bool> {
        #[cfg(not(target_arch = "wasm32"))]
        if self.registered.is_some() && layout.is_grid() {
            self.app.status_message =
                "Registered subjects use the reference-grid orthogonal layout.".into();
            return Ok(false);
        }
        let restored = self.restore_maximized_panel()?;
        if self.workspace_layout == layout {
            return Ok(restored);
        }
        #[cfg(not(target_arch = "wasm32"))]
        self.cancel_card();
        let was_grid = self.workspace_layout.is_grid();
        if let Some(grid) = layout.grid() {
            if !was_grid {
                // The persistent MPR voxel crosshair ends when leaving its
                // layout. A cursor explicitly selected in a grid survives resizing.
                self.app.show_crosshair = false;
                if self.app.active_tool == crate::tools::kind::ToolKind::Crosshair {
                    self.app.select_tool(crate::tools::kind::ToolKind::Pan);
                }
            }
            let needed = grid.panel_count().saturating_sub(1);
            while self.compare_panels.len() < needed {
                self.compare_panels
                    .try_push(ComparePanel::empty()?)
                    .map_err(|_| anyhow!("native series layout exceeds its 20-panel limit"))?;
            }
            self.active_panel = if was_grid {
                self.active_panel.min(grid.panel_count().saturating_sub(1))
            } else {
                1.min(grid.panel_count().saturating_sub(1))
            };
        } else {
            self.active_panel = 0;
        }
        self.grid_cursor = Default::default();
        self.workspace_layout = layout;
        self.active_view = None;
        Ok(true)
    }
}
