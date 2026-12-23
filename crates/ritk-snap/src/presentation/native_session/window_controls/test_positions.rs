//! Native test positions use the same geometry and controls as rendering.
use super::{
    ChromeLayout, Menu, Result, SeriesBrowser, SnapApp, WindowAction, WindowChrome, WorkspaceLayout,
};
impl WindowChrome {
    pub(in crate::presentation::native_session) fn control_center(
        &self,
        width: u32,
        height: u32,
        app: &SnapApp,
        workspace_layout: WorkspaceLayout,
        open_menu: Option<Menu>,
        action: WindowAction,
    ) -> Result<Option<(i32, i32)>> {
        if !self.visible {
            return Ok(None);
        }
        Ok(ChromeLayout::new(
            width,
            height,
            open_menu,
            app,
            self.show_series_preview,
            workspace_layout,
        )?
        .action_center(action))
    }

    pub(in crate::presentation::native_session) fn series_card_center(
        &self,
        width: u32,
        height: u32,
        app: &SnapApp,
        workspace_layout: WorkspaceLayout,
        browser: &SeriesBrowser,
        index: usize,
    ) -> Result<Option<(i32, i32)>> {
        if !self.visible {
            return Ok(None);
        }
        Ok(ChromeLayout::new(
            width,
            height,
            self.open_menu,
            app,
            self.show_series_preview,
            workspace_layout,
        )?
        .series_card_center(browser, index))
    }
}
