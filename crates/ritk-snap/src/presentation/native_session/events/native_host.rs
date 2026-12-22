//! Native host adapter and gesture lifecycle shared with the browser session.

use super::super::pressed_buttons::PressedButtons;
#[cfg(not(target_arch = "wasm32"))]
use super::NativeViewerError;
use super::NativeViewerSession;
#[cfg(not(target_arch = "wasm32"))]
use crate::presentation::translate_native_events;
#[cfg(not(target_arch = "wasm32"))]
use metis_platform::native::{NativeApplication, NativeFlow, WindowEvent};
#[cfg(not(target_arch = "wasm32"))]
use metis_platform::Framebuffer;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::Ordering;

impl NativeViewerSession {
    pub(in crate::presentation::native_session) fn tick_cine_at(&mut self, timestamp: f64) -> bool {
        let primary_advanced = matches!(
            self.app.tick_cine_at(timestamp),
            crate::app::CineTick::Advanced(_)
        );
        let mut secondary_advanced = false;
        if let Some(grid) = self.workspace_layout.grid() {
            for panel in self
                .compare_panels
                .iter_mut()
                .take(grid.panel_count().saturating_sub(1))
            {
                secondary_advanced |= matches!(
                    panel.app.tick_cine_at(timestamp),
                    crate::app::CineTick::Advanced(_)
                );
            }
        }
        primary_advanced || secondary_advanced
    }

    /// End every held pane gesture because what its pane shows, or where
    /// pointer input goes, has changed.
    pub(in crate::presentation::native_session) fn end_held_gestures(&mut self) {
        self.grid_cursor = Default::default();
        self.window_chrome.cancel_pointer_capture();
        if self.captured_buttons.is_empty() {
            return;
        }
        self.app.cancel_presentation_gesture();
        for panel in &mut self.compare_panels {
            panel.app.cancel_presentation_gesture();
        }
        self.active_view = None;
        self.captured_buttons = PressedButtons::EMPTY;
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl NativeApplication for NativeViewerSession {
    type Error = NativeViewerError;

    fn framebuffer(&self) -> &Framebuffer {
        self.observation
            .presented_frames
            .fetch_add(1, Ordering::Relaxed);
        &self.framebuffer
    }

    fn take_damage(&mut self) -> metis_platform::Damage {
        self.status_damage
            .take()
            .map_or(metis_platform::Damage::Full, metis_platform::Damage::Region)
    }

    fn handle_events(
        &mut self,
        events: &[WindowEvent],
    ) -> std::result::Result<NativeFlow, NativeViewerError> {
        self.status_damage = None;
        let mut translated = translate_native_events(events).map_err(|error| {
            NativeViewerError::new(format!("translate Métis native events: {error}"))
        })?;
        if self.workspace_layout.is_grid() {
            self.window_chrome.attach_cursor_chord(&mut translated);
        }
        let now = self.elapsed_seconds();
        Ok(match self.reduce_events(translated, now)? {
            Some(repaint) => NativeFlow::Continue { repaint },
            None => NativeFlow::Exit,
        })
    }
}
