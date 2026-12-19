//! Native Métis event reduction and lifecycle for the RITK session.

mod keyboard_series;
mod panel_state;
use self::panel_state::KeyboardPanelState;
use super::layout::PanelGrid;
use super::panels::PanelRouteMap;
use super::pressed_buttons::PressedButtons;
use super::routing::{EventRoute, RoutedBatch};
use super::WindowAction;
use super::{record_state, NativeViewerError, NativeViewerSession, VIRTUAL_KEY_OPEN_STUDY};
use crate::app::action_adapter::ViewerActionDisposition;
#[cfg(not(target_arch = "wasm32"))]
use crate::presentation::translate_native_events;
use crate::presentation::PresentationEvent;
#[cfg(not(target_arch = "wasm32"))]
use metis_platform::native::{NativeApplication, NativeFlow, WindowEvent};
#[cfg(not(target_arch = "wasm32"))]
use metis_platform::Framebuffer;
use std::sync::atomic::Ordering;

impl NativeViewerSession {
    pub(super) fn tick_cine_at(&mut self, timestamp: f64) -> bool {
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
    pub(super) fn end_held_gestures(&mut self) {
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

    fn apply_viewer_event_segment(
        &mut self,
        events: &[PresentationEvent],
        routes: &[EventRoute],
        panel_routes: &PanelRouteMap,
        routed: &RoutedBatch,
    ) -> std::result::Result<ViewerActionDisposition, NativeViewerError> {
        self.apply_events(
            events,
            routes,
            panel_routes,
            routed.view_mappings(),
            routed.layout,
        )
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

    fn handle_events(
        &mut self,
        events: &[WindowEvent],
    ) -> std::result::Result<NativeFlow, NativeViewerError> {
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

impl NativeViewerSession {
    /// Reduce a translated host batch in order. None requests session closure.
    pub(super) fn reduce_events(
        &mut self,
        translated: Box<[PresentationEvent]>,
        now: f64,
    ) -> Result<Option<bool>, NativeViewerError> {
        self.observation
            .event_batches
            .fetch_add(1, Ordering::Relaxed);
        self.observation
            .translated_events
            .fetch_add(translated.len(), Ordering::Relaxed);
        if translated.is_empty() && self.capture_after_idle {
            self.record_terminal_frame(false)
                .map_err(NativeViewerError::from)?;
            return Ok(None);
        }

        let mut resize = None;
        let mut dpi = None;
        let mut terminal = false;
        let mut destroyed = false;
        for event in translated.iter() {
            match event {
                PresentationEvent::Resized { width, height } => resize = Some((*width, *height)),
                PresentationEvent::DpiChanged { dpi: value } => dpi = Some(*value),
                PresentationEvent::CloseRequested => terminal = true,
                PresentationEvent::Destroyed => {
                    terminal = true;
                    destroyed = true;
                }
                _ => {}
            }
        }
        if dpi == Some(0) {
            return Err(NativeViewerError::new("native display DPI must be nonzero"));
        }

        let rescaled = dpi.is_some_and(|value| self.dpi != value);
        if rescaled || resize.is_some() {
            self.window_chrome.cancel_slice_drag();
            #[cfg(not(target_arch = "wasm32"))]
            if let Some(state) = self.registered.as_mut() {
                state.controls.cancel_capture();
            }
        }
        if let Some((width, height)) = resize {
            self.surface_width = width;
            self.surface_height = height;
            self.minimized = width == 0 || height == 0;
            if self.minimized {
                for viewport in &mut self.viewports {
                    viewport.scrollbar = None;
                }
            }
            self.observation
                .surface_width
                .store(width, Ordering::Relaxed);
            self.observation
                .surface_height
                .store(height, Ordering::Relaxed);
            self.observation
                .minimized
                .store(self.minimized, Ordering::Relaxed);
        }
        if let Some(value) = dpi {
            self.dpi = value;
            self.observation.dpi.store(value, Ordering::Relaxed);
        }

        // Apply the new panel and track geometry before same-batch input.
        let geometry_refreshed = !self.minimized && (rescaled || resize.is_some());
        if geometry_refreshed {
            self.refresh_frame().map_err(NativeViewerError::from)?;
        }
        let mut chrome_repaint = false;
        let mut chrome_actions = Vec::new();
        chrome_actions
            .try_reserve(translated.len())
            .map_err(|_| NativeViewerError::new("reserve native control actions"))?;
        let mut viewer_events = Vec::from(translated);
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(mut tab) = self.patient_tab.take() {
            chrome_repaint |= tab.route(self, &mut viewer_events);
            self.patient_tab = Some(tab);
        }
        let mut retained_event_count = 0;
        let mut chrome_error = None;
        let width = self.surface_width;
        let height = self.surface_height;
        let workspace_layout = self.workspace_layout;
        let active_panel = self.active_panel;
        let maximized_panel = self.maximized_panel;
        let displayed_series: [Option<usize>; super::layout::MAX_GRID_PANELS] =
            std::array::from_fn(|index| {
                if index == 0 {
                    self.primary_series_index
                } else {
                    self.compare_panels
                        .get(index.saturating_sub(1))
                        .and_then(|panel| panel.series_index)
                }
            });
        let browser_active_index = self
            .series_browser
            .as_ref()
            .map(|browser| browser.active_index());
        let mut keyboard_panel_state = KeyboardPanelState::new(
            workspace_layout,
            active_panel,
            self.pointer_capture(),
            self.active_app().axis,
            maximized_panel,
            &displayed_series,
            browser_active_index,
        )?;
        let chrome_before = self.window_chrome.clone();
        #[cfg(not(target_arch = "wasm32"))]
        let controls_before = self.registered.as_ref().map(|state| state.controls.clone());
        #[cfg(not(target_arch = "wasm32"))]
        let registered_surface = self
            .registered
            .as_ref()
            .is_some_and(|state| state.surface.is_some());
        #[cfg(not(target_arch = "wasm32"))]
        let registered_controls = self.registered.as_mut().map(|state| &mut state.controls);
        #[cfg(not(target_arch = "wasm32"))]
        let mut registered_controls = registered_controls;
        let series_scroll_before = self
            .series_browser
            .as_ref()
            .map(|browser| browser.first_visible());
        let (window_chrome, primary_app, compare_panels, browser, viewports) = (
            &mut self.window_chrome,
            &self.app,
            &self.compare_panels,
            &mut self.series_browser,
            &self.viewports,
        );
        let app = if workspace_layout.is_grid() && active_panel > 0 {
            &compare_panels
                .get(active_panel - 1)
                .ok_or_else(|| NativeViewerError::new("series panel is not initialized"))?
                .app
        } else {
            primary_app
        };
        viewer_events.retain(|event| {
            let is_keyboard = matches!(
                event,
                PresentationEvent::KeyDown { .. } | PresentationEvent::KeyUp { .. }
            );
            let (layout, maximized, panel) = if is_keyboard {
                (
                    keyboard_panel_state.layout(),
                    keyboard_panel_state.maximized(),
                    keyboard_panel_state.active_panel(),
                )
            } else {
                (workspace_layout, maximized_panel.is_some(), active_panel)
            };
            let navigation_series = keyboard_panel_state.navigation_series();
            let event_series = if is_keyboard {
                &navigation_series
            } else {
                &displayed_series
            };
            let chrome_event = window_chrome.handle_event(
                event,
                width,
                height,
                app,
                browser,
                layout,
                maximized,
                viewports,
                event_series,
                panel,
            );
            #[cfg(not(target_arch = "wasm32"))]
            let chrome_event = chrome_event.map(|result| {
                if let Some(controls) = registered_controls.as_mut() {
                    if matches!(event, PresentationEvent::FocusLost | PresentationEvent::PointerCaptureLost) {
                        controls.cancel_capture();
                    }
                    if !result.consumed || controls.owns_capture() {
                        if let Some(registered_event) = controls.handle_event(event, viewports, registered_surface) {
                            return registered_event;
                        }
                        // Raw keyboard tools can otherwise bypass the native menu's
                        // navigation-only action guard. Keep navigation keys and
                        // Ctrl+O; explicit accepted chrome shortcuts still work.
                        if matches!(event, PresentationEvent::KeyDown { virtual_key: VIRTUAL_KEY_OPEN_STUDY, repeated: false, modifiers } if modifiers.ctrl()) {
                            return super::window_controls::WindowChromeEvent { consumed: true, repaint: true, action: Some(WindowAction::OpenStudy) };
                        }
                        if matches!(event, PresentationEvent::KeyDown { virtual_key, .. }
                            if !matches!(*virtual_key, 0x25..=0x28 | 0x21..=0x24 | 0x20 | 0x58 | 0x1b | 0xbb | 0xbd))
                        {
                            return super::window_controls::WindowChromeEvent {
                                consumed: true, repaint: false, action: None,
                            };
                        }
                    }
                }
                result
            });
            match chrome_event {
                Ok(chrome_event) => {
                    chrome_repaint |= chrome_event.repaint;
                    if !chrome_event.consumed {
                        retained_event_count += 1;
                        keyboard_panel_state.retain_event(event, viewports);
                    }
                    if let Some(action) = chrome_event.action {
                        if let Err(error) = keyboard_panel_state.apply_action(action, is_keyboard) {
                            chrome_error = Some(error.into());
                        }
                        let keyboard_key = match event {
                            PresentationEvent::KeyDown {
                                virtual_key,
                                modifiers,
                                ..
                            } if is_keyboard => Some((*virtual_key, *modifiers)),
                            _ => None,
                        };
                        chrome_actions.push((
                            retained_event_count,
                            action,
                            is_keyboard,
                            keyboard_key,
                        ));
                    }
                    !chrome_event.consumed
                }
                Err(error) => {
                    chrome_error = Some(error);
                    false
                }
            }
        });
        if let Some(error) = chrome_error {
            self.window_chrome = chrome_before;
            #[cfg(not(target_arch = "wasm32"))]
            if let (Some(state), Some(controls)) = (self.registered.as_mut(), controls_before) {
                state.controls = controls;
            }
            if let (Some(index), Some(browser)) =
                (series_scroll_before, self.series_browser.as_mut())
            {
                browser.restore_first_visible(index);
            }
            return Err(NativeViewerError::from(error));
        }
        let routed = match self.prepare_event_routes(&viewer_events) {
            Ok(routed) => routed,
            Err(error) => {
                self.window_chrome = chrome_before;
                #[cfg(not(target_arch = "wasm32"))]
                if let (Some(state), Some(controls)) = (self.registered.as_mut(), controls_before) {
                    state.controls = controls;
                }
                if let (Some(index), Some(browser)) =
                    (series_scroll_before, self.series_browser.as_mut())
                {
                    browser.restore_first_visible(index);
                }
                return Err(error);
            }
        };
        // Hit tests keep the layout visible when this native event batch began.
        // Chrome actions can reorder panel state before later events are
        // reduced, so translate those original panel slots through this map.
        let mut panel_routes = PanelRouteMap::new(routed.layout);

        let mut open_study_requested = (!terminal
            && viewer_events.iter().any(|event| {
                matches!(
                    event,
                    PresentationEvent::KeyDown {
                        virtual_key: VIRTUAL_KEY_OPEN_STUDY,
                        repeated: false,
                        modifiers,
                    } if modifiers.ctrl()
                )
            }))
        .then_some(WindowAction::OpenStudy);
        let mut chrome_exit = false;
        let mut viewer_exit = false;
        let mut viewer_repaint = false;
        let mut viewer_event_cursor = 0;
        for (event_end, action, is_keyboard, keyboard_key) in chrome_actions {
            if event_end > viewer_event_cursor {
                match self.apply_viewer_event_segment(
                    &viewer_events[viewer_event_cursor..event_end],
                    &routed.routes()[viewer_event_cursor..event_end],
                    &panel_routes,
                    &routed,
                )? {
                    ViewerActionDisposition::Continue { repaint } => {
                        viewer_repaint |= repaint;
                    }
                    ViewerActionDisposition::Exit => {
                        viewer_exit = true;
                        break;
                    }
                }
                viewer_event_cursor = event_end;
            }
            if action == WindowAction::Exit {
                chrome_exit = true;
                break;
            }
            let action = match (is_keyboard, action) {
                (true, WindowAction::BrowseSeries { .. }) => keyboard_key
                    .and_then(|(key, modifiers)| {
                        self.resolve_keyboard_series(key, modifiers, self.active_panel)
                    })
                    .map(|series_index| WindowAction::BrowseSeries {
                        series_index,
                        panel_index: self.active_panel,
                    }),
                // A menu row belongs to the displayed acquisition, even if
                // Tab or a panel close precedes its click in this batch.
                (false, WindowAction::Labels(_)) => (panel_routes.current_panel(active_panel)
                    == Some(self.active_panel))
                .then_some(action),
                (false, action) => panel_routes.route_action(action),
                (true, action) => Some(action),
            };
            let Some(action) = action else {
                continue;
            };
            if action.opens_study() {
                open_study_requested = Some(action);
            } else {
                let maximized_before = self.maximized_panel.map(|panel| panel.panel_index);
                let active_before = self.active_panel;
                let layout_before = self.workspace_layout;
                let panel_count_before = self
                    .maximized_panel
                    .map_or(layout_before, |panel| panel.layout)
                    .grid()
                    .map_or(1, PanelGrid::panel_count);
                let changed = self.apply_window_action(action)?;
                chrome_repaint |= changed;
                #[cfg(not(target_arch = "wasm32"))]
                let registered_control = matches!(action, WindowAction::Registered { .. });
                #[cfg(target_arch = "wasm32")]
                let registered_control = false;
                if changed
                    && !registered_control
                    && !matches!(action, WindowAction::SelectSlice { .. })
                {
                    self.end_held_gestures();
                }
                let maximized_after = self.maximized_panel.map(|panel| panel.panel_index);
                panel_routes.apply_action(
                    action,
                    maximized_before,
                    maximized_after,
                    active_before,
                    panel_count_before,
                    changed,
                );
            }
        }
        if !chrome_exit && !viewer_exit && viewer_event_cursor < viewer_events.len() {
            match self.apply_viewer_event_segment(
                &viewer_events[viewer_event_cursor..],
                &routed.routes()[viewer_event_cursor..],
                &panel_routes,
                &routed,
            )? {
                ViewerActionDisposition::Continue { repaint } => {
                    viewer_repaint |= repaint;
                }
                ViewerActionDisposition::Exit => viewer_exit = true,
            }
        }
        let study_reopened = match open_study_requested {
            #[cfg(not(target_arch = "wasm32"))]
            Some(WindowAction::OpenStudy) if !chrome_exit && !viewer_exit => {
                self.begin_study_open()?
            }
            Some(action) if !chrome_exit && !viewer_exit => self.apply_window_action(action)?,
            _ => false,
        };
        if self.workspace_layout != routed.layout {
            self.end_held_gestures();
        }
        // Keep the shortcut in the bounded event stream to preserve pointer
        // and focus ordering without a second allocation.
        let disposition = if chrome_exit || viewer_exit {
            ViewerActionDisposition::Exit
        } else {
            ViewerActionDisposition::Continue {
                repaint: viewer_repaint,
            }
        };

        let repaint = matches!(
            disposition,
            crate::app::action_adapter::ViewerActionDisposition::Continue { repaint: true }
        );
        let cine_repaint = if matches!(
            disposition,
            crate::app::action_adapter::ViewerActionDisposition::Continue { .. }
        ) {
            self.tick_cine_at(now)
        } else {
            false
        };
        let frame_changed = repaint || cine_repaint || chrome_repaint || study_reopened;
        #[cfg(not(target_arch = "wasm32"))]
        let frame_changed = self.poll_registration() || frame_changed;
        if terminal
            || matches!(
                disposition,
                crate::app::action_adapter::ViewerActionDisposition::Exit
            )
            || chrome_exit
        {
            if !self.minimized && frame_changed {
                self.refresh_frame().map_err(NativeViewerError::from)?;
            } else if !geometry_refreshed {
                record_state(
                    &self.observation,
                    self.active_app(),
                    self.dpi,
                    self.minimized,
                )
                .map_err(NativeViewerError::from)?;
            }
            self.record_terminal_frame(destroyed)
                .map_err(NativeViewerError::from)?;
            return Ok(None);
        }

        if !self.minimized && frame_changed {
            self.refresh_frame().map_err(NativeViewerError::from)?;
        } else if !geometry_refreshed {
            record_state(
                &self.observation,
                self.active_app(),
                self.dpi,
                self.minimized,
            )
            .map_err(NativeViewerError::from)?;
        }
        Ok(Some(
            !self.minimized && (geometry_refreshed || frame_changed),
        ))
    }
}
