//! Apply native viewer menu, toolbar and panel actions.

use super::window_controls::{PanelCloseKind, WindowAction};
use super::{NativeViewerError, NativeViewerSession};
use crate::tools::interaction::{ToolState, ViewportOffset};

impl NativeViewerSession {
    /// Zoom multiplier that undoes the panel's fit scale (1:1 pixels).
    pub(super) fn one_to_one_zoom(&self, panel: usize) -> Option<f32> {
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

    pub(super) fn apply_window_action(
        &mut self,
        action: WindowAction,
    ) -> std::result::Result<bool, NativeViewerError> {
        #[cfg(not(target_arch = "wasm32"))]
        if self.registered.is_some() {
            let allowed = match action {
                WindowAction::SelectTool(tool) | WindowAction::AssignPointerTool { tool, .. } => {
                    super::registered::navigation_tool(tool)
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
        let before =
            display_action.then(|| super::display_link::DisplayState::read(self.active_app()));
        let result = self.execute_window_action(action)?;
        if let Some(before) = before {
            self.link_display(
                self.active_panel,
                before,
                super::display_link::DisplayState::read(self.active_app()),
            );
        }
        Ok(result)
    }

    fn execute_window_action(
        &mut self,
        action: WindowAction,
    ) -> std::result::Result<bool, NativeViewerError> {
        match action {
            WindowAction::OpenMenu(_) => Ok(true),
            #[cfg(not(target_arch = "wasm32"))]
            WindowAction::OpenRegisteredWorkspace => {
                let opened = (|| {
                    let Some(path) = super::dialog::pick_file()? else {
                        return Ok(false);
                    };
                    self.open_registered_path(&path)?;
                    Ok(true)
                })();
                self.report_catalog_result(opened, "Could not open registered workspace")
            }
            #[cfg(not(target_arch = "wasm32"))]
            WindowAction::Registered {
                control: super::registered_controls::Control::SurfacePreset(preset),
                ..
            } => self
                .set_registered_camera(preset.angles())
                .map_err(NativeViewerError::from),
            #[cfg(not(target_arch = "wasm32"))]
            WindowAction::Registered {
                control: super::registered_controls::Control::RotateSurface { azimuth, elevation },
                ..
            } => self
                .rotate_registered_surface(azimuth, elevation)
                .map_err(NativeViewerError::from),
            #[cfg(not(target_arch = "wasm32"))]
            WindowAction::Registered { pane, control } => {
                let Some(state) = self.registered.as_mut() else {
                    return Ok(false);
                };
                super::registered_controls::apply(&mut state.model, pane, control)
                    .map(|()| true)
                    .map_err(NativeViewerError::from)
            }

            WindowAction::OpenStudy => {
                let opened = self.open_study_from_dialog();
                self.report_catalog_result(opened, "Could not open study")
            }
            WindowAction::Labels(action) => Ok(action.apply(self.active_app_mut())),
            #[cfg(not(target_arch = "wasm32"))]
            WindowAction::Overlay(action) => Ok(action.apply(self.active_app_mut())),
            WindowAction::AddStudy => {
                let added = self.add_study_from_dialog();
                self.report_catalog_result(added, "Could not add study")
            }
            WindowAction::SetImageSort(mode) => {
                let sorted = self.apply_image_sort(mode).map(|()| true);
                self.report_catalog_result(sorted, "Could not sort images")
            }
            #[cfg(not(target_arch = "wasm32"))]
            WindowAction::Anonymize(scope, level) => match self.anonymize_from_dialog(scope, level)
            {
                Ok(changed) => Ok(changed),
                Err(error) => {
                    self.active_app_mut().status_message =
                        super::deidentify::failure_status(&error);
                    Ok(true)
                }
            },
            #[cfg(not(target_arch = "wasm32"))]
            WindowAction::OpenExportedCopy => {
                let Some(path) = self.exported_copy.clone() else {
                    self.active_app_mut().status_message =
                        "Export a DICOM copy from this study first.".into();
                    return Ok(true);
                };
                if let Err(error) = self.open_study_path(&path) {
                    self.active_app_mut().status_message =
                        format!("Could not open the exported copy: {error:#}");
                }
                Ok(true)
            }
            #[cfg(target_arch = "wasm32")]
            WindowAction::Anonymize(scope, level) => {
                self.end_held_gestures();
                if self.prepare_web_export(scope, level).is_err() {
                    self.active_app_mut().status_message =
                        "Could not export the selected DICOM data. No copy was prepared.".into();
                }
                Ok(true)
            }
            #[cfg(target_arch = "wasm32")]
            WindowAction::OpenExportedCopy => {
                if self.reopen_web_export().is_err() {
                    self.active_app_mut().status_message =
                        "Open a study and export a DICOM copy first.".into();
                }
                Ok(true)
            }
            #[cfg(not(target_arch = "wasm32"))]
            WindowAction::ExportCorrected => Ok(self.export_corrected_from_dialog()),
            #[cfg(not(target_arch = "wasm32"))]
            WindowAction::RepairStudy => match self.repair_study_from_dialog() {
                Ok(changed) => Ok(changed),
                Err(error) => {
                    self.active_app_mut().status_message = super::repair::repair_failure(&error);
                    Ok(true)
                }
            },
            #[cfg(not(target_arch = "wasm32"))]
            WindowAction::RigidRegistration => {
                if let Err(error) = self.start_registration() {
                    self.active_app_mut().status_message = format!("Registration: {error:#}");
                }
                Ok(true)
            }
            WindowAction::OpenSeriesPicker => {
                self.restore_maximized_panel()
                    .map_err(NativeViewerError::from)?;
                self.window_chrome
                    .open_series_picker(self.series_browser.as_ref())
                    .map_err(NativeViewerError::from)
            }
            WindowAction::LoadSelectedSeries => {
                let Some(selected) = self.window_chrome.take_selected_series() else {
                    return Ok(false);
                };
                match self.open_selected_series(selected.as_slice()) {
                    Ok(changed) => Ok(changed),
                    Err(error) => {
                        self.active_app_mut().status_message = format!(
                            "Selected series could not be opened; current panels remain: {error:#}"
                        );
                        Ok(true)
                    }
                }
            }
            WindowAction::SelectSeries(index) => match self.select_series(index) {
                Ok(changed) => Ok(changed),
                Err(error) => {
                    self.active_app_mut().status_message = format!(
                        "Series could not be opened; the active image remains displayed: {error:#}"
                    );
                    Ok(true)
                }
            },
            WindowAction::SelectSlice {
                panel_index,
                axis,
                index,
            } => {
                let active_changed = self.active_panel != panel_index;
                let app = self.app_for_panel_mut(panel_index)?;
                let axis_changed = app.axis != axis;
                app.axis = axis;
                let (previous, _) = app.axis_slice_info(axis);
                if let Some(index) = index {
                    app.set_slice_for_axis(axis, index);
                }
                let slice_changed = previous != app.axis_slice_info(axis).0;
                self.active_panel = panel_index;
                if slice_changed {
                    self.grid_cursor = Default::default();
                    self.synchronize_position(panel_index);
                }
                Ok(active_changed || axis_changed || slice_changed)
            }
            WindowAction::BrowseSeries {
                series_index,
                panel_index,
            } => match self.browse_series(series_index, panel_index) {
                Ok(changed) => Ok(changed),
                Err(error) => {
                    self.active_app_mut().status_message = format!(
                        "Series could not be opened in the active panel; its image remains displayed: {error:#}"
                    );
                    Ok(true)
                }
            },
            WindowAction::OpenSeriesInNextPanel(index) => {
                match self.assign_series_to_next_panel(index) {
                    Ok(changed) => Ok(changed),
                    Err(error) => {
                        self.active_app_mut().status_message =
                            format!("Series could not be opened in another panel: {error:#}");
                        Ok(true)
                    }
                }
            }
            WindowAction::MaximizePanel(index) => self
                .toggle_panel_maximize(index)
                .map_err(NativeViewerError::from),
            WindowAction::ClosePanel { index, kind } => match kind {
                PanelCloseKind::Close => self.close_panel(index).map_err(NativeViewerError::from),
                PanelCloseKind::Clear => self.clear_panel(index).map_err(NativeViewerError::from),
            },
            WindowAction::ToggleActivePanel => self
                .toggle_panel_maximize(self.active_panel)
                .map_err(NativeViewerError::from),
            WindowAction::CloseActivePanel => {
                self.close_active_panel().map_err(NativeViewerError::from)
            }
            WindowAction::CloseAllPanels => {
                self.close_all_panels().map_err(NativeViewerError::from)
            }
            WindowAction::CancelInteraction => {
                if self.active_app().cobb_location().is_some() {
                    self.active_app_mut().cancel_presentation_gesture();
                    self.end_held_gestures();
                    Ok(true)
                } else if self.active_app().pointer.pending_annotation_move.is_some()
                    || matches!(
                        self.active_app().tool_state,
                        ToolState::ArrowDrag { .. } | ToolState::PencilDrag { .. }
                    )
                {
                    self.end_held_gestures();
                    Ok(true)
                } else {
                    #[cfg(not(target_arch = "wasm32"))]
                    {
                        if self.registration.take().is_some() {
                            self.active_app_mut().status_message = "Registration cancelled.".into();
                            return Ok(true);
                        }
                        Ok(self.cancel_study_open() || self.cancel_series_loads())
                    }
                    #[cfg(target_arch = "wasm32")]
                    {
                        Ok(false) // Browser series decode completes in the input turn.
                    }
                }
            }
            WindowAction::ActivateNextPanel => {
                self.activate_next_panel().map_err(NativeViewerError::from)
            }
            WindowAction::ActivatePreviousPanel => self
                .activate_previous_panel()
                .map_err(NativeViewerError::from),
            WindowAction::AssignSeries {
                series_index,
                panel_index,
            } => match self.assign_series_to_panel(series_index, panel_index) {
                Ok(changed) => Ok(changed),
                Err(error) => {
                    self.active_app_mut().status_message = format!(
                        "Series could not be assigned; the panel remains displayed: {error:#}"
                    );
                    Ok(true)
                }
            },
            WindowAction::ToggleSeriesPreview => {
                self.window_chrome.toggle_series_preview();
                Ok(true)
            }
            WindowAction::SetPlane(plane) => Ok(self.set_anatomical_plane(plane)),
            WindowAction::SetLayout(layout) => self
                .set_workspace_layout(layout)
                .map_err(NativeViewerError::from),
            WindowAction::Exit => Ok(true),
            WindowAction::SelectTool(tool) => {
                self.active_app_mut().select_tool(tool);
                Ok(true)
            }
            WindowAction::AssignPointerTool { button, tool } => {
                if let Err(error) = self.active_app_mut().assign_pointer_tool(button, tool) {
                    self.active_app_mut().status_message = format!(
                        "Pointer button reassignment failed; the default layout remains: {error:#}"
                    );
                }
                Ok(true)
            }
            WindowAction::LengthCalibration => Err(NativeViewerError::new(
                "length calibration menu action must be handled by window controls",
            )),
            WindowAction::ApplyLengthCalibration {
                panel,
                reference,
                known_mm,
            } => {
                let accepted = panel == self.active_panel
                    && self
                        .active_app_mut()
                        .set_length_calibration(reference, known_mm.map(f32::from_bits));
                self.active_app_mut().status_message = match (accepted, known_mm) {
                    (false, _) => "Length calibration rejected: reference changed".to_owned(),
                    (true, Some(mm)) => {
                        format!("Length calibrated to {:.2} mm", f32::from_bits(mm))
                    }
                    (true, None) => "Length calibration reset to image spacing".to_owned(),
                };
                Ok(true)
            }
            WindowAction::ToggleNavigationLink | WindowAction::ToggleWindowLink => {
                let (flag, name) = if action == WindowAction::ToggleNavigationLink {
                    (
                        &mut self.window_chrome.link_navigation,
                        "Linked pan and zoom",
                    )
                } else {
                    (
                        &mut self.window_chrome.link_window,
                        "Linked window settings",
                    )
                };
                *flag = !*flag;
                let status = if *flag { "enabled" } else { "disabled" };
                self.active_app_mut().status_message = format!("{name} {status}");
                Ok(true)
            }
            WindowAction::TogglePositionSync => {
                self.toggle_position_sync();
                Ok(true)
            }
            WindowAction::ToggleReferenceLines => {
                self.reference_lines = !self.reference_lines;
                self.active_app_mut().status_message = if self.reference_lines {
                    "Cross-reference lines enabled"
                } else {
                    "Cross-reference lines disabled"
                }
                .into();
                Ok(true)
            }
            WindowAction::AlignCurrentSlices => {
                self.align_current_slices();
                Ok(true)
            }
            WindowAction::ToggleCrosshair => {
                if self.workspace_layout.is_grid() {
                    return Ok(false);
                }
                let app = self.active_app_mut();
                app.show_crosshair = !app.show_crosshair;
                Ok(true)
            }
            WindowAction::ToggleOverlay => {
                let app = self.active_app_mut();
                app.show_overlay = !app.show_overlay;
                Ok(true)
            }
            WindowAction::ToggleGraphicOverlays => {
                let app = self.active_app_mut();
                app.show_graphic_overlays = !app.show_graphic_overlays;
                Ok(true)
            }
            WindowAction::ToggleAnonymizedOverlay => {
                self.anonymize_overlay = !self.anonymize_overlay;
                Ok(true)
            }
            WindowAction::ToggleCine => {
                self.active_app_mut().toggle_cine();
                Ok(true)
            }
            WindowAction::ToggleInvert => {
                let app = self.active_app_mut();
                app.invert_display = !app.invert_display;
                app.bump_visual_revision();
                Ok(true)
            }
            WindowAction::SetColormap(map) => {
                let app = self.active_app_mut();
                let changed = app.colormap != map;
                app.colormap = map;
                if changed {
                    app.bump_visual_revision();
                }
                Ok(changed)
            }
            WindowAction::RotateCw => {
                let app = self.active_app_mut();
                app.view_transform = app.view_transform.rotate_cw();
                app.bump_visual_revision();
                Ok(true)
            }
            WindowAction::RotateCcw => {
                let app = self.active_app_mut();
                app.view_transform = app.view_transform.rotate_ccw();
                app.bump_visual_revision();
                Ok(true)
            }
            WindowAction::RotateHalfTurn => {
                let app = self.active_app_mut();
                app.view_transform = app.view_transform.rotate_cw().rotate_cw();
                app.bump_visual_revision();
                Ok(true)
            }
            WindowAction::FlipHorizontal => {
                let app = self.active_app_mut();
                app.view_transform = app.view_transform.toggle_flip_h();
                app.bump_visual_revision();
                Ok(true)
            }
            WindowAction::FlipVertical => {
                let app = self.active_app_mut();
                app.view_transform = app.view_transform.toggle_flip_v();
                app.bump_visual_revision();
                Ok(true)
            }
            WindowAction::ResetOrientation => {
                let app = self.active_app_mut();
                app.view_transform = app.view_transform.reset();
                app.bump_visual_revision();
                Ok(true)
            }
            WindowAction::ZoomFit => {
                let app = self.active_app_mut();
                app.zoom = crate::ui::zoom::FIT_ZOOM;
                app.pan_offset = crate::tools::interaction::ViewportOffset::new(
                    crate::ui::zoom::FIT_PAN_OFFSET[0],
                    crate::ui::zoom::FIT_PAN_OFFSET[1],
                );
                app.bump_visual_revision();
                Ok(true)
            }
            WindowAction::ApplyCustomPreset { index } => {
                match self.active_app_mut().apply_custom_preset(index) {
                    Ok(changed) => Ok(changed),
                    Err(error) => {
                        self.active_app_mut().status_message = format!(
                            "Custom window preset could not be applied; the active image remains displayed: {error:#}"
                        );
                        Ok(true)
                    }
                }
            }
            WindowAction::SaveCustomPreset { index } => {
                match self.active_app_mut().save_custom_preset(index) {
                    Ok(_) => Ok(true),
                    Err(error) => {
                        self.active_app_mut().status_message = format!(
                            "Custom window preset could not be saved; no slot changed: {error:#}"
                        );
                        Ok(true)
                    }
                }
            }
            WindowAction::ZoomOneToOne => match self.one_to_one_zoom(self.active_panel) {
                Some(zoom) => {
                    let app = self.active_app_mut();
                    app.zoom = zoom;
                    app.bump_visual_revision();
                    Ok(true)
                }
                None => {
                    self.active_app_mut().status_message =
                        "1:1 zoom needs a finite active panel extent.".to_owned();
                    Ok(true)
                }
            },
            WindowAction::RestoreFileWindow => {
                let app = self.active_app_mut();
                app.status_message = if app.reset_file_window() {
                    "Restored the window from the current image.".to_owned()
                } else {
                    "No supported file window for the current image.".to_owned()
                };
                Ok(true)
            }
            WindowAction::ApplyWindowPreset { index } => {
                match self.active_app_mut().apply_browser_window_preset(index) {
                    Ok(changed) => Ok(changed),
                    Err(error) => {
                        self.active_app_mut().status_message = format!(
                            "Window preset could not be applied; the active image remains displayed: {error:#}"
                        );
                        Ok(true)
                    }
                }
            }
            WindowAction::StepEnhancedPetVolume(delta) => {
                let app = self.active_app_mut();
                let next = app
                    .enhanced_pet_selection()
                    .and_then(|selection| selection.selected_index().checked_add_signed(delta));
                Ok(next.is_some_and(|index| app.select_enhanced_pet_phase(index)))
            }
            WindowAction::ResetView => {
                let app = self.active_app_mut();
                app.zoom = 1.0;
                app.pan_offset = ViewportOffset::new(0.0, 0.0);
                app.tool_state = ToolState::Idle;
                app.finish_label_stroke();
                app.pointer.abandon();
                Ok(true)
            }
        }
    }
}
