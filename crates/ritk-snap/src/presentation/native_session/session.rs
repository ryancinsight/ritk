//! Interactive native viewer session state and per-event transitions.
//!
//! [`NativeViewerSession`] owns the composed framebuffer, render scratch and
//! DICOM study and series state for one Métis native host loop; `native_session`'s
//! sibling `events` and `routing` modules drive it through
//! [`NativeApplication`](metis_platform::native::NativeApplication) and the
//! RITK presentation action reducer.

use super::compare::ComparePanel;
use super::composition::compose_frames;
use super::layout::{
    surface_frames_grid, ClinicalOverlay, GridPanel, NativeViewport, WorkspaceLayout,
    MAX_COMPARISON_PANELS, MAX_GRID_PANELS,
};
use super::observation::{record_state, NativeViewerObservation};
use super::panels::MaximizedPanel;
use super::pressed_buttons::PressedButtons;
use super::projection::{
    empty_projection, render_projection_into, ProjectionRenderScratch, RenderedProjection,
};
use super::series_browser::SeriesBrowser;
use super::{frame, WindowChrome, INITIAL_HEIGHT, INITIAL_WIDTH};
use crate::app::SnapApp;
use crate::geometry::affine::AffineTransform;
use crate::launch::NativePresentationSelection;
use crate::render::FrameRenderScratch;
use crate::tools::interaction::ViewportOffset;
use anyhow::{anyhow, Result};
use arrayvec::{ArrayString, ArrayVec};
use frame::{render_orthogonal_views, render_orthogonal_views_into, RenderedView};
use metis_platform::Framebuffer;
#[cfg(not(target_arch = "wasm32"))]
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

pub(super) fn show_image_overlay(app: &SnapApp, capture_application: bool) -> bool {
    app.loaded.is_some() && (app.show_overlay || capture_application)
}

fn viewport_offset(app: &SnapApp) -> ViewportOffset {
    app.pan_offset
}

/// Validated patient-space affine for the loaded volume, when one is present.
///
/// Patient-space annotations project through this transform onto their
/// recorded plane; volumes whose geometry cannot invert skip that projection.
pub(super) fn volume_affine(app: &SnapApp) -> Option<AffineTransform> {
    let volume = app.loaded.as_ref()?;
    AffineTransform::from_parts(volume.origin, volume.direction, volume.spacing).ok()
}

/// Clinical overlay content for the composed panes, when a volume is loaded.
///
/// Resolves the linked-cursor voxel intensity beside the demographics so each
/// pane reads out the value under the cursor.
pub(super) fn clinical_overlay(app: &SnapApp, anonymize: bool) -> Option<ClinicalOverlay<'_>> {
    let volume = app.loaded.as_ref()?;
    let cursor_value = app
        .linked_cursor
        .map(|cursor| crate::ui::intensity_at_voxel(volume, cursor.voxel()));
    Some(ClinicalOverlay {
        direction: volume.direction,
        patient_name: volume.patient_name.as_deref(),
        patient_id: volume.patient_id.as_deref(),
        series_description: volume.series_description.as_deref(),
        modality: volume.modality.as_deref(),
        study_date: volume.study_date.as_deref(),
        spacing: volume.spacing,
        zoom: app.zoom,
        cursor_value,
        stored_value: app
            .linked_cursor
            .and_then(|cursor| volume.exact_stored_value(cursor.voxel()))
            .map(|v| v.to_string()),
        anonymize,
    })
}

pub(super) struct NativeViewerSession {
    pub(super) app: SnapApp,
    /// Last pane chosen deliberately, before the pointer crosses other panes on its way to a menu.
    pub(super) menu_pane: Option<usize>,
    pub(super) mpr_axes: [usize; 3],
    pub(super) views: [RenderedView; 3],
    pub(super) render_scratch: [FrameRenderScratch; 3],
    pub(super) projection: Option<RenderedProjection>,
    pub(super) projection_scratch: ProjectionRenderScratch,
    pub(super) presentation_mode: NativePresentationSelection,
    pub(super) framebuffer: Framebuffer,
    pub(super) viewports: ArrayVec<NativeViewport, MAX_GRID_PANELS>,
    pub(super) active_view: Option<usize>,
    pub(super) captured_buttons: PressedButtons,
    pub(super) surface_width: u32,
    pub(super) surface_height: u32,
    pub(super) dpi: u32,
    pub(super) minimized: bool,
    pub(super) capture_after_idle: bool,
    pub(super) capture_application: bool,
    pub(super) anonymize_overlay: bool,
    pub(super) grid_cursor: super::grid_cursor::GridCursor,
    pub(super) reference_lines: bool,
    pub(super) position_sync: super::synchronization::PositionSync,
    pub(super) observation: Arc<NativeViewerObservation>,
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) clock_start: Instant,
    pub(super) series_browser: Option<SeriesBrowser>,
    /// Order applied to acquired planes. Position matches the reader's spatial stack.
    pub(super) image_sort: ritk_io::format::dicom::ImageSortMode,
    /// Open the chooser before the current trusted input event returns.
    #[cfg(target_arch = "wasm32")]
    pub(super) open_requested: bool,
    #[cfg(target_arch = "wasm32")]
    pub(super) web_export: Option<super::web_export::WebExport>,
    /// Source of filesystem study exports.
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) study_root: Option<PathBuf>,
    /// Latest completed de-identified export from the open catalog.
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) exported_copy: Option<PathBuf>,
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) registration: Option<super::registration::RegistrationJob>,
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) registered: Option<super::registered::RegisteredState>,
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) patient_tab: Option<super::patient::PatientTab>,
    pub(super) primary_series_index: Option<usize>,
    /// Expected panel count for an in-flight multi-series load; zero idle.
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) series_load_total: usize,
    /// Last reported `(loaded, total)` progress; sentinel while unreported.
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) series_load_reported: (usize, usize),
    pub(super) compare_panels: ArrayVec<ComparePanel, MAX_COMPARISON_PANELS>,
    pub(super) workspace_layout: WorkspaceLayout,
    pub(super) active_panel: usize,
    pub(super) maximized_panel: Option<MaximizedPanel>,
    pub(super) window_chrome: WindowChrome,
}

impl NativeViewerSession {
    pub(super) fn new_with_browser(
        app: SnapApp,
        observation: Arc<NativeViewerObservation>,
        capture_after_idle: bool,
        presentation_mode: NativePresentationSelection,
        capture_application: bool,
        series_browser: Option<SeriesBrowser>,
        comparison_series_uid: Option<&str>,
    ) -> Result<Self> {
        let mut render_scratch = std::array::from_fn(|_| FrameRenderScratch::default());
        let views = if app.loaded.is_some() {
            render_orthogonal_views(&app, &mut render_scratch)?
        } else {
            frame::empty_orthogonal_views()?
        };
        let mut projection_scratch = ProjectionRenderScratch::default();
        let projection = match presentation_mode.projection_kind() {
            None => None,
            Some(kind) => {
                let mut projection = empty_projection(kind)?;
                if app.loaded.is_some() {
                    render_projection_into(&app, kind, &mut projection, &mut projection_scratch)?;
                }
                Some(projection)
            }
        };
        let window_chrome = WindowChrome::new(!capture_after_idle);
        let viewport_area = window_chrome.viewport_area(INITIAL_WIDTH, INITIAL_HEIGHT)?;
        let clinical = clinical_overlay(&app, false);
        let (framebuffer, initial_viewports) = compose_frames(
            &views,
            projection.as_ref(),
            presentation_mode,
            INITIAL_WIDTH,
            INITIAL_HEIGHT,
            viewport_area,
            app.zoom,
            viewport_offset(&app),
            app.cine.enabled,
            app.cine.fps,
            show_image_overlay(&app, capture_application),
            clinical.as_ref(),
        )?;
        let mut viewports = ArrayVec::new();
        for viewport in initial_viewports {
            viewports
                .try_push(viewport)
                .map_err(|_| anyhow!("initial orthogonal layout exceeds viewport capacity"))?;
        }
        observation
            .initial_frame_width
            .store(views[0].frame().width(), Ordering::Relaxed);
        observation
            .initial_frame_height
            .store(views[0].frame().height(), Ordering::Relaxed);
        observation
            .surface_width
            .store(INITIAL_WIDTH, Ordering::Relaxed);
        observation
            .surface_height
            .store(INITIAL_HEIGHT, Ordering::Relaxed);
        observation.frame_generations.store(1, Ordering::Relaxed);
        let primary_series_index = series_browser.as_ref().map(SeriesBrowser::active_index);
        let mut session = Self {
            app,
            menu_pane: None,
            mpr_axes: [0, 1, 2],
            views,
            render_scratch,
            projection,
            projection_scratch,
            presentation_mode,
            framebuffer,
            viewports,
            active_view: None,
            captured_buttons: PressedButtons::EMPTY,
            surface_width: INITIAL_WIDTH,
            surface_height: INITIAL_HEIGHT,
            dpi: 96,
            minimized: false,
            capture_after_idle,
            capture_application,
            anonymize_overlay: false,
            position_sync: super::synchronization::PositionSync::Automatic,
            grid_cursor: Default::default(),
            reference_lines: true,
            observation,
            #[cfg(not(target_arch = "wasm32"))]
            clock_start: Instant::now(),
            series_browser,
            image_sort: ritk_io::format::dicom::ImageSortMode::Position,
            #[cfg(target_arch = "wasm32")]
            open_requested: false,
            #[cfg(target_arch = "wasm32")]
            web_export: None,
            #[cfg(not(target_arch = "wasm32"))]
            study_root: None,
            #[cfg(not(target_arch = "wasm32"))]
            exported_copy: None,
            #[cfg(not(target_arch = "wasm32"))]
            registration: None,
            #[cfg(not(target_arch = "wasm32"))]
            registered: None,
            #[cfg(not(target_arch = "wasm32"))]
            patient_tab: None,
            primary_series_index,
            #[cfg(not(target_arch = "wasm32"))]
            series_load_total: 0,
            #[cfg(not(target_arch = "wasm32"))]
            series_load_reported: (usize::MAX, usize::MAX),
            compare_panels: ArrayVec::new(),
            workspace_layout: WorkspaceLayout::Orthogonal,
            active_panel: 0,
            maximized_panel: None,
            window_chrome,
        };
        if let Some(uid) = comparison_series_uid {
            session.initialize_comparison_uid(uid)?;
            session.refresh_frame()?;
        } else {
            session.render_crosshair_overlay()?;
            session.render_pane_overlays()?;
            session.render_slice_scrollbars()?;
            session.render_chrome()?;
            record_state(&session.observation, &session.app, 96, false)?;
        }
        Ok(session)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn elapsed_seconds(&self) -> f64 {
        self.clock_start.elapsed().as_secs_f64()
    }

    pub(super) fn active_app(&self) -> &SnapApp {
        if self.workspace_layout.is_grid()
            && self.active_panel > 0
            && let Some(panel) = self.compare_panels.get(self.active_panel - 1)
        {
            return &panel.app;
        }
        &self.app
    }

    pub(super) fn active_app_mut(&mut self) -> &mut SnapApp {
        if self.workspace_layout.is_grid()
            && self.active_panel > 0
            && let Some(panel) = self.compare_panels.get_mut(self.active_panel - 1)
        {
            return &mut panel.app;
        }
        &mut self.app
    }

    pub(super) fn set_workspace_layout(&mut self, layout: WorkspaceLayout) -> Result<bool> {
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

    pub(super) fn refresh_frame(&mut self) -> Result<()> {
        #[cfg(not(target_arch = "wasm32"))]
        self.pump_series_loads();
        #[cfg(not(target_arch = "wasm32"))]
        self.guard_registered_source();
        if self.app.loaded.is_some() {
            let axes = if self.workspace_layout.is_grid() {
                [0, 1, 2]
            } else {
                self.mpr_axes
            };
            #[cfg(not(target_arch = "wasm32"))]
            let registered = self.registered.is_some();
            #[cfg(target_arch = "wasm32")]
            let registered = false;
            #[cfg(not(target_arch = "wasm32"))]
            if let Some(state) = self.registered.as_ref() {
                for (pane, axis) in axes.into_iter().enumerate() {
                    frame::render_registered_view_into(
                        &self.app,
                        &state.model,
                        pane,
                        axis,
                        &mut self.views[pane],
                    )?;
                }
            }
            if !registered {
                render_orthogonal_views_into(
                    &self.app,
                    axes,
                    &mut self.views,
                    &mut self.render_scratch,
                )?;
                match self.presentation_mode.projection_kind() {
                    None => self.projection = None,
                    Some(kind) => {
                        if let Some(projection) = self.projection.as_mut() {
                            render_projection_into(
                                &self.app,
                                kind,
                                projection,
                                &mut self.projection_scratch,
                            )?;
                        } else {
                            let mut projection = empty_projection(kind)?;
                            render_projection_into(
                                &self.app,
                                kind,
                                &mut projection,
                                &mut self.projection_scratch,
                            )?;
                            self.projection = Some(projection);
                        }
                    }
                }
            }
        }
        let visible_comparison_panels = self
            .workspace_layout
            .grid()
            .map_or(0, |grid| grid.panel_count().saturating_sub(1));
        for panel in self
            .compare_panels
            .iter_mut()
            .take(visible_comparison_panels)
        {
            panel.refresh()?;
        }
        let viewport_area = self
            .window_chrome
            .viewport_area(self.surface_width, self.surface_height)?;
        let (framebuffer, viewports) = if let Some(grid) = self.workspace_layout.grid() {
            let mut labels: ArrayVec<ArrayString<96>, MAX_GRID_PANELS> = ArrayVec::new();
            for index in 0..grid.panel_count() {
                labels
                    .try_push(self.series_panel_label(index)?)
                    .map_err(|_| anyhow!("native series-grid labels exceed panel capacity"))?;
            }
            let mut panels: ArrayVec<GridPanel<'_>, MAX_GRID_PANELS> = ArrayVec::new();
            for index in 0..grid.panel_count() {
                let (view, navigation) = if index == 0 {
                    (
                        self.app.loaded.as_ref().map(|_| &self.views[self.app.axis]),
                        (self.app.zoom, viewport_offset(&self.app)),
                    )
                } else {
                    let panel = self
                        .compare_panels
                        .get(index - 1)
                        .ok_or_else(|| anyhow!("native series-grid panel state is missing"))?;
                    (
                        panel.app.loaded.as_ref().map(|_| panel.rendered_view()),
                        (panel.app.zoom, viewport_offset(&panel.app)),
                    )
                };
                panels
                    .try_push(GridPanel {
                        view,
                        label: labels[index].as_str(),
                        navigation,
                        maximized: self.maximized_panel.is_some() && index == 0,
                    })
                    .map_err(|_| anyhow!("native series grid exceeds panel capacity"))?;
            }
            let composition = surface_frames_grid(
                panels.as_slice(),
                grid,
                self.active_panel,
                &self.views[0],
                [self.surface_width, self.surface_height],
                viewport_area,
            )?;
            (composition.framebuffer, composition.viewports)
        } else {
            let clinical = clinical_overlay(&self.app, self.anonymize_overlay);
            let (framebuffer, composition_viewports) = compose_frames(
                &self.views,
                self.projection.as_ref(),
                self.presentation_mode,
                self.surface_width,
                self.surface_height,
                viewport_area,
                self.app.zoom,
                viewport_offset(&self.app),
                self.app.cine.enabled,
                self.app.cine.fps,
                show_image_overlay(&self.app, self.capture_application),
                clinical.as_ref(),
            )?;
            let mut viewports = ArrayVec::new();
            for viewport in composition_viewports {
                viewports
                    .try_push(viewport)
                    .map_err(|_| anyhow!("orthogonal viewports exceed panel capacity"))?;
            }
            (framebuffer, viewports)
        };
        self.framebuffer = framebuffer;
        self.viewports = viewports;
        self.render_crosshair_overlay()?;
        self.render_pane_overlays()?;
        self.render_slice_scrollbars()?;
        self.render_chrome()?;
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(tab) = &self.patient_tab
            && !self.window_chrome.blocks_patient_tab()
        {
            let record = self.registered.as_ref().and_then(|s| s.patient.as_ref());
            tab.render(&mut self.framebuffer, self.anonymize_overlay, record)?;
        }
        self.observation
            .frame_generations
            .fetch_add(1, Ordering::Relaxed);
        record_state(
            &self.observation,
            self.active_app(),
            self.dpi,
            self.minimized,
        )?;
        Ok(())
    }

    pub(super) fn record_terminal_frame(&self, destroyed: bool) -> Result<()> {
        self.observation
            .destroyed
            .store(destroyed, Ordering::Relaxed);
        let mut final_frame = self
            .observation
            .final_frame
            .lock()
            .map_err(|_| anyhow!("native viewer observation lock was poisoned"))?;
        if final_frame.is_none() {
            *final_frame = Some(self.framebuffer.clone());
        }
        Ok(())
    }
}
