//! Install a verified registered subject without reopening source files or
//! publishing partial state. The primary app is the navigation reference only.

use super::frame::{self, RenderedView};
use super::projection::RenderedProjection;
use super::registered_controls::RegisteredControls;
use super::session::NativeViewerSession;
use crate::app::SnapApp;
use crate::launch::{NativePresentationMode, NativePresentationSelection};
use crate::presentation::PresentationFrame;
use crate::render::registered_slice::{RegisteredViewer, RegisteredViewport};
use crate::render::{FrameRenderScratch, NamedColorMap, ProjectionKind, RegisteredSurfaceScene};
use crate::tools::{interaction::ViewportOffset, kind::ToolKind};
use crate::ui::ViewTransform;
use anyhow::{ensure, Context, Result};
use std::{path::Path, sync::Arc};

pub(super) struct RegisteredState {
    pub(super) patient: Option<(String, u64)>,
    pub(super) model: RegisteredViewer,
    pub(super) controls: RegisteredControls,
    prior_mode: NativePresentationSelection,
    pub(super) surface: Option<RegisteredSurfaceScene>,
    pub(super) camera: [f64; 2],
    // At most one additional 512×512 RGBA frame, owned by this subject.
    previous_surface: Option<([f64; 2], RenderedProjection)>,
    // Drop all retained orientation buffers with the admitted subject.
    orientation: [FrameRenderScratch; 3],
    pane_keys: [Option<PaneRenderKey>; 3],
}

/// A cache key is valid only within this admitted subject. Navigation that
/// affects composition alone (pan, zoom, chrome, camera) is deliberately absent.
#[derive(Clone, Copy, PartialEq)]
struct PaneRenderKey {
    axis: usize,
    sampled: usize,
    slice_info: (usize, usize),
    viewport: RegisteredViewport,
    window_bits: [u64; 2],
    colormap: NamedColorMap,
    pet_map: NamedColorMap,
    transform: ViewTransform,
}

impl RegisteredState {
    /// Retain the existing frame only if every registered slice-render input
    /// still matches. Subject admission creates a fresh state and empty keys.
    pub(super) fn refresh_views(
        &mut self,
        app: &SnapApp,
        axes: [usize; 3],
        views: &mut [RenderedView; 3],
    ) -> Result<usize> {
        let window = frame::window_level_for_app(app);
        let mut rendered = 0;
        for (pane, (axis, view)) in axes.into_iter().zip(views.iter_mut()).enumerate() {
            let key = PaneRenderKey {
                axis,
                sampled: app.displayed_plane(axis),
                slice_info: app.axis_slice_info(axis),
                viewport: *self
                    .model
                    .viewport(pane)
                    .context("missing registered pane")?,
                window_bits: [window.center.to_bits(), window.width.to_bits()],
                colormap: app.colormap,
                pet_map: self.model.pet_maps[pane],
                transform: app.view_transform,
            };
            if view.registered && self.pane_keys[pane] == Some(key) {
                continue;
            }
            // A failed render never certifies either the old or new pixels.
            self.pane_keys[pane] = None;
            frame::render_registered_view_into(
                app,
                &self.model,
                pane,
                axis,
                view,
                &mut self.orientation[pane],
            )?;
            self.pane_keys[pane] = Some(key);
            rendered += 1;
        }
        Ok(rendered)
    }
}

pub(super) fn manifest_path(path: &Path) -> bool {
    path.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
}

pub(super) fn navigation_tool(tool: ToolKind) -> bool {
    matches!(
        tool,
        ToolKind::Pan | ToolKind::Zoom | ToolKind::WindowLevel | ToolKind::Crosshair
    )
}

pub(super) type PreparedRegistered = (
    SnapApp,
    RegisteredState,
    Option<RenderedProjection>,
    [RenderedView; 3],
);

pub(super) fn prepare(
    path: &Path,
    prior_mode: NativePresentationSelection,
) -> Result<PreparedRegistered> {
    let model = RegisteredViewer::open(path)?;
    let workspace = model.workspace();
    let snapshot = workspace.snapshot();
    let mut app = SnapApp::default();
    app.load_volume(
        workspace.primary().clone(),
        "Registered workspace (read-only labels; reference-grid navigation)".to_owned(),
    );
    app.set_slice_for_axis(0, snapshot.viewer_state.slice_index);
    app.set_slice_for_axis(1, snapshot.coronal_slice);
    app.set_slice_for_axis(2, snapshot.sagittal_slice);
    if let Some(window) = snapshot.viewer_state.window {
        app.assign_user_window(window);
    }
    app.colormap = snapshot.colormap;
    app.axis = snapshot.axis.min(2);
    app.select_tool(if navigation_tool(snapshot.active_tool) {
        snapshot.active_tool
    } else {
        ToolKind::Pan
    });
    app.show_overlay = snapshot.show_overlay;
    app.show_crosshair = snapshot.show_crosshair;
    app.show_graphic_overlays = false;
    ensure!(
        snapshot.pan_offset.iter().all(|value| value.is_finite())
            && snapshot.zoom.is_finite()
            && snapshot.cine_fps.is_finite(),
        "non-finite registered viewer navigation state"
    );
    app.pan_offset = ViewportOffset::new(snapshot.pan_offset[0], snapshot.pan_offset[1]);
    app.zoom = snapshot
        .zoom
        .clamp(crate::ui::zoom::MIN_ZOOM, crate::ui::zoom::MAX_ZOOM);
    // The admitted snapshot retains annotations; do not install them in the
    // navigation app where selection tools could modify them or show ROI values
    // belonging to a different displayed modality.
    // Playback is intentionally paused after restoring a subject.
    app.cine.restore(false, snapshot.cine_fps);
    let camera = super::registered_controls::SurfacePreset::Home.angles();
    let surface = match RegisteredSurfaceScene::from_workspace(workspace) {
        Ok(scene) if !scene.is_empty() => Some(scene),
        Ok(_) => None,
        Err(error) => {
            app.status_message =
                format!("Registered subject restored; surface preview unavailable: {error:#}");
            None
        }
    };
    let projection = surface
        .as_ref()
        .map(|scene| render_surface(scene, camera))
        .transpose()?;
    // Stage the actual native views before publishing the subject. Their keys
    // travel with the frames, so the first refresh need not render them twice.
    let mut state = RegisteredState {
        patient: None,
        controls: RegisteredControls::for_subject(&model),
        model,
        prior_mode,
        surface,
        camera,
        previous_surface: None,
        orientation: std::array::from_fn(|_| FrameRenderScratch::default()),
        pane_keys: [None; 3],
    };
    let mut views = frame::empty_orthogonal_views()?;
    state.refresh_views(&app, [0, 1, 2], &mut views)?;
    Ok((app, state, projection, views))
}

fn render_surface(scene: &RegisteredSurfaceScene, camera: [f64; 2]) -> Result<RenderedProjection> {
    let image = scene.render(512, 512, camera[0], camera[1])?;
    let mut frame = PresentationFrame::from_rgba_image(image)?;
    // The mesh renderer emits transparent black outside opaque triangles.
    // Keep the native pane black even on hosts that composite over white.
    for pixel in frame.rgba_mut().chunks_exact_mut(4) {
        pixel[3] = 255;
    }
    Ok(RenderedProjection {
        frame,
        kind: ProjectionKind::VolumeRender,
        registered_surface: true,
    })
}

impl NativeViewerSession {
    pub(super) fn rotate_registered_surface(&mut self, azimuth: i8, elevation: i8) -> Result<bool> {
        let Some(state) = self.registered.as_ref() else {
            return Ok(false);
        };
        // Keep a pole preset fixed during azimuth changes. Ordinary orbit
        // steps retain their existing 85-degree limit.
        let current = state.camera[1];
        let next = current + f64::from(elevation) * 15.;
        let elevation = if current.abs() == 90. && current.signum() * next >= 90. {
            current
        } else {
            next.clamp(-85., 85.)
        };
        let camera = [
            (state.camera[0] + f64::from(azimuth) * 15.).rem_euclid(360.),
            elevation,
        ];
        self.set_registered_camera(camera)
    }

    pub(super) fn set_registered_camera(&mut self, camera: [f64; 2]) -> Result<bool> {
        let Some(state) = self.registered.as_mut() else {
            return Ok(false);
        };
        let Some(scene) = state.surface.as_ref() else {
            return Ok(false);
        };
        if camera == state.camera
            && self
                .projection
                .as_ref()
                .is_some_and(|projection| projection.registered_surface)
        {
            return Ok(false);
        }
        let projection = if let Some((_, projection)) = state
            .previous_surface
            .take_if(|(cached_camera, _)| *cached_camera == camera)
        {
            projection
        } else {
            // On failure the current camera, frame and prior cache stay intact.
            render_surface(scene, camera)?
        };
        state.previous_surface = self
            .projection
            .replace(projection)
            .filter(|previous| previous.registered_surface)
            .map(|previous| (state.camera, previous));
        state.camera = camera;
        Ok(true)
    }

    pub(super) fn open_registered_path(&mut self, path: &Path) -> Result<()> {
        ensure!(
            manifest_path(path),
            "registered workspace selection requires a JSON manifest"
        );
        let prior_mode = self
            .registered
            .as_ref()
            .map_or(self.presentation_mode, |s| s.prior_mode);
        // Finish every admission and surface preparation before replacing the
        // displayed subject or cancelling its background work.
        let (app, state, projection, views) = prepare(path, prior_mode)?;
        self.cancel_study_open();
        self.cancel_series_loads();
        self.registration = None;
        self.end_held_gestures();
        self.app = app;
        self.series_browser = None;
        self.primary_series_index = None;
        self.study_root = None;
        self.invalidate_export();
        self.reset_comparison();
        self.install_registered(state, projection, views);
        Ok(())
    }

    pub(super) fn install_registered(
        &mut self,
        state: RegisteredState,
        projection: Option<RenderedProjection>,
        views: [RenderedView; 3],
    ) {
        self.presentation_mode = NativePresentationSelection::Fixed(if projection.is_some() {
            NativePresentationMode::OrthogonalWithVr
        } else {
            NativePresentationMode::Orthogonal
        });
        self.projection = projection;
        self.views = views;
        self.registered = Some(state);
    }

    pub(super) fn clear_registered(&mut self) {
        if let Some(state) = self.registered.take() {
            self.presentation_mode = state.prior_mode;
            self.projection = None;
        }
    }

    /// A reference volume replacement must never retain the previous
    /// subject's canonical labels or surface overlay.
    pub(super) fn guard_registered_source(&mut self) {
        let stale = self.registered.as_ref().is_some_and(|state| {
            let original = state.model.workspace().primary();
            self.app.loaded.as_ref().is_none_or(|loaded| {
                !Arc::ptr_eq(&loaded.data, &original.data)
                    || loaded.shape != original.shape
                    || loaded.spacing != original.spacing
                    || loaded.origin != original.origin
                    || loaded.direction != original.direction
            })
        });
        if stale {
            self.clear_registered();
        }
    }
}

#[cfg(test)]
#[path = "tests_registered_cache.rs"]
mod tests_cache;

#[cfg(test)]
#[path = "tests_registered_surface_cache.rs"]
mod tests_surface_cache;
