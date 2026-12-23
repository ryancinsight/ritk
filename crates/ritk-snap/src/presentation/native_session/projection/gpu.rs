//! Nonblocking Windows projection requests. Each completed frame is tied
//! to the source allocation, window, color map and volume opacity.
use super::{window_level_for_app, ProjectionKind, ProjectionStatistic, SnapApp};
use crate::render::gpu_volume::{GpuRenderResultRef, GpuVolumeRenderer};
use std::time::{Duration, Instant};

#[derive(Default)]
pub(crate) struct Lane {
    renderer: Option<Box<GpuVolumeRenderer>>,
    started: Option<Instant>,
    ready: bool,
}

impl Lane {
    pub(crate) fn enable(&mut self, renderer: GpuVolumeRenderer) {
        self.renderer = Some(Box::new(renderer));
    }

    pub(crate) fn pending(&self) -> bool {
        self.started.is_some()
    }

    #[cfg(test)]
    pub(crate) fn completed(&self) -> bool {
        self.ready
    }

    pub(crate) fn clear(&mut self) {
        if let Some(renderer) = self.renderer.as_mut() {
            renderer.clear_volume();
        }
        self.started = None;
        self.ready = false;
    }

    // On pending requests the caller clears the old frame, so a pixel from
    // another study or display setting is never presented as current.
    pub(crate) fn render(
        &mut self,
        app: &SnapApp,
        kind: ProjectionKind,
        opacity: f32,
        rgba: Option<&mut Vec<u8>>,
    ) -> Option<[usize; 2]> {
        self.ready = false;
        let renderer = self.renderer.as_mut()?;
        let volume = app.loaded.as_ref()?;
        let window = window_level_for_app(app);
        let result = match kind {
            ProjectionKind::VolumeRender => {
                renderer.render_vr_ref(volume, window, app.colormap, opacity)
            }
            ProjectionKind::Slab(ProjectionStatistic::Maximum) => {
                renderer.render_mip_ref(volume, window, app.colormap)
            }
            ProjectionKind::Slab(_) => {
                self.clear();
                return None;
            }
        };
        let [_, rows, cols] = volume.shape;
        match result {
            GpuRenderResultRef::Ready(image) => {
                if let Some(output) = rgba {
                    output.clear();
                    output.extend_from_slice(image.pixels());
                }
                self.started = None;
                self.ready = true;
            }
            GpuRenderResultRef::Pending => {
                let started = self.started.get_or_insert_with(Instant::now);
                if started.elapsed() >= Duration::from_secs(5) {
                    *self = Self::default();
                    return None;
                }
                if let Some(output) = rgba {
                    output.clear();
                    output.resize(rows * cols * 4, 0);
                }
            }
            GpuRenderResultRef::Unsupported => {
                self.clear();
                return None;
            }
            GpuRenderResultRef::Failed => {
                *self = Self::default();
                return None;
            }
        }
        Some([cols, rows])
    }
}

impl super::super::NativeViewerSession {
    pub(crate) fn release_unused_projection(&mut self) {
        if self.app.loaded.is_none()
            || self.registered.is_some()
            || self.presentation_mode.projection_kind().is_none()
        {
            self.projection_scratch.gpu.clear();
        }
    }

    // Poll on idle event batches without recomposing the three slice panes.
    // The following refresh consumes the exact matching cached frame.
    pub(crate) fn projection_ready(&mut self) -> bool {
        let gpu = &mut self.projection_scratch.gpu;
        if !gpu.pending() || self.minimized {
            return false;
        }
        let Some(kind) = self.presentation_mode.projection_kind() else {
            gpu.clear();
            return false;
        };
        if self.registered.is_some() || self.app.loaded.is_none() {
            gpu.clear();
            return false;
        }
        let opacity = self.window_chrome.volume_opacity();
        let _ = gpu.render(&self.app, kind, opacity, None);
        gpu.ready || !gpu.pending()
    }
}
