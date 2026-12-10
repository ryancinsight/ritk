//! `GpuVolumeRenderer` implementation — pipeline creation, volume upload, MIP/VR render.
//!
//! This file holds the `impl GpuVolumeRenderer` block. The struct definition,
//! `PendingReadback`, and `build_colormap_lut` live in [`super`] so that the
//! sub-modules (`mip_pass`, `vr_pass`) can reference them via `super::`.

use egui::ColorImage;

use crate::render::{GrayscalePresentation, NamedColorMap, WindowLevel};
use crate::LoadedVolume;

use super::context::GpuContext;
use super::frame_cache::GpuFrameCache;
use super::mip_pass::submit_mip_async;
use super::vr_pass::submit_vr_async;
use super::PendingReadback;
use super::{GpuRenderResult, GpuVolumeRenderer, ProjectionRequest};

fn ready_or_pending(last: Option<&ColorImage>) -> GpuRenderResult {
    last.map_or(GpuRenderResult::Pending, |image| {
        GpuRenderResult::Ready(image.clone())
    })
}

impl GpuVolumeRenderer {
    /// Attempt to create a GPU renderer.
    ///
    /// Initializes a headless wgpu context and compiles the MIP and VR compute
    /// shaders. Returns `None` when no suitable GPU is available (headless CI,
    /// VM without compute support, or driver error).
    pub fn try_create() -> Option<Self> {
        let (device, queue) = super::context::get_shared_device_queue()?;
        Some(Self::with_device(device, queue))
    }

    /// Build volume pipelines on an existing compute device and its queue.
    pub fn with_device(device: wgpu::Device, queue: wgpu::Queue) -> Self {
        let ctx = GpuContext { device, queue };

        // ── MIP pipeline ──────────────────────────────────────────────────────
        let mip_shader = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("gpu_mip_shader"),
                source: wgpu::ShaderSource::Wgsl(include_str!("mip.wgsl").into()),
            });

        let mip_bgl = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("gpu_mip_bgl"),
                entries: &[
                    // binding 0: volume data (storage, read-only)
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    // binding 1: mip_out (storage, read-write, packed u32 RGBA)
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    // binding 2: RenderParams uniform (32 bytes: shape + WL)
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    // binding 3: colormap LUT (storage, read-only, 256 × 4 f32)
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

        let mip_pl = ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("gpu_mip_pl"),
                bind_group_layouts: &[Some(&mip_bgl)],
                immediate_size: 0,
            });

        let mip_pipeline = ctx
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                cache: None,
                label: Some("gpu_mip_pipeline"),
                layout: Some(&mip_pl),
                module: &mip_shader,
                entry_point: Some("mip_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            });

        // ── VR pipeline ───────────────────────────────────────────────────────
        let vr_shader = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("gpu_vr_shader"),
                source: wgpu::ShaderSource::Wgsl(include_str!("vr.wgsl").into()),
            });

        let vr_bgl = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("gpu_vr_bgl"),
                entries: &[
                    // binding 0: volume data (storage, read-only)
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    // binding 1: output packed u32 RGBA buffer (storage, read-write)
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    // binding 2: VrParams uniform
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    // binding 3: colormap LUT (storage, read-only)
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

        let vr_pl = ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("gpu_vr_pl"),
                bind_group_layouts: &[Some(&vr_bgl)],
                immediate_size: 0,
            });

        let vr_pipeline = ctx
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                cache: None,
                label: Some("gpu_vr_pipeline"),
                layout: Some(&vr_pl),
                module: &vr_shader,
                entry_point: Some("vr_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            });

        Self {
            ctx,
            mip_pipeline,
            mip_bgl,
            vr_pipeline,
            vr_bgl,
            vol_buffer: None,
            vol_size: None,
            vol_data_ptr: None,
            mip_cache: None,
            vr_cache: None,
            mip_pending: None,
            mip_last: None,
            mip_last_request: None,
            vr_pending: None,
            vr_last: None,
            vr_last_request: None,
        }
    }

    /// Render a Maximum Intensity Projection (MIP) of `volume` on the GPU.
    ///
    /// WL normalisation and colormap are applied entirely on the GPU.
    /// Buffers are reused from `mip_cache` when dimensions are unchanged.
    ///
    /// # Async readback behaviour
    ///
    /// - Returns [`GpuRenderResult::Pending`] on the first call (work
    ///   submitted, no result yet).
    /// - Subsequent calls return [`GpuRenderResult::Ready`] with the last
    ///   completed frame while the GPU works on the current one (1-frame
    ///   display latency).
    /// - The calling thread is never blocked waiting for the GPU.
    ///
    /// Returns [`GpuRenderResult::Unsupported`] when the input or device cannot
    /// use this path and [`GpuRenderResult::Failed`] when GPU submission or
    /// readback fails. Callers use the CPU path only for those terminal states;
    /// [`GpuRenderResult::Pending`] keeps the projection dirty for a later
    /// frame.
    pub(crate) fn render_mip(
        &mut self,
        volume: &LoadedVolume,
        wl: WindowLevel,
        colormap: NamedColorMap,
    ) -> GpuRenderResult {
        if volume.channels != 1 {
            tracing::error!(
                channels = volume.channels,
                "GPU MIP requires a scalar volume"
            );
            return GpuRenderResult::Unsupported;
        }
        let presentation = match GrayscalePresentation::for_volume(volume) {
            Ok(presentation) => presentation,
            Err(error) => {
                tracing::error!(%error, "invalid DICOM grayscale presentation metadata");
                return GpuRenderResult::Unsupported;
            }
        };
        let request = ProjectionRequest::new(volume, wl, presentation, colormap, 0.0);
        if !self.ensure_volume_uploaded(volume) {
            return GpuRenderResult::Unsupported;
        }

        if self
            .mip_pending
            .as_ref()
            .is_some_and(|pending| pending.request != request)
        {
            // The staging buffer may still be mapped by the abandoned
            // callback; dropping the complete frame cache unmaps it before a
            // new request can reuse the buffer.
            self.mip_pending = None;
            self.mip_last = None;
            self.mip_last_request = None;
            self.mip_cache = None;
        } else if self
            .mip_last_request
            .is_some_and(|last_request| last_request != request)
        {
            self.mip_last = None;
            self.mip_last_request = None;
        }
        let [_, rows, cols] = volume.shape;

        // Viewport resize: cancel pending readback and reallocate all buffers.
        // mip_last is also cleared because the cached image has wrong dimensions.
        if self
            .mip_cache
            .as_ref()
            .is_none_or(|c| c.rows != rows || c.cols != cols)
        {
            self.mip_pending = None;
            self.mip_last = None;
            self.mip_last_request = None;
            self.mip_cache = Some(GpuFrameCache::new(&self.ctx.device, rows, cols, 4));
        }

        // Non-blocking GPU poll: drives map_async callbacks for any completed work.
        if self.ctx.device.poll(wgpu::PollType::Poll).is_err() {
            return GpuRenderResult::Failed;
        }

        // Collect any completed readback.
        if let Some(pending) = self.mip_pending.take() {
            match pending.rx.try_recv() {
                Ok(Ok(())) => {
                    // GPU finished — read the mapped staging buffer.
                    let img = {
                        let cache = self
                            .mip_cache
                            .as_ref()
                            .expect("infallible: validated precondition");
                        crate::render::read_mapped_rgba(
                            &cache.staging_buf,
                            [pending.cols, pending.rows],
                        )
                    };
                    let Some(img) = img else {
                        self.mip_cache = None;
                        return GpuRenderResult::Failed;
                    };
                    self.mip_last = Some(img);
                    self.mip_last_request = Some(pending.request);
                    // mip_pending remains None; new work submitted below.
                }
                Ok(Err(e)) => {
                    // A failed readback cannot produce a trustworthy frame.
                    tracing::warn!(?e, "MIP map_async failed; caller must use CPU rendering");
                    return GpuRenderResult::Failed;
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    tracing::warn!("MIP readback channel disconnected unexpectedly");
                    return GpuRenderResult::Failed;
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {
                    // GPU still executing — restore pending, return cached frame.
                    self.mip_pending = Some(pending);
                    return ready_or_pending(self.mip_last.as_ref());
                }
            }
        }

        // Submit new GPU work (only when no readback is in-flight).
        let Some(vol_buf) = &self.vol_buffer else {
            return GpuRenderResult::Failed;
        };
        let rx = {
            let cache = self
                .mip_cache
                .as_ref()
                .expect("infallible: validated precondition");
            submit_mip_async(
                &self.ctx,
                &self.mip_pipeline,
                &self.mip_bgl,
                vol_buf,
                cache,
                volume.shape,
                wl,
                presentation,
                colormap,
            )
        };
        self.mip_pending = Some(PendingReadback {
            rx,
            rows,
            cols,
            request,
        });

        ready_or_pending(self.mip_last.as_ref())
    }

    /// Render a Volume Rendering (VR) projection via front-to-back alpha
    /// compositing on the GPU.
    ///
    /// `alpha_scale` controls per-voxel opacity contribution. The canonical
    /// value used by the application is `0.06`.
    ///
    /// # Async readback behaviour
    ///
    /// Same 1-frame latency model as `render_mip`. Returns
    /// [`GpuRenderResult::Pending`] on the first call; subsequent calls return
    /// the last completed frame as [`GpuRenderResult::Ready`].
    ///
    /// Returns [`GpuRenderResult::Unsupported`] for an unsupported input or
    /// device and [`GpuRenderResult::Failed`] after a GPU submission/readback
    /// error.
    pub(crate) fn render_vr(
        &mut self,
        volume: &LoadedVolume,
        wl: WindowLevel,
        colormap: NamedColorMap,
        alpha_scale: f32,
    ) -> GpuRenderResult {
        if volume.channels != 1 {
            tracing::error!(
                channels = volume.channels,
                "GPU VR requires a scalar volume"
            );
            return GpuRenderResult::Unsupported;
        }
        let presentation = match GrayscalePresentation::for_volume(volume) {
            Ok(presentation) => presentation,
            Err(error) => {
                tracing::error!(%error, "invalid DICOM grayscale presentation metadata");
                return GpuRenderResult::Unsupported;
            }
        };
        let request = ProjectionRequest::new(volume, wl, presentation, colormap, alpha_scale);
        if !self.ensure_volume_uploaded(volume) {
            return GpuRenderResult::Unsupported;
        }

        if self
            .vr_pending
            .as_ref()
            .is_some_and(|pending| pending.request != request)
        {
            self.vr_pending = None;
            self.vr_last = None;
            self.vr_last_request = None;
            self.vr_cache = None;
        } else if self
            .vr_last_request
            .is_some_and(|last_request| last_request != request)
        {
            self.vr_last = None;
            self.vr_last_request = None;
        }
        let [_, rows, cols] = volume.shape;

        // Viewport resize: cancel pending readback and reallocate all buffers.
        if self
            .vr_cache
            .as_ref()
            .is_none_or(|c| c.rows != rows || c.cols != cols)
        {
            self.vr_pending = None;
            self.vr_last = None;
            self.vr_last_request = None;
            self.vr_cache = Some(GpuFrameCache::new(&self.ctx.device, rows, cols, 4));
        }

        // Non-blocking GPU poll.
        if self.ctx.device.poll(wgpu::PollType::Poll).is_err() {
            return GpuRenderResult::Failed;
        }

        // Collect any completed readback.
        if let Some(pending) = self.vr_pending.take() {
            match pending.rx.try_recv() {
                Ok(Ok(())) => {
                    let img = {
                        let cache = self
                            .vr_cache
                            .as_ref()
                            .expect("infallible: validated precondition");
                        crate::render::read_mapped_rgba(
                            &cache.staging_buf,
                            [pending.cols, pending.rows],
                        )
                    };
                    let Some(img) = img else {
                        self.vr_cache = None;
                        return GpuRenderResult::Failed;
                    };
                    self.vr_last = Some(img);
                    self.vr_last_request = Some(pending.request);
                }
                Ok(Err(e)) => {
                    tracing::warn!(?e, "VR map_async failed; caller must use CPU rendering");
                    return GpuRenderResult::Failed;
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    tracing::warn!("VR readback channel disconnected unexpectedly");
                    return GpuRenderResult::Failed;
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {
                    self.vr_pending = Some(pending);
                    return ready_or_pending(self.vr_last.as_ref());
                }
            }
        }

        // Submit new GPU work.
        let Some(vol_buf) = &self.vol_buffer else {
            return GpuRenderResult::Failed;
        };
        let rx = {
            let cache = self
                .vr_cache
                .as_ref()
                .expect("infallible: validated precondition");
            submit_vr_async(
                &self.ctx,
                &self.vr_pipeline,
                &self.vr_bgl,
                vol_buf,
                cache,
                volume.shape,
                wl,
                presentation,
                colormap,
                alpha_scale,
            )
        };
        self.vr_pending = Some(PendingReadback {
            rx,
            rows,
            cols,
            request,
        });

        ready_or_pending(self.vr_last.as_ref())
    }
}
