//! GPU-accelerated volume MIP and VR rendering via wgpu compute shaders.
//!
//! # Architecture
//!
//! `GpuVolumeRenderer` is the single public entry point. It owns:
//! - A headless `GpuContext` (wgpu device + queue).
//! - Compiled compute pipelines for Maximum Intensity Projection (`mip.wgsl`)
//!   and Volume Rendering (`vr.wgsl`, front-to-back alpha compositing).
//! - A cached volume buffer: the `Arc<Vec<f32>>` pointer is compared across
//!   calls so the volume is re-uploaded only when it changes.
//!   Volumes larger than the device's storage-buffer limits report
//!   `GpuRenderResult::Unsupported` and are rendered by the caller's CPU
//!   path.
//! - Per-pass `GpuFrameCache` holding pre-allocated output and staging GPU
//!   buffers, reused across frames whenever output dimensions are stable.
//!
//! # Rendering passes
//!
//! Internal dispatch logic lives in dedicated sub-modules:
//! - `mip_pass` — MIP dispatch; WL+LUT applied in-shader; packed u32 RGBA output.
//! - `vr_pass` — VR dispatch; packed u32 RGBA output.
//!
//! # Performance
//!
//! - **MIP**: WL normalisation and colormap LUT applied on GPU; zero CPU
//!   post-processing after readback.
//! - **VR**: output packed as u32 RGBA (4 bytes/pixel, vs 16 bytes/pixel
//!   previously); staging buffer 4× smaller; zero CPU conversion.
//! - **Buffer caching**: output and staging buffers are reused across frames
//!   while dimensions are constant (typical medical imaging: fixed viewport).
//! - **Volume upload**: single-channel volumes bypass extraction with a
//!   zero-copy `Arc<Vec<f32>>` slice reference. Multi-channel volumes use
//!   Moirai-parallel extraction of the first channel.
//!
//! # Fallback contract
//!
//! `try_create()` returns `None` when no GPU is available. All callers must
//! fall back to the CPU path in that case.
//!
//! # Platform gate
//!
//! This module is compiled only on non-wasm32 targets. The wasm32 target
//! uses the CPU renderer exclusively.
//!
//! # Differential equivalence invariants
//!
//! For all valid inputs and the Grayscale colormap:
//! ```text
//! ∀ pixel p: |gpu_mip(p) − cpu_mip(p)| ≤ 2 (u8 channel value)
//! ∀ pixel p: |gpu_vr(p) − cpu_vr(p)| ≤ 2 (u8 channel value, premultiplied)
//! ```
//! The ±2 tolerance accounts for f32→u8 rounding (LUT truncation vs round)
//! and pack4x8unorm rounding vs CPU truncation.

use crate::render::RgbaImage;
use crate::render::{GrayscalePresentation, NamedColorMap, WindowLevel};
use iris::color::LookupTable;

pub(crate) mod context;
mod frame_cache;
mod mip_pass;
mod params;
mod renderer;
mod upload;
mod volume_limits;
mod vr_pass;

#[cfg(test)]
#[path = "tests_gpu_volume.rs"]
mod tests;

#[cfg(test)]
#[path = "tests_gpu_volume_render.rs"]
mod tests_gpu_volume_render;

use context::GpuContext;
use frame_cache::GpuFrameCache;

/// Result of one non-blocking GPU projection attempt.
///
/// `Pending` means the request was submitted and the caller must schedule a
/// later frame to collect it. It is distinct from `Unsupported` and `Failed`:
/// those states authorize the caller to use its CPU implementation, while a
/// pending request must not be replaced by a CPU frame before the GPU result
/// is available.
#[must_use]
pub enum GpuRenderResult {
    /// A completed projection image, possibly the previous frame while a new
    /// request is in flight.
    Ready(RgbaImage),
    /// GPU work is still in flight and no completed image is available yet.
    Pending,
    /// The input or device cannot use this GPU projection path.
    Unsupported,
    /// GPU submission or readback failed for this request.
    Failed,
}

/// A non-blocking projection result borrowing the renderer's completed image.
///
/// Unlike [`GpuRenderResult`], this result does not copy the framebuffer.
/// The borrow ends before the renderer can process another request; callers
/// requiring an independently owned frame can use the existing owned API.
#[must_use]
pub enum GpuRenderResultRef<'a> {
    /// Completed image matching the request.
    Ready(&'a RgbaImage),
    /// Work is in flight; retry on a later frame.
    Pending,
    /// The request or device is unsupported.
    Unsupported,
    /// Submission or readback failed.
    Failed,
}

impl GpuRenderResultRef<'_> {
    fn into_owned(self) -> GpuRenderResult {
        match self {
            Self::Ready(image) => GpuRenderResult::Ready(image.clone()),
            Self::Pending => GpuRenderResult::Pending,
            Self::Unsupported => GpuRenderResult::Unsupported,
            Self::Failed => GpuRenderResult::Failed,
        }
    }
}

/// Identity of one GPU projection request.
///
/// The renderer may retain a completed image while another request is in
/// flight. Keeping the input, presentation, and display parameters with that
/// request prevents an old frame from being reported as current after a
/// window/level or colormap change.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::render::gpu_volume) struct ProjectionRequest {
    /// Raw pointer of the shared voxel storage.
    data_ptr: usize,
    /// Spatial volume dimensions.
    shape: [usize; 3],
    /// Bit representation of the window centre.
    center: u64,
    /// Bit representation of the window width.
    width: u64,
    /// Resolved DICOM scalar presentation.
    presentation: GrayscalePresentation,
    /// Selected Iris colormap.
    colormap: NamedColorMap,
    /// Bit representation of the VR opacity scale; zero for MIP.
    alpha_scale: u32,
}

impl ProjectionRequest {
    /// Build a request identity from the current volume and display state.
    pub(in crate::render::gpu_volume) fn new(
        volume: &crate::LoadedVolume,
        wl: WindowLevel,
        presentation: GrayscalePresentation,
        colormap: NamedColorMap,
        alpha_scale: f32,
    ) -> Self {
        Self {
            data_ptr: std::sync::Arc::as_ptr(&volume.data) as usize,
            shape: volume.shape,
            center: wl.center.to_bits(),
            width: wl.width.to_bits(),
            presentation,
            colormap,
            alpha_scale: alpha_scale.to_bits(),
        }
    }
}

/// Build a 256-entry f32 RGBA colormap LUT for GPU upload.
///
/// Entry `i` samples the Iris map at `i / 255.0` and stores the result
/// as `[R, G, B, 1.0]` in f32 ∈ [0, 1]. Stored flat as 256 × 4 = 1 024 f32
/// values for direct upload to the `lut` storage buffer.
///
/// # Invariant
///
/// `lut[i * 4 + channel]` is the Iris sample quantized to u8 and normalized
/// back to f32, preserving the CPU renderer's byte-level contract.
/// `lut[i * 4 + 3]` = `1.0` (unused alpha slot for alignment)
fn build_colormap_lut(colormap: NamedColorMap) -> Vec<f32> {
    let table = LookupTable::<NamedColorMap, 256>::from_map(colormap);
    let mut lut = Vec::with_capacity(256 * 4);
    for color in table.entries() {
        let [red, green, blue, alpha] = color.to_rgba8();
        lut.push(f32::from(red) / super::U8_MAX_F32);
        lut.push(f32::from(green) / super::U8_MAX_F32);
        lut.push(f32::from(blue) / super::U8_MAX_F32);
        lut.push(f32::from(alpha) / super::U8_MAX_F32);
    }
    lut
}

/// In-flight GPU readback awaiting `map_async` completion.
///
/// Produced by `submit_mip_async` / `submit_vr_async`; consumed by the next
/// `render_mip` / `render_vr` call once `device.poll(Poll)` drives the
/// callback to fire.
pub(in crate::render::gpu_volume) struct PendingReadback {
    /// Receiver fired by the `map_async` callback.
    ///
    /// - `Ok(Ok(()))` — GPU done; staging buffer is mapped and safe to read.
    /// - `Ok(Err(_))` — `map_async` failed (device loss, OOM); use CPU output.
    /// - `Err(Disconnected)` — internal error; use CPU output.
    pub(in crate::render::gpu_volume) rx:
        std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>,
    /// Input and display state used to encode this readback.
    pub(in crate::render::gpu_volume) request: ProjectionRequest,
}

/// GPU-accelerated MIP and VR volume renderer with non-blocking async readback.
///
/// Owns a wgpu device, queue, compiled compute pipelines for MIP and VR, and
/// per-pass frame caches that hold pre-allocated GPU output, staging, params,
/// and LUT buffers reused across frames while output dimensions are stable.
///
/// # Async readback model
///
/// Each `render_mip` / `render_vr` call:
/// 1. Calls `device.poll(Poll)` — non-blocking; fires any completed callbacks.
/// 2. If a pending readback is complete, collects the result into `*_last`.
/// 3. If no readback is in-flight, submits new GPU work and registers
///    `map_async` (stores `PendingReadback`).
/// 4. Returns `GpuRenderResult::Ready` for the last completed frame matching
///    the request, or `GpuRenderResult::Pending` before that frame completes.
///
/// This decouples GPU execution from CPU readback: the render thread is never
/// blocked waiting for the GPU. One-frame display latency is acceptable for
/// interactive medical visualization.
pub struct GpuVolumeRenderer {
    pub(in crate::render::gpu_volume) ctx: GpuContext,
    pub(in crate::render::gpu_volume) mip_pipeline: wgpu::ComputePipeline,
    pub(in crate::render::gpu_volume) mip_bgl: wgpu::BindGroupLayout,
    pub(in crate::render::gpu_volume) vr_pipeline: wgpu::ComputePipeline,
    pub(in crate::render::gpu_volume) vr_bgl: wgpu::BindGroupLayout,
    /// Cached GPU storage buffer for the scalar volume (first channel only).
    pub(in crate::render::gpu_volume) vol_buffer: Option<wgpu::Buffer>,
    /// Shape `[depth, rows, cols]` of the currently cached volume.
    pub(in crate::render::gpu_volume) vol_size: Option<[usize; 3]>,
    /// Weak identity prevents address reuse without keeping voxel data alive.
    pub(in crate::render::gpu_volume) vol_data: std::sync::Weak<Vec<f32>>,
    /// Cached output, staging, params, and LUT buffers for the MIP pass.
    pub(in crate::render::gpu_volume) mip_cache: Option<GpuFrameCache>,
    /// Cached output, staging, params, and LUT buffers for the VR pass.
    pub(in crate::render::gpu_volume) vr_cache: Option<GpuFrameCache>,
    /// In-flight MIP readback awaiting GPU completion.
    pub(in crate::render::gpu_volume) mip_pending: Option<PendingReadback>,
    /// Last successfully collected MIP frame; `None` before any frame completes.
    pub(in crate::render::gpu_volume) mip_last: Option<RgbaImage>,
    /// Request identity that produced `mip_last`.
    pub(in crate::render::gpu_volume) mip_last_request: Option<ProjectionRequest>,
    /// In-flight VR readback awaiting GPU completion.
    pub(in crate::render::gpu_volume) vr_pending: Option<PendingReadback>,
    /// Last successfully collected VR frame; `None` before any frame completes.
    pub(in crate::render::gpu_volume) vr_last: Option<RgbaImage>,
    /// Request identity that produced `vr_last`.
    pub(in crate::render::gpu_volume) vr_last_request: Option<ProjectionRequest>,
}
