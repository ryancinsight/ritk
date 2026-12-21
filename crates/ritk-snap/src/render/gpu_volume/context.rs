//! wgpu device + queue initialization for headless GPU compute.
//!
//! `get_shared_device_queue()` acquires a wgpu adapter and device suitable for
//! compute work on native targets. Returns `None` when no compatible GPU is
//! available (headless CI, VM without compute, or driver error).
//!
//! # Contract
//!
//! - Does not require a window surface (headless compute only).
//! - Uses `pollster::block_on` for synchronous init.
//! - The resulting device supports `BufferBindingType::Storage` (base wgpu
//!   feature set, no additional features required).

use std::sync::OnceLock;
use wgpu::{Device, InstanceDescriptor, Queue, RequestAdapterOptions};

static SHARED_DEVICE_QUEUE: OnceLock<Option<(Device, Queue)>> = OnceLock::new();

/// Fetch the shared global `wgpu::Device` and `wgpu::Queue` pair, initializing
/// them once on the first call. Subsequent calls reuse the same device context
/// to avoid driver resource limits and access violations.
pub(crate) fn get_shared_device_queue() -> Option<(Device, Queue)> {
    SHARED_DEVICE_QUEUE
        .get_or_init(|| {
            pollster::block_on(async {
                let backends = match std::env::var("WGPU_BACKEND").as_deref() {
                    Ok("dx12") => wgpu::Backends::DX12,
                    Ok("vulkan") => wgpu::Backends::VULKAN,
                    Ok("metal") => wgpu::Backends::METAL,
                    Ok("gl") => wgpu::Backends::GL,
                    Ok("browser") => wgpu::Backends::BROWSER_WEBGPU,
                    _ => wgpu::Backends::all(),
                };
                let instance = wgpu::Instance::new(InstanceDescriptor {
                    backends,
                    ..InstanceDescriptor::new_without_display_handle()
                });
                let adapter = instance
                    .request_adapter(&RequestAdapterOptions {
                        power_preference: wgpu::PowerPreference::HighPerformance,
                        compatible_surface: None,
                        ..Default::default()
                    })
                    .await
                    .ok()?;
                #[cfg(test)]
                if let Some(path) = std::env::var_os("RITK_REQUIRE_NVIDIA") {
                    let info = adapter.get_info();
                    assert_eq!(info.vendor, 0x10de);
                    assert_eq!(info.device_type, wgpu::DeviceType::DiscreteGpu);
                    assert_eq!(info.backend, wgpu::Backend::Vulkan);
                    std::fs::write(path, format!("projection_adapter={info:?}\n"))
                        .expect("record selected Vulkan adapter");
                }
                let (device, queue) = adapter
                    .request_device(&wgpu::DeviceDescriptor::default())
                    .await
                    .ok()?;
                Some((device, queue))
            })
        })
        .clone()
}

/// Owned wgpu device and queue for GPU compute operations.
#[derive(Clone)]
pub(super) struct GpuContext {
    pub device: Device,
    pub queue: Queue,
}
