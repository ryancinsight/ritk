//! Rendering pipeline for medical image display.
//!
//! This module owns the sub-systems needed to convert raw voxel data into
//! pixels ready for GPU upload:
//!
//! - [`NamedColorMap`] — Iris-owned normalized intensity-to-RGBA mappings.
//! - `fusion` — primary/secondary fused compare rendering (compatibility shell).
//! - [`grayscale`] — DICOM scalar presentation semantics.
//! - [`slice_render`] — 2-D slice extraction and pixel-buffer assembly.
//! - [`histogram`] — voxel intensity histogram computation SSOT.
//! - `mip_vr` — multi-resolution image rendering.

#[cfg(all(not(target_arch = "wasm32"), feature = "eframe-shell"))]
pub mod buffer_pool;
#[cfg(feature = "eframe-shell")]
pub mod fusion;
#[cfg(all(not(target_arch = "wasm32"), feature = "eframe-shell"))]
pub mod gpu_mesh;
#[cfg(all(not(target_arch = "wasm32"), feature = "eframe-shell"))]
pub mod gpu_volume;
pub mod grayscale;
pub mod histogram;
pub mod mesh_render;
pub mod mip_vr;
pub mod projection_kind;
pub mod reslice;
pub mod slab;
pub mod slice_render;

#[cfg(all(not(target_arch = "wasm32"), feature = "eframe-shell"))]
pub(crate) use buffer_pool::RenderBufferPool;
/// Maximum value of a u8 pixel component as f32, used for normalizing to [0, 1].
pub(crate) const U8_MAX_F32: f32 = 255.0;
#[cfg(feature = "eframe-shell")]
pub use fusion::{render_fused_slice, secondary_slice_for_primary, FusedSliceParams, FusionError};
#[cfg(all(not(target_arch = "wasm32"), feature = "eframe-shell"))]
pub use gpu_mesh::{GpuMeshRenderer, MeshRenderConfig, SsaoConfig};
pub(crate) use grayscale::map_scalar_value;
pub use grayscale::{
    FileWindow, GrayscalePresentation, GrayscalePresentationError, PositiveF32, VoiLutFunction,
    WindowLevel,
};
pub use histogram::{compute_histogram, histogram_bin_center, histogram_peak_count, Histogram};
pub use iris::color::NamedColorMap;
pub use mesh_render::{DirectionalLight, MeshCamera, MeshRenderer, PhongMaterial};
#[cfg(all(windows, not(target_arch = "wasm32"), test))]
pub(crate) use mip_vr::render_mip_axial_rgba;
#[cfg(any(windows, target_arch = "wasm32"))]
pub(crate) use mip_vr::render_mip_axial_rgba_into;
#[cfg(all(windows, not(target_arch = "wasm32"), test))]
pub(crate) use mip_vr::render_vr_axial_rgba;
#[cfg(any(windows, target_arch = "wasm32"))]
pub(crate) use mip_vr::render_vr_axial_rgba_into;
#[cfg(all(not(target_arch = "wasm32"), feature = "eframe-shell"))]
pub use mip_vr::{render_mip_axial, render_vr_axial};
pub use projection_kind::ProjectionKind;
pub use reslice::{
    PatientPlaneProjection, PixelMappingError, ResliceError, ResliceInterpolation,
    ResliceOrientation, ResliceOrientationError, ResliceOutput, ReslicePlane,
};
pub use slab::{ProjectionPlane, ProjectionStatistic, SlabProjection, SlabProjectionError};
pub(crate) use slice_render::FrameRenderScratch;
#[cfg(all(not(target_arch = "wasm32"), any(feature = "eframe-shell", test)))]
pub(crate) use slice_render::RgbaImage;
pub use slice_render::SliceRenderer;

#[cfg(test)]
#[path = "tests_colormap.rs"]
mod tests_colormap;

/// Copy a completed packed RGBA readback directly into the viewer image.
#[cfg(all(not(target_arch = "wasm32"), feature = "eframe-shell"))]
fn read_mapped_rgba(buffer: &wgpu::Buffer, size: [usize; 2]) -> Option<egui::ColorImage> {
    let bytes = buffer.slice(..).get_mapped_range().ok()?;
    let image = egui::ColorImage::from_rgba_unmultiplied(size, &bytes);
    drop(bytes);
    buffer.unmap();
    Some(image)
}

/// Copy a completed packed premultiplied-RGBA readback (front-to-back volume
/// compositing output) into the viewer image without re-applying alpha.
#[cfg(all(not(target_arch = "wasm32"), feature = "eframe-shell"))]
fn read_mapped_premultiplied_rgba(
    buffer: &wgpu::Buffer,
    size: [usize; 2],
) -> Option<egui::ColorImage> {
    let bytes = buffer.slice(..).get_mapped_range().ok()?;
    let image = egui::ColorImage::from_rgba_premultiplied(size, &bytes);
    drop(bytes);
    buffer.unmap();
    Some(image)
}
