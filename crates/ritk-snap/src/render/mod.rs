//! Rendering pipeline for medical image display.
//!
//! This module owns the sub-systems needed to convert raw voxel data into
//! pixels ready for GPU upload:
//!
//! - [`NamedColorMap`] — Iris-owned normalized intensity-to-RGBA mappings.
//! - `fusion` — primary/secondary fused compare rendering.
//! - [`grayscale`] — DICOM scalar presentation semantics.
//! - [`slice_render`] — 2-D slice extraction and pixel-buffer assembly.
//! - [`histogram`] — voxel intensity histogram computation SSOT.
//! - `mip_vr` — multi-resolution image rendering.

pub mod fusion;
#[cfg(any(windows, test))]
pub mod gpu_mesh;
#[cfg(any(windows, test))]
pub mod gpu_volume;

pub mod grayscale;
pub mod histogram;
pub mod mesh_render;
pub mod mip_vr;
pub mod projection_kind;
#[cfg(not(target_arch = "wasm32"))]
pub mod registered_slice;
#[cfg(not(target_arch = "wasm32"))]
pub mod registered_surface;
#[cfg(not(target_arch = "wasm32"))]
pub use registered_surface::RegisteredSurfaceScene;
pub mod reslice;
pub mod slab;
pub mod slice_render;

/// Maximum value of a u8 pixel component as f32, used for normalizing to [0, 1].
pub(crate) const U8_MAX_F32: f32 = 255.0;

pub use fusion::{
    overlay_pet_slice, render_fused_slice, secondary_slice_for_primary, FusedSliceParams,
    FusionError,
};
#[cfg(any(windows, test))]
pub use gpu_mesh::{GpuMeshRenderer, MeshRenderConfig, SsaoConfig};
pub(crate) use grayscale::map_scalar_value;
pub use grayscale::{
    FileWindow, GrayscalePresentation, GrayscalePresentationError, PositiveF32, VoiLutFunction,
    WindowLevel,
};
pub use histogram::{compute_histogram, histogram_bin_center, histogram_peak_count, Histogram};
pub use iris::color::NamedColorMap;
pub use mesh_render::{DirectionalLight, MeshCamera, MeshRenderer, PhongMaterial};
#[cfg(all(not(target_arch = "wasm32"), test))]
pub(crate) use mip_vr::render_mip_axial_rgba;
pub(crate) use mip_vr::render_mip_axial_rgba_into;
#[cfg(all(not(target_arch = "wasm32"), test))]
pub(crate) use mip_vr::render_vr_axial_rgba;
pub(crate) use mip_vr::render_vr_axial_rgba_into;

pub use projection_kind::ProjectionKind;
pub use reslice::{
    PatientPlaneProjection, PixelMappingError, ResliceError, ResliceInterpolation,
    ResliceOrientation, ResliceOrientationError, ResliceOutput, ReslicePlane,
};
pub use slab::{ProjectionPlane, ProjectionStatistic, SlabProjection, SlabProjectionError};
pub(crate) use slice_render::FrameRenderScratch;
pub use slice_render::RgbaImage;
pub use slice_render::SliceRenderer;

#[cfg(test)]
#[path = "tests_colormap.rs"]
mod tests_colormap;

/// The colour of each presentation byte under `map`. A slice samples the map 256
/// times this way instead of once per pixel.
pub(crate) fn palette(map: NamedColorMap) -> [[u8; 4]; 256] {
    use iris::color::{ColorMap, Normalized};
    let mut byte = 0_u8;
    [(); 256].map(|()| {
        let color = map.sample(Normalized::from_u8(byte)).to_rgba8();
        byte = byte.wrapping_add(1);
        color
    })
}

/// Copy a completed packed RGBA readback into a format-neutral image,
/// applying the pipeline's linear-space premultiplication.
#[cfg(any(windows, test))]
fn read_mapped_rgba(buffer: &wgpu::Buffer, size: [usize; 2]) -> Option<RgbaImage> {
    let bytes = buffer.slice(..).get_mapped_range().ok()?;
    let image = RgbaImage::from_rgba_unmultiplied(size, &bytes);
    drop(bytes);
    buffer.unmap();
    Some(image)
}

/// Copy a completed packed premultiplied-RGBA readback (front-to-back volume
/// compositing output) into a format-neutral image without re-applying alpha.
#[cfg(any(windows, test))]
fn read_mapped_premultiplied_rgba(buffer: &wgpu::Buffer, size: [usize; 2]) -> Option<RgbaImage> {
    let bytes = buffer.slice(..).get_mapped_range().ok()?;
    let image = RgbaImage::from_rgba_premultiplied(size, &bytes);
    drop(bytes);
    buffer.unmap();
    Some(image)
}
