//! Scalar axial maximum-intensity and volume-rendered projections.
//!
//! Projection math is host-neutral: RITK produces bounded RGBA storage and
//! the optional eframe shell adapts that storage to its image carrier.

#[cfg(any(feature = "eframe-shell", test))]
use crate::render::RgbaImage;
use crate::render::{map_scalar_value, GrayscalePresentation, NamedColorMap, WindowLevel};
use crate::LoadedVolume;
#[cfg(any(feature = "eframe-shell", windows, target_arch = "wasm32", test))]
use iris::color::{ColorMap, Normalized};

/// Per-voxel opacity scale for volume rendering. Canonical value per GPU VR spec.
pub(crate) const DEFAULT_VR_ALPHA: f32 = 0.06;

/// Render a scalar axial maximum-intensity projection into owned RGBA storage.
#[cfg(any(feature = "eframe-shell", test))]
pub(crate) fn render_mip_axial_rgba(
    volume: &LoadedVolume,
    wl: WindowLevel,
    colormap: NamedColorMap,
) -> RgbaImage {
    let mut scratch = mnemosyne::AlignedVec::default();
    render_mip_axial_rgba_with_scratch(&mut scratch, volume, wl, colormap)
}

/// Render an axial maximum-intensity projection using caller-owned scratch.
#[cfg(any(feature = "eframe-shell", test))]
pub(crate) fn render_mip_axial_rgba_with_scratch(
    scratch: &mut mnemosyne::AlignedVec<u8>,
    volume: &LoadedVolume,
    wl: WindowLevel,
    colormap: NamedColorMap,
) -> RgbaImage {
    if volume.channels != 1 {
        return unsupported_projection_image(volume.channels);
    }
    let Some(presentation) = valid_presentation(volume) else {
        return invalid_image();
    };
    let [_, rows, cols] = volume.shape;
    scratch.resize(rows.saturating_mul(cols).saturating_mul(4), 0);
    render_mip_pixels(volume, presentation, wl, colormap, scratch.as_mut_slice());
    RgbaImage::new([cols, rows], scratch.to_vec())
}

/// Render an axial maximum-intensity projection into caller-owned RGBA bytes.
///
/// This native presentation seam keeps the completed image in the caller's
/// frame/scratch swap instead of materializing an intermediate [`RgbaImage`].
#[cfg(any(windows, target_arch = "wasm32"))]
pub(crate) fn render_mip_axial_rgba_into(
    scratch: &mut Vec<u8>,
    volume: &LoadedVolume,
    wl: WindowLevel,
    colormap: NamedColorMap,
) -> [usize; 2] {
    if volume.channels != 1 {
        scratch.clear();
        scratch.extend_from_slice(&[255, 0, 255, 255]);
        return [1, 1];
    }
    let Some(presentation) = valid_presentation(volume) else {
        scratch.clear();
        scratch.extend_from_slice(&[255, 0, 255, 255]);
        return [1, 1];
    };
    let [_, rows, cols] = volume.shape;
    scratch.resize(rows.saturating_mul(cols).saturating_mul(4), 0);
    render_mip_pixels(volume, presentation, wl, colormap, scratch.as_mut_slice());
    [cols, rows]
}

fn render_mip_pixels(
    volume: &LoadedVolume,
    presentation: GrayscalePresentation,
    wl: WindowLevel,
    colormap: NamedColorMap,
    rgba: &mut [u8],
) {
    let [depth, rows, cols] = volume.shape;
    for row in 0..rows {
        for col in 0..cols {
            let mut max_val = None;
            for z in 0..depth {
                if volume.is_padding_at([z, row, col]) {
                    continue;
                }
                let sample = volume.pixel_at(z, row, col);
                max_val = Some(max_val.map_or(sample, |current: f32| current.max(sample)));
            }
            let index = (row * cols + col) * 4;
            let pixel = match max_val {
                Some(value) => map_scalar_value(value, presentation, wl, colormap),
                None => [0, 0, 0, 255],
            };
            rgba[index..index + 4].copy_from_slice(&pixel);
        }
    }
}

/// Render a scalar axial front-to-back volume projection into RGBA storage.
#[cfg(any(feature = "eframe-shell", test))]
pub(crate) fn render_vr_axial_rgba(
    volume: &LoadedVolume,
    wl: WindowLevel,
    colormap: NamedColorMap,
    alpha: f32,
) -> RgbaImage {
    let mut scratch = mnemosyne::AlignedVec::default();
    render_vr_axial_rgba_with_scratch(&mut scratch, volume, wl, colormap, alpha)
}

/// Render an axial volume projection using caller-owned scratch.
#[cfg(any(feature = "eframe-shell", test))]
pub(crate) fn render_vr_axial_rgba_with_scratch(
    scratch: &mut mnemosyne::AlignedVec<u8>,
    volume: &LoadedVolume,
    wl: WindowLevel,
    colormap: NamedColorMap,
    alpha: f32,
) -> RgbaImage {
    if volume.channels != 1 {
        return unsupported_projection_image(volume.channels);
    }
    let Some(presentation) = valid_presentation(volume) else {
        return invalid_image();
    };
    let [_, rows, cols] = volume.shape;
    scratch.resize(rows.saturating_mul(cols).saturating_mul(4), 0);
    render_vr_pixels(
        volume,
        presentation,
        wl,
        colormap,
        alpha,
        scratch.as_mut_slice(),
    );
    RgbaImage::new([cols, rows], scratch.to_vec())
}

/// Render an axial volume projection into caller-owned RGBA bytes.
///
/// This native presentation seam keeps the completed image in the caller's
/// frame/scratch swap instead of materializing an intermediate [`RgbaImage`].
#[cfg(any(windows, target_arch = "wasm32"))]
pub(crate) fn render_vr_axial_rgba_into(
    scratch: &mut Vec<u8>,
    volume: &LoadedVolume,
    wl: WindowLevel,
    colormap: NamedColorMap,
    alpha: f32,
) -> [usize; 2] {
    if volume.channels != 1 {
        scratch.clear();
        scratch.extend_from_slice(&[255, 0, 255, 255]);
        return [1, 1];
    }
    let Some(presentation) = valid_presentation(volume) else {
        scratch.clear();
        scratch.extend_from_slice(&[255, 0, 255, 255]);
        return [1, 1];
    };
    let [_, rows, cols] = volume.shape;
    scratch.resize(rows.saturating_mul(cols).saturating_mul(4), 0);
    render_vr_pixels(
        volume,
        presentation,
        wl,
        colormap,
        alpha,
        scratch.as_mut_slice(),
    );
    [cols, rows]
}

/// Composite one front-to-back axial volume projection into caller storage.
#[cfg(any(feature = "eframe-shell", windows, target_arch = "wasm32", test))]
fn render_vr_pixels(
    volume: &LoadedVolume,
    presentation: GrayscalePresentation,
    wl: WindowLevel,
    colormap: NamedColorMap,
    alpha: f32,
    rgba: &mut [u8],
) {
    let [depth, rows, cols] = volume.shape;
    for row in 0..rows {
        for col in 0..cols {
            let mut accum = [0.0_f32; 3];
            let mut accum_alpha = 0.0_f32;
            for z in 0..depth {
                if volume.is_padding_at([z, row, col]) {
                    continue;
                }
                let value = volume.pixel_at(z, row, col);
                let norm = Normalized::from_u8(presentation.apply(wl, f64::from(value)));
                let [red, green, blue, _] = colormap.sample(norm).to_rgba8();
                let sample_alpha = alpha * norm.get();
                let visibility = 1.0 - accum_alpha;
                accum[0] += visibility * (f32::from(red) / super::U8_MAX_F32) * sample_alpha;
                accum[1] += visibility * (f32::from(green) / super::U8_MAX_F32) * sample_alpha;
                accum[2] += visibility * (f32::from(blue) / super::U8_MAX_F32) * sample_alpha;
                accum_alpha += visibility * sample_alpha;
                if accum_alpha >= 0.99 {
                    break;
                }
            }
            let index = (row * cols + col) * 4;
            rgba[index] = channel_to_byte(accum[0]);
            rgba[index + 1] = channel_to_byte(accum[1]);
            rgba[index + 2] = channel_to_byte(accum[2]);
            rgba[index + 3] = channel_to_byte(accum_alpha);
        }
    }
}

fn valid_presentation(volume: &LoadedVolume) -> Option<GrayscalePresentation> {
    match GrayscalePresentation::for_volume(volume) {
        Ok(presentation) => Some(presentation),
        Err(error) => {
            tracing::error!(%error, "invalid DICOM grayscale presentation metadata");
            None
        }
    }
}

#[cfg(any(feature = "eframe-shell", windows, target_arch = "wasm32", test))]
fn channel_to_byte(value: f32) -> u8 {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "value is clamped to byte range"
    )]
    let byte = (value.clamp(0.0, 1.0) * super::U8_MAX_F32) as u8;
    byte
}

#[cfg(any(feature = "eframe-shell", test))]
fn unsupported_projection_image(channels: u8) -> RgbaImage {
    tracing::error!(channels, "3D projection requires a scalar volume");
    invalid_image()
}

#[cfg(any(feature = "eframe-shell", test))]
fn invalid_image() -> RgbaImage {
    RgbaImage::new([1, 1], vec![255_u8, 0, 255, 255])
}

#[cfg(feature = "eframe-shell")]
/// Render a maximum-intensity projection for the eframe shell.
pub fn render_mip_axial(
    volume: &LoadedVolume,
    wl: WindowLevel,
    colormap: NamedColorMap,
) -> egui::ColorImage {
    render_mip_axial_rgba(volume, wl, colormap).to_color_image()
}

#[cfg(feature = "eframe-shell")]
/// Render a maximum-intensity projection using eframe-owned scratch.
pub(crate) fn render_mip_axial_with_scratch(
    scratch: &mut mnemosyne::AlignedVec<u8>,
    volume: &LoadedVolume,
    wl: WindowLevel,
    colormap: NamedColorMap,
) -> egui::ColorImage {
    render_mip_axial_rgba_with_scratch(scratch, volume, wl, colormap).to_color_image()
}

#[cfg(feature = "eframe-shell")]
/// Render a volume-rendered projection for the eframe shell.
pub fn render_vr_axial(
    volume: &LoadedVolume,
    wl: WindowLevel,
    colormap: NamedColorMap,
    alpha: f32,
) -> egui::ColorImage {
    render_vr_axial_rgba(volume, wl, colormap, alpha).to_premultiplied_color_image()
}

#[cfg(feature = "eframe-shell")]
/// Render a volume-rendered projection using eframe-owned scratch.
pub(crate) fn render_vr_axial_with_scratch(
    scratch: &mut mnemosyne::AlignedVec<u8>,
    volume: &LoadedVolume,
    wl: WindowLevel,
    colormap: NamedColorMap,
    alpha: f32,
) -> egui::ColorImage {
    render_vr_axial_rgba_with_scratch(scratch, volume, wl, colormap, alpha)
        .to_premultiplied_color_image()
}
