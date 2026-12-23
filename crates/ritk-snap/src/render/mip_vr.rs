//! Scalar axial maximum-intensity and volume-rendered projections.
//!
//! Projection math is host-neutral: RITK produces bounded RGBA storage and
//! each host adapts that storage to its own image carrier.

#[cfg(test)]
use crate::render::RgbaImage;
use crate::render::{map_scalar_value, GrayscalePresentation, NamedColorMap, WindowLevel};
use crate::LoadedVolume;
use iris::color::{ColorMap, Normalized};

/// Per-voxel opacity scale for volume rendering. Canonical value per GPU VR spec.
pub(crate) const DEFAULT_VR_ALPHA: f32 = 0.06;

/// Render a scalar axial maximum-intensity projection into owned RGBA storage.
#[cfg(test)]
pub(crate) fn render_mip_axial_rgba(
    volume: &LoadedVolume,
    wl: WindowLevel,
    colormap: NamedColorMap,
) -> RgbaImage {
    let mut scratch = mnemosyne::AlignedVec::default();
    render_mip_axial_rgba_with_scratch(&mut scratch, volume, wl, colormap)
}

/// Render an axial maximum-intensity projection using caller-owned scratch.
#[cfg(test)]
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
    let plane = rows * cols;
    if depth < 2 || plane < MIP_TILE || !volume.padding.is_empty() {
        render_mip_pixels_strided(volume, presentation, wl, colormap, rgba);
        return;
    }

    // Callers have already validated a nonempty scalar volume and its
    // checked sample count. Process adjacent rays in small tiles so each
    // source-plane access is contiguous, with no heap scratch or volume copy.
    let mut maxima = [0.0_f32; MIP_TILE];
    for start in (0..plane).step_by(MIP_TILE) {
        let end = (start + MIP_TILE).min(plane);
        let tile = &mut maxima[..end - start];
        // Seed from the first plane, not a finite sentinel: retain the old
        // f32::max handling of all-NaN, infinite and signed-zero rays.
        tile.copy_from_slice(&volume.data[start..end]);
        for z in 1..depth {
            let offset = z * plane;
            for (maximum, &sample) in tile
                .iter_mut()
                .zip(&volume.data[offset + start..offset + end])
            {
                *maximum = maximum.max(sample);
            }
        }
        for (pixel, &value) in rgba[start * 4..end * 4]
            .chunks_exact_mut(4)
            .zip(tile.iter())
        {
            pixel.copy_from_slice(&map_scalar_value(value, presentation, wl, colormap));
        }
    }
}

const MIP_TILE: usize = 256;

// Preserve the padding-aware reduction and tiny-frame path exactly.
fn render_mip_pixels_strided(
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
#[cfg(test)]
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
#[cfg(test)]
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
fn render_vr_pixels(
    volume: &LoadedVolume,
    presentation: GrayscalePresentation,
    wl: WindowLevel,
    colormap: NamedColorMap,
    alpha: f32,
    rgba: &mut [u8],
) {
    // Presentation already quantizes each sample to a byte. Reuse the exact
    // Iris transfer values for realistic frames instead of interpolating the
    // palette on every visited voxel. Tiny frames avoid table setup entirely.
    let [_, rows, cols] = volume.shape;
    if rows * cols < 256 {
        render_vr_pixels_with(volume, presentation, wl, rgba, |value| {
            vr_sample(colormap, alpha, value)
        });
    } else {
        let mut table = [([0.0; 3], 0.0); 256];
        for value in 0_u8..=255 {
            table[usize::from(value)] = vr_sample(colormap, alpha, value);
        }
        let sample = |value: u8| table[usize::from(value)];
        if volume.shape[0] >= 2 && volume.padding.is_empty() {
            render_vr_pixels_tiled(volume, presentation, wl, rgba, sample);
        } else {
            render_vr_pixels_with(volume, presentation, wl, rgba, sample);
        }
    }
}

// Bound the extra ray state to 1 KiB. Adjacent rays read contiguous source
// samples at each depth; each ray retains its original compositing order.
const VR_TILE: usize = 64;

fn render_vr_pixels_tiled(
    volume: &LoadedVolume,
    presentation: GrayscalePresentation,
    wl: WindowLevel,
    rgba: &mut [u8],
    sample: impl Fn(u8) -> ([f32; 3], f32),
) {
    let [depth, rows, cols] = volume.shape;
    let plane = rows * cols;
    let mut accumulators = [[0.0_f32; 4]; VR_TILE];
    for start in (0..plane).step_by(VR_TILE) {
        let end = (start + VR_TILE).min(plane);
        let rays = &mut accumulators[..end - start];
        rays.fill([0.0; 4]);
        let mut active = rays.len();
        for z in 0..depth {
            let offset = z * plane;
            for (ray, &value) in rays
                .iter_mut()
                .zip(&volume.data[offset + start..offset + end])
            {
                if ray[3] >= 0.99 {
                    continue;
                }
                let ([red, green, blue], sample_alpha) =
                    sample(presentation.apply(wl, f64::from(value)));
                let visibility = 1.0 - ray[3];
                ray[0] += visibility * red * sample_alpha;
                ray[1] += visibility * green * sample_alpha;
                ray[2] += visibility * blue * sample_alpha;
                ray[3] += visibility * sample_alpha;
                if ray[3] >= 0.99 {
                    active -= 1;
                }
            }
            if active == 0 {
                break;
            }
        }
        for (pixel, ray) in rgba[start * 4..end * 4].chunks_exact_mut(4).zip(rays) {
            for (channel, &value) in pixel.iter_mut().zip(ray.iter()) {
                *channel = channel_to_byte(value);
            }
        }
    }
}

#[inline]
fn vr_sample(colormap: NamedColorMap, alpha: f32, value: u8) -> ([f32; 3], f32) {
    let norm = Normalized::from_u8(value);
    let [red, green, blue, _] = colormap.sample(norm).to_rgba8();
    let rgb = [red, green, blue].map(|channel| f32::from(channel) / super::U8_MAX_F32);
    (rgb, alpha * norm.get())
}

fn render_vr_pixels_with(
    volume: &LoadedVolume,
    presentation: GrayscalePresentation,
    wl: WindowLevel,
    rgba: &mut [u8],
    sample: impl Fn(u8) -> ([f32; 3], f32),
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
                let ([red, green, blue], sample_alpha) =
                    sample(presentation.apply(wl, f64::from(value)));
                let visibility = 1.0 - accum_alpha;
                accum[0] += visibility * red * sample_alpha;
                accum[1] += visibility * green * sample_alpha;
                accum[2] += visibility * blue * sample_alpha;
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

pub(super) fn valid_presentation(volume: &LoadedVolume) -> Option<GrayscalePresentation> {
    let [depth, rows, cols] = volume.shape;
    let count = depth.checked_mul(rows)?.checked_mul(cols)?;
    if count == 0 || count > volume.data.len() {
        return None;
    }
    match GrayscalePresentation::for_volume(volume) {
        Ok(presentation) => Some(presentation),
        Err(error) => {
            tracing::error!(%error, "invalid DICOM grayscale presentation metadata");
            None
        }
    }
}

fn channel_to_byte(value: f32) -> u8 {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "value is clamped to byte range"
    )]
    let byte = (value.clamp(0.0, 1.0) * super::U8_MAX_F32) as u8;
    byte
}

#[cfg(test)]
fn unsupported_projection_image(channels: u8) -> RgbaImage {
    tracing::error!(channels, "3D projection requires a scalar volume");
    invalid_image()
}

#[cfg(test)]
fn invalid_image() -> RgbaImage {
    RgbaImage::new([1, 1], vec![255_u8, 0, 255, 255])
}

#[cfg(test)]
#[path = "tests_vr_transfer.rs"]
mod tests_vr_transfer;

#[cfg(test)]
#[path = "tests_mip_tile.rs"]
mod tests_mip_tile;
