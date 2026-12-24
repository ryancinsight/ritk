//! 2-D slice rendering pipeline for medical volume display.
//!
//! # Mathematical specification
//!
//! ## Window/Level (DICOM PS 3.3 C.11.2)
//!
//! Given centre `c` and width `w`, define:
//! ```text
//! L = c − 0.5 − (w − 1)/2        (lower bound)
//! U = c − 0.5 + (w − 1)/2        (upper bound)
//! ```
//! For pixel value `v`:
//! ```text
//! output = 0                                      if v ≤ L
//! output = 255                                    if v > U
//! output = round(((v − (c − 0.5))/(w − 1) + 0.5) × 255) otherwise
//! ```
//!
//! ## Slice extraction (row-major [D, R, C] volume)
//!
//! | `axis` | Fixed index | Pixel at (row, col) in output      | Output dimensions |
//! |--------|-------------|-------------------------------------|-------------------|
//! | 0      | d (axial)   | data[d×R×C + row×C + col]           | (rows=R, cols=C)  |
//! | 1      | r (coronal) | data[depth×R×C + r×C + col]         | (rows=D, cols=C)  |
//! | 2      | c (sagittal)| data[depth×R×C + row×C + c]         | (rows=D, cols=R)  |
//!
//! Scalar slices are converted through the WL LUT and then through a
//! [`NamedColorMap`]. RGB slices preserve their three decoded channels and
//! bypass scalar windowing. The canonical output is a bounded RGBA image;
//! each host adapts it at its own boundary.

use super::grayscale::SliceVoi;
use super::{GrayscalePresentation, NamedColorMap, WindowLevel};
use crate::LoadedVolume;
use iris::color::{ColorMap, Normalized};

// ── SliceRenderer ─────────────────────────────────────────────────────────────

/// sRGB gamma byte to linear intensity (the transfer used by the display
/// pipeline's premultiplication).
#[cfg(any(windows, test))]
fn decode_srgb_channel(s: u8) -> f32 {
    if s <= 10 {
        s as f32 / 3294.6
    } else {
        ((s as f32 + 14.025) / 269.025).powf(2.4)
    }
}

/// Linear intensity to sRGB gamma byte, clamped to the byte range.
#[cfg(any(windows, test))]
fn encode_srgb_channel(l: f32) -> u8 {
    if l <= 0.0 {
        0
    } else if l <= 0.0031308 {
        (3294.6 * l + 0.5) as u8
    } else if l <= 1.0 {
        (269.025 * l.powf(1.0 / 2.4) - 14.025 + 0.5) as u8
    } else {
        255
    }
}

/// Premultiply one unpremultiplied RGBA pixel in linear space.
#[cfg(any(windows, test))]
fn premultiply_pixel(r: u8, g: u8, b: u8, a: u8) -> [u8; 4] {
    if a == 255 {
        [r, g, b, a]
    } else if a == 0 {
        [0, 0, 0, 0]
    } else {
        let a_lin = a as f32 / 255.0;
        [
            encode_srgb_channel(decode_srgb_channel(r) * a_lin),
            encode_srgb_channel(decode_srgb_channel(g) * a_lin),
            encode_srgb_channel(decode_srgb_channel(b) * a_lin),
            a,
        ]
    }
}

/// A bounded row-major RGBA image produced by the RITK display pipeline.
///
/// Pixel bytes are premultiplied by alpha, matching the semantics the
/// format-neutral pipeline has always exposed to its hosts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RgbaImage {
    size: [usize; 2],
    pixels: Box<[u8]>,
}

/// Reusable scratch storage for format-neutral presentation frames.
///
/// The extraction buffer is aligned by the provider's existing image boundary;
/// the RGBA buffer retains its capacity between renders. A frame swaps its
/// completed storage with this scratch value, so the next render writes into
/// the storage returned by the previous frame without allocating a second
/// full-image buffer.
#[derive(Debug, Default)]
pub(crate) struct FrameRenderScratch {
    pub(crate) pixel_f32: mnemosyne::AlignedVec<f32>,
    pub(crate) rgba: Vec<u8>,
}

impl RgbaImage {
    pub(crate) fn new(size: [usize; 2], pixels: Vec<u8>) -> Self {
        debug_assert_eq!(
            pixels.len(),
            size[0].saturating_mul(size[1]).saturating_mul(4)
        );
        Self {
            size,
            pixels: pixels.into_boxed_slice(),
        }
    }

    pub fn size(&self) -> [usize; 2] {
        self.size
    }

    pub fn pixels(&self) -> &[u8] {
        &self.pixels
    }

    #[cfg(any(windows, test))]
    /// Build an image from unpremultiplied RGBA bytes, applying the
    /// linear-space premultiplication the display pipeline has always used
    /// (perceptual gamma in, multiply by linear alpha, gamma out), so pixel
    /// values are identical to the ones hosts consumed before.
    pub(crate) fn from_rgba_unmultiplied(size: [usize; 2], rgba: &[u8]) -> Self {
        let byte_len = size[0].saturating_mul(size[1]).saturating_mul(4);
        assert_eq!(byte_len, rgba.len());
        let mut pixels = Vec::with_capacity(byte_len);
        for p in rgba.chunks_exact(4) {
            pixels.extend_from_slice(&premultiply_pixel(p[0], p[1], p[2], p[3]));
        }
        Self::new(size, pixels)
    }

    /// Build an image from premultiplied RGBA bytes without conversion.
    #[cfg(any(windows, test))]
    pub(crate) fn from_rgba_premultiplied(size: [usize; 2], rgba: &[u8]) -> Self {
        Self::new(size, rgba.to_vec())
    }

    /// Build an opaque image from RGB bytes (alpha 255 everywhere).
    pub(crate) fn from_rgb(size: [usize; 2], rgb: &[u8]) -> Self {
        let pixel_count = size[0].saturating_mul(size[1]);
        assert_eq!(pixel_count.saturating_mul(3), rgb.len());
        let mut pixels = Vec::with_capacity(pixel_count.saturating_mul(4));
        for p in rgb.chunks_exact(3) {
            pixels.extend_from_slice(&[p[0], p[1], p[2], 255]);
        }
        Self::new(size, pixels)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn into_parts(self) -> ([usize; 2], Box<[u8]>) {
        (self.size, self.pixels)
    }
}

/// Renders a single 2-D slice from a [`LoadedVolume`].
///
/// Scalar volumes use DICOM window/level and the selected Iris colormap. RGB
/// volumes preserve decoded red, green, and blue channels without scalar
/// windowing or colormap mapping.
///
/// # Coordinate conventions
///
/// | `axis` | Name     | Fixed index | Output: `[width, height]`        |
/// |--------|----------|-------------|-----------------------------------|
/// | 0      | Axial    | depth `d`   | `[cols, rows]`                    |
/// | 1      | Coronal  | row `r`     | `[cols, depth]`                   |
/// | 2      | Sagittal | column `c`  | `[rows, depth]`                   |
///
/// An out-of-range `index` is silently clamped. An unknown `axis` yields a
/// 1×1 black image rather than a panic.
pub struct SliceRenderer;

impl SliceRenderer {
    #[cfg(test)]
    /// Extracts and renders one slice into the neutral RGBA carrier used by
    /// Métis and other hosts.
    pub(crate) fn render_rgba(
        volume: &LoadedVolume,
        axis: usize,
        index: usize,
        wl: WindowLevel,
        colormap: NamedColorMap,
    ) -> RgbaImage {
        let mut scratch = FrameRenderScratch::default();
        let size = Self::render_rgba_into(&mut scratch, volume, axis, index, wl, colormap, false);
        RgbaImage::new(size, scratch.rgba)
    }

    /// Extracts and renders one slice into reusable caller-owned storage.
    ///
    /// The returned dimensions are `[width, height]`. The RGBA bytes in
    /// `scratch.rgba` are valid for exactly that extent. The method preserves
    /// the same invalid-channel and malformed-grayscale sentinel images as
    /// the test wrapper, while reusing both extraction and pixel buffers.
    ///
    /// When `invert` is set, the presented RGB channels of successfully
    /// rendered pixels map `c` to `255 - c` (negative display); alpha and all
    /// sentinel images are left untouched.
    #[cfg(test)]
    pub(crate) fn render_rgba_into(
        scratch: &mut FrameRenderScratch,
        volume: &LoadedVolume,
        axis: usize,
        index: usize,
        wl: WindowLevel,
        colormap: NamedColorMap,
        invert: bool,
    ) -> [usize; 2] {
        let plane = (axis, index);
        Self::render_voi_rgba_into(
            scratch,
            volume,
            plane,
            SliceVoi::Window(wl),
            colormap,
            invert,
        )
    }

    /// [`Self::render_rgba_into`] with the slice's window or authored table.
    pub(crate) fn render_voi_rgba_into(
        scratch: &mut FrameRenderScratch,
        volume: &LoadedVolume,
        (axis, index): (usize, usize),
        voi: SliceVoi<'_>,
        colormap: NamedColorMap,
        invert: bool,
    ) -> [usize; 2] {
        if volume.channels == 3 {
            let Some(sample_max) = rgb_sample_max(volume) else {
                write_invalid_image(&mut scratch.rgba);
                return [1, 1];
            };
            let (width, height) =
                volume.extract_slice_channels_into(&mut scratch.pixel_f32, axis, index);
            if width == 0 || height == 0 {
                write_invalid_image(&mut scratch.rgba);
                return [1, 1];
            }
            let Some(byte_count) = width
                .checked_mul(height)
                .and_then(|pixels| pixels.checked_mul(4))
            else {
                write_invalid_image(&mut scratch.rgba);
                return [1, 1];
            };
            scratch.rgba.resize(byte_count, 0);
            if !write_rgb_rgba(&scratch.pixel_f32, &mut scratch.rgba, sample_max) {
                write_invalid_image(&mut scratch.rgba);
                return [1, 1];
            }
            if invert {
                apply_display_invert(&mut scratch.rgba);
            }
            return [width, height];
        }
        if volume.channels != 1 {
            tracing::error!(
                channels = volume.channels,
                "slice rendering requires scalar or RGB channels"
            );
            write_invalid_image(&mut scratch.rgba);
            return [1, 1];
        }

        let presentation = match GrayscalePresentation::for_volume(volume) {
            Ok(presentation) => presentation,
            Err(error) => {
                tracing::error!(%error, "invalid DICOM grayscale presentation metadata");
                write_invalid_image(&mut scratch.rgba);
                return [1, 1];
            }
        };
        // An acquired plane is presented with its own declared VOI LUT
        // Function when it has one (ritk #1282).
        let presentation = presentation.for_plane(volume, axis, index);
        let (width, height) = volume.extract_slice_into(&mut scratch.pixel_f32, axis, index);
        if width == 0 || height == 0 {
            // Return a minimal valid image rather than panic; callers can detect
            // the degenerate case by checking image.size.
            scratch.rgba.clear();
            scratch.rgba.extend_from_slice(&[0, 0, 0, 255]);
            return [1, 1];
        }

        // Fused WL+colormap single pass: apply window/level per pixel, then
        // map the normalised result through the colormap directly, eliminating
        // the intermediate `wl_bytes` allocation.
        let Some(byte_count) = width
            .checked_mul(height)
            .and_then(|pixels| pixels.checked_mul(4))
        else {
            write_invalid_image(&mut scratch.rgba);
            return [1, 1];
        };
        scratch.rgba.resize(byte_count, 0);
        write_scalar_rgba(
            volume,
            (axis, index, width),
            presentation,
            voi,
            colormap,
            &scratch.pixel_f32,
            &mut scratch.rgba,
        );
        if invert {
            apply_display_invert(&mut scratch.rgba);
        }
        [width, height]
    }
}

/// Apply windowing to acquired samples before reducing precision for the display.
fn write_scalar_rgba(
    volume: &LoadedVolume,
    plane: (usize, usize, usize),
    presentation: GrayscalePresentation,
    voi: SliceVoi<'_>,
    colormap: NamedColorMap,
    pixels: &[f32],
    rgba: &mut [u8],
) {
    let (axis, slice, width) = plane;
    // A table indexes the calibrated value, so exact offsets apply to windows only.
    let window = match voi {
        SliceVoi::Window(window) => Some(window),
        SliceVoi::Table(_) => None,
    };
    let precise = window.is_some()
        && volume
            .metadata
            .as_deref()
            .is_some_and(|m| m.slices.iter().any(|s| s.exact_pixels.is_some()));
    let fixed = slice.min(volume.shape[axis].saturating_sub(1));
    for (index, (&value, output)) in pixels.iter().zip(rgba.chunks_exact_mut(4)).enumerate() {
        let offset = if precise {
            let row = index / width;
            let col = index % width;
            let voxel = match axis {
                0 => [fixed, row, col],
                1 => [row, fixed, col],
                _ => [row, col, fixed],
            };
            window.and_then(|wl| volume.window_offset(voxel, wl.center))
        } else {
            None
        };
        if volume.is_slice_sample_padding(axis, slice, width, index) {
            output.copy_from_slice(&[0, 0, 0, 255]);
            continue;
        }
        let byte = match (offset, window) {
            (Some(delta), Some(wl)) => presentation.apply(WindowLevel::new(0., wl.width), delta),
            _ => presentation.apply_voi(voi, f64::from(value)),
        };
        output.copy_from_slice(&colormap.sample(Normalized::from_u8(byte)).to_rgba8());
    }
}

/// Map the RGB channels of row-major RGBA storage to their photographic
/// negative (`255 - c`), leaving every alpha byte untouched.
fn apply_display_invert(rgba: &mut [u8]) {
    for pixel in rgba.chunks_exact_mut(4) {
        pixel[0] = 255 - pixel[0];
        pixel[1] = 255 - pixel[1];
        pixel[2] = 255 - pixel[2];
    }
}

/// Largest stored RGB sample value, `2^BitsStored - 1` (#1311).
///
/// BitsStored is Type 1 (PS3.3 C.7.6.3), so it is never guessed from the
/// samples: a volume that declares none, or one outside `1..=16`, is
/// reported and yields `None`, and the caller shows the rejection image.
fn rgb_sample_max(volume: &LoadedVolume) -> Option<f32> {
    let bits = volume.metadata.as_deref().and_then(|m| m.bits_stored);
    let max = bits
        .filter(|bits| (1..=16).contains(bits))
        .map(|bits| f32::from(u16::MAX >> (16 - bits)));
    if max.is_none() {
        tracing::error!(
            ?bits,
            "RGB slice rendering requires a declared BitsStored in 1..=16"
        );
    }
    max
}

/// Map decoded RGB samples to display bytes.
///
/// Samples are unsigned integers in `0..=max`, where `max = 2^BitsStored − 1`
/// (8-bit RGB passes through unchanged; 16-bit RGB, PS3.3 C.7.6.3.1.2, is
/// scaled by `255 / max`).
fn write_rgb_rgba(samples: &[f32], rgba: &mut [u8], max: f32) -> bool {
    let mut valid = samples.len() == rgba.len() / 4 * 3;
    for (channels, pixel) in samples.chunks_exact(3).zip(rgba.chunks_exact_mut(4)) {
        let Some(red) = rgb_component(channels[0], max) else {
            valid = false;
            break;
        };
        let Some(green) = rgb_component(channels[1], max) else {
            valid = false;
            break;
        };
        let Some(blue) = rgb_component(channels[2], max) else {
            valid = false;
            break;
        };
        pixel.copy_from_slice(&[red, green, blue, 255]);
    }
    valid && samples.chunks_exact(3).remainder().is_empty()
}

fn rgb_component(value: f32, max: f32) -> Option<u8> {
    if !value.is_finite() || !(0.0..=max).contains(&value) || value.fract() != 0.0 {
        return None;
    }
    // DICOM RGB decoding admits unsigned integer samples, represented exactly
    // as f32 by the IO boundary; 8-bit samples narrow unchanged and wider
    // samples are rescaled onto the display byte range.
    let byte = if max == super::U8_MAX_F32 {
        value
    } else {
        (value * super::U8_MAX_F32 / max).round()
    };
    #[expect(clippy::cast_possible_truncation, reason = "validated DICOM RGB byte")]
    Some(byte as u8)
}

fn write_invalid_image(rgba: &mut Vec<u8>) {
    rgba.clear();
    rgba.extend_from_slice(&[255, 0, 255, 255]);
}

#[cfg(test)]
#[path = "tests_slice_render.rs"]
mod tests;

#[cfg(test)]
mod rgb_precision_tests {
    use super::write_rgb_rgba;

    /// #1311: 12-bit RGB (BitsStored 12, max 4095) maps onto display bytes
    /// instead of failing the 0..=255 check and showing the magenta sentinel.
    #[test]
    fn sixteen_bit_rgb_samples_scale_to_display_bytes() {
        let samples = [4095.0, 0.0, 2048.0];
        let mut rgba = [0_u8; 4];
        assert!(write_rgb_rgba(&samples, &mut rgba, 4095.0));
        assert_eq!(rgba, [255, 0, 128, 255]);

        let sixteen_bit = [65535.0, 257.0, 0.0];
        assert!(write_rgb_rgba(&sixteen_bit, &mut rgba, 65535.0));
        assert_eq!(rgba, [255, 1, 0, 255]);
    }

    /// 8-bit RGB passes through unchanged; out-of-range samples still fail.
    #[test]
    fn eight_bit_rgb_samples_pass_through() {
        let mut rgba = [0_u8; 4];
        assert!(write_rgb_rgba(&[12.0, 34.0, 255.0], &mut rgba, 255.0));
        assert_eq!(rgba, [12, 34, 255, 255]);
        assert!(!write_rgb_rgba(&[256.0, 0.0, 0.0], &mut rgba, 255.0));
    }
}
