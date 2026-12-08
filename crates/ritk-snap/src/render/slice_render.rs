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
//! the host receives straight-alpha RGBA bytes.

use super::{GrayscalePresentation, NamedColorMap, WindowLevel};
use crate::LoadedVolume;
use iris::color::{ColorMap, Normalized};

// ── SliceRenderer ─────────────────────────────────────────────────────────────

/// A bounded row-major RGBA image produced by the RITK display pipeline.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RgbaImage {
    /// Image dimensions in [width, height] order.
    pub size: [usize; 2],
    /// Row-major straight-alpha RGBA bytes.
    pub pixels: Box<[u8]>,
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

    #[cfg(all(windows, test))]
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
/// | `axis` | Name     | Fixed index | Output: `[width, height]` |
/// |--------|----------|-------------|-----------------------------------|
/// | 0      | Axial    | depth `d`   | `[cols, rows]`                    |
/// | 1      | Coronal  | row `r`     | `[cols, depth]`                   |
/// | 2      | Sagittal | column `c`  | `[rows, depth]`                   |
///
/// An out-of-range `index` is silently clamped. An unknown `axis` yields a
/// 1×1 black image rather than a panic.
pub struct SliceRenderer;

impl SliceRenderer {
    /// Extracts and renders one slice into a host-independent RGBA image.
    pub fn render(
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
    /// [`Self::render`], while reusing both extraction and pixel buffers.
    ///
    /// When `invert` is set, the presented RGB channels of successfully
    /// rendered pixels map `c` to `255 - c` (negative display); alpha and all
    /// sentinel images are left untouched.
    pub(crate) fn render_rgba_into(
        scratch: &mut FrameRenderScratch,
        volume: &LoadedVolume,
        axis: usize,
        index: usize,
        wl: WindowLevel,
        colormap: NamedColorMap,
        invert: bool,
    ) -> [usize; 2] {
        if volume.channels == 3 {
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
            if !write_rgb_rgba(&scratch.pixel_f32, &mut scratch.rgba) {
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
            wl,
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
    wl: WindowLevel,
    colormap: NamedColorMap,
    pixels: &[f32],
    rgba: &mut [u8],
) {
    let (axis, slice, width) = plane;
    let precise = volume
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
            volume.window_offset(voxel, wl.center)
        } else {
            None
        };
        let byte = match offset {
            Some(delta) => presentation.apply(WindowLevel::new(0., wl.width), delta),
            None => presentation.apply(wl, f64::from(value)),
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

fn write_rgb_rgba(samples: &[f32], rgba: &mut [u8]) -> bool {
    let mut valid = samples.len() == rgba.len() / 4 * 3;
    for (channels, pixel) in samples.chunks_exact(3).zip(rgba.chunks_exact_mut(4)) {
        let Some(red) = rgb_component(channels[0]) else {
            valid = false;
            break;
        };
        let Some(green) = rgb_component(channels[1]) else {
            valid = false;
            break;
        };
        let Some(blue) = rgb_component(channels[2]) else {
            valid = false;
            break;
        };
        pixel.copy_from_slice(&[red, green, blue, 255]);
    }
    valid && samples.chunks_exact(3).remainder().is_empty()
}

fn rgb_component(value: f32) -> Option<u8> {
    if !value.is_finite() || !(0.0..=255.0).contains(&value) || value.fract() != 0.0 {
        return None;
    }
    // DICOM RGB decoding admits unsigned 8-bit integer samples, represented
    // exactly as f32 by the IO boundary; this narrowing preserves that value.
    #[expect(clippy::cast_possible_truncation, reason = "validated DICOM RGB byte")]
    Some(value as u8)
}

fn write_invalid_image(rgba: &mut Vec<u8>) {
    rgba.clear();
    rgba.extend_from_slice(&[255, 0, 255, 255]);
}

#[cfg(test)]
#[path = "tests_slice_render.rs"]
mod tests;
