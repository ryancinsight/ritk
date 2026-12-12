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
//! the eframe host adapts it to `egui::ColorImage` at its own boundary.

#[cfg(all(not(target_arch = "wasm32"), feature = "eframe-shell"))]
use super::buffer_pool::RenderBufferPool;
use super::{GrayscalePresentation, NamedColorMap, WindowLevel};
use crate::LoadedVolume;
use iris::color::{ColorMap, Normalized};

// ── SliceRenderer ─────────────────────────────────────────────────────────────

/// A bounded row-major RGBA image produced by the RITK display pipeline.
#[cfg(all(not(target_arch = "wasm32"), any(feature = "eframe-shell", test)))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RgbaImage {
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

#[cfg(all(not(target_arch = "wasm32"), any(feature = "eframe-shell", test)))]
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

    #[cfg(all(not(target_arch = "wasm32"), test))]
    pub(crate) fn into_parts(self) -> ([usize; 2], Box<[u8]>) {
        (self.size, self.pixels)
    }

    /// Converts the neutral image for the legacy eframe host.
    #[cfg(feature = "eframe-shell")]
    pub(crate) fn to_color_image(&self) -> egui::ColorImage {
        egui::ColorImage::from_rgba_unmultiplied(self.size, &self.pixels)
    }

    /// Converts a premultiplied-alpha image (front-to-back volume render
    /// output) for the legacy eframe host without multiplying colour by
    /// alpha a second time (#1247).
    #[cfg(feature = "eframe-shell")]
    pub(crate) fn to_premultiplied_color_image(&self) -> egui::ColorImage {
        egui::ColorImage::from_rgba_premultiplied(self.size, &self.pixels)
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
/// | `axis` | Name     | Fixed index | Output: `[width, height]` in egui |
/// |--------|----------|-------------|-----------------------------------|
/// | 0      | Axial    | depth `d`   | `[cols, rows]`                    |
/// | 1      | Coronal  | row `r`     | `[cols, depth]`                   |
/// | 2      | Sagittal | column `c`  | `[rows, depth]`                   |
///
/// An out-of-range `index` is silently clamped. An unknown `axis` yields a
/// 1×1 black image rather than a panic.
pub struct SliceRenderer;

impl SliceRenderer {
    /// Extract and render a single slice from `volume`.
    ///
    /// # Parameters
    /// - `volume`   — source volume with row-major `[depth, rows, cols]` layout.
    /// - `axis`     — 0 = axial (fixed depth), 1 = coronal (fixed row),
    ///   2 = sagittal (fixed column).
    /// - `index`    — position along `axis`; clamped to the valid range silently.
    /// - `wl`       — DICOM window/level parameters for scalar intensity mapping.
    /// - `colormap` — colormap applied after scalar WL normalisation; ignored for RGB.
    ///
    /// # Returns
    /// An [`egui::ColorImage`] of size `[width, height]` (see table above).
    /// This adapter is retained for the eframe host; Métis-facing consumers
    /// use `render_rgba` and receive no egui carrier.
    #[cfg(all(not(target_arch = "wasm32"), feature = "eframe-shell"))]
    pub fn render(
        volume: &LoadedVolume,
        axis: usize,
        index: usize,
        wl: WindowLevel,
        colormap: NamedColorMap,
    ) -> egui::ColorImage {
        Self::render_rgba(volume, axis, index, wl, colormap).to_color_image()
    }

    /// Extracts and renders one slice into the neutral RGBA carrier used by
    /// Métis and other non-egui hosts.
    #[cfg(all(not(target_arch = "wasm32"), feature = "eframe-shell"))]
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
    /// [`Self::render_rgba`], while reusing both extraction and pixel buffers.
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

    /// Extract and render a single slice using pre-allocated scratch buffers.
    ///
    /// Produces output pixel-identical to [`Self::render`] for the same inputs
    /// while eliminating two per-call heap allocations:
    ///
    /// 1. The `Vec<f32>` created by `extract_slice` (replaced by
    ///    `pool.pixel_f32` reuse via `extract_slice_into`).
    /// 2. The `Vec<u8>` RGBA intermediate (replaced by `pool.rgba_u8` reuse).
    ///
    /// # Differential equivalence invariant
    ///
    /// For all valid (`volume`, `axis`, `index`, `wl`, `colormap`) inputs:
    /// ```text
    /// render_with_scratch(pool, volume, axis, index, wl, colormap).pixels
    ///   == render(volume, axis, index, wl, colormap).pixels
    /// ```
    #[cfg(all(not(target_arch = "wasm32"), feature = "eframe-shell"))]
    pub(crate) fn render_with_scratch(
        pool: &mut RenderBufferPool,
        volume: &LoadedVolume,
        axis: usize,
        index: usize,
        wl: WindowLevel,
        colormap: NamedColorMap,
    ) -> egui::ColorImage {
        if volume.channels == 3 {
            let Some(sample_max) = rgb_sample_max(volume) else {
                return rejected_color_image();
            };
            let (width, height) =
                volume.extract_slice_channels_into(&mut pool.pixel_f32, axis, index);
            if width == 0 || height == 0 {
                return egui::ColorImage::from_rgb([1, 1], &[0_u8, 0, 0]);
            }
            pool.resize_pixel_bytes(width * height * 4);
            let valid = write_rgb_rgba(&pool.pixel_f32, &mut pool.rgba_u8, sample_max);
            if !valid {
                return invalid_color_image(volume.channels);
            }
            return egui::ColorImage::from_rgba_unmultiplied([width, height], &pool.rgba_u8);
        }
        if volume.channels != 1 {
            return invalid_color_image(volume.channels);
        }

        let presentation = match GrayscalePresentation::for_volume(volume) {
            Ok(presentation) => presentation,
            Err(error) => {
                tracing::error!(%error, "invalid DICOM grayscale presentation metadata");
                return invalid_color_image(volume.channels);
            }
        };
        let (width, height) = volume.extract_slice_into(&mut pool.pixel_f32, axis, index);
        if width == 0 || height == 0 {
            return egui::ColorImage::from_rgb([1, 1], &[0u8, 0, 0]);
        }
        pool.resize_pixel_bytes(width * height * 4);
        write_scalar_rgba(
            volume,
            (axis, index, width),
            presentation,
            wl,
            colormap,
            &pool.pixel_f32,
            &mut pool.rgba_u8,
        );
        egui::ColorImage::from_rgba_unmultiplied([width, height], &pool.rgba_u8)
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
        if volume.is_slice_sample_padding(axis, slice, width, index) {
            output.copy_from_slice(&[0, 0, 0, 255]);
            continue;
        }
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

#[cfg(all(not(target_arch = "wasm32"), feature = "eframe-shell"))]
fn invalid_channel_image(channels: u8) -> RgbaImage {
    tracing::error!(channels, "slice rendering requires scalar or RGB channels");
    RgbaImage::new([1, 1], vec![255, 0, 255, 255])
}

#[cfg(all(not(target_arch = "wasm32"), feature = "eframe-shell"))]
fn invalid_color_image(channels: u8) -> egui::ColorImage {
    invalid_channel_image(channels).to_color_image()
}

/// The rejection image for an RGB volume that was already reported.
#[cfg(all(not(target_arch = "wasm32"), feature = "eframe-shell"))]
fn rejected_color_image() -> egui::ColorImage {
    let mut rgba = Vec::new();
    write_invalid_image(&mut rgba);
    RgbaImage::new([1, 1], rgba).to_color_image()
}

fn write_invalid_image(rgba: &mut Vec<u8>) {
    rgba.clear();
    rgba.extend_from_slice(&[255, 0, 255, 255]);
}

#[cfg(all(test, feature = "eframe-shell"))]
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
