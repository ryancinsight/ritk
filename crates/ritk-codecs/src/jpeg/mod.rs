//! JPEG frame decoding for encapsulated DICOM fragments.
//!
//! # Contract
//! The JPEG decoder produces integer sample values in image raster order. RITK
//! validates that the decoded raster shape and sample representation match the
//! DICOM metadata, interprets signed samples using the precision declared by
//! the JPEG frame, then applies the same linear modality LUT used by native
//! uncompressed pixel data: `output = sample * slope + intercept`. RGB output
//! is preserved as interleaved full-precision samples in raster order.
//!
use anyhow::{bail, Context, Result};
use consus_raster::{jpeg, Compression, DecodeLimits, DecodedImage, PixelFormat};

use std::ops::RangeInclusive;

use crate::pixel_layout::{
    decode_compressed_samples, encode_grayscale_stored_bytes, PixelSignedness, StoredPaddingMask,
};
use crate::PixelLayout;

pub mod lossless;
pub use lossless::{encode_grayscale_jpeg_lossless, JpegLosslessPrediction};

/// Decode one JPEG fragment using the supplied DICOM pixel layout.
///
/// The encoded raster is decoded without applying display-orientation
/// metadata. Its dimensions, component count, and sample width must match the
/// DICOM layout. Signed interpretation uses the JPEG frame precision rather
/// than the storage container width, and the modality rescale is then applied
/// from `layout`. Grayscale lossless JPEG may use all allocated bits
/// for coding when every decoded value fits the declared stored precision.
/// An odd-length JPEG may have one padding byte after EOI, either zero or a
/// repeated marker byte found in some DICOM exports.
///
/// # Errors
///
/// Returns an error for malformed, unsupported, truncated, or over-limit JPEG
/// data, for a mismatch with `layout`, or for invalid rescale parameters.
pub fn decode_jpeg_fragment(fragment: &[u8], layout: PixelLayout) -> Result<Vec<f32>> {
    Ok(decode_jpeg_fragment_with_padding(fragment, layout, None)?.0)
}

/// Decode one JPEG fragment and mark samples whose stored integer lies in `padding`.
///
/// The range is compared before the modality transform. Lossy (DCT) frames
/// are tested on the decoded integer, as for lossy JPEG 2000.
///
/// # Errors
/// Returns the errors of [`decode_jpeg_fragment`], or an allocation error
/// while marking the first padding sample.
pub fn decode_jpeg_fragment_with_padding(
    fragment: &[u8],
    layout: PixelLayout,
    padding: Option<RangeInclusive<i64>>,
) -> Result<(Vec<f32>, StoredPaddingMask)> {
    let limits = decode_limits(fragment, layout)?;
    let codestream = strip_dicom_padding(fragment);
    let decoded =
        jpeg::decode(codestream, limits).context("failed to decode DICOM JPEG fragment")?;
    if !matches!(decoded.compression(), Compression::Lossless)
        && layout.pixel_representation.is_signed()
    {
        bail!("lossy JPEG DCT does not support signed DICOM pixel representation");
    }
    let bytes_per_sample = validate_jpeg_layout(&decoded, layout)?;
    let stored_precision = u8::try_from(layout.bits_stored).context("invalid JPEG BitsStored")?;
    decode_jpeg_samples(
        &decoded,
        stored_precision,
        bytes_per_sample,
        layout,
        padding.as_ref(),
    )
}

/// Encode one frame as a DICOM encapsulated baseline JPEG fragment.
///
/// This is the write half of [`decode_jpeg_fragment`]: the same `layout` that
/// describes how to read a frame back describes how to write it. Samples arrive
/// in the modality domain and are mapped back through the inverse rescale, so a
/// frame written and re-read returns the values it started with up to the lossy
/// DCT step.
///
/// Only eight-bit unsigned grayscale is encodable, because that is what the
/// pure-Rust provider encodes; every other DICOM JPEG flavour the reader accepts
/// (RGB, 12/16-bit, signed) has no encoder here and is rejected rather than
/// silently narrowed.
///
/// A DICOM encapsulated fragment must have even length, so a single pad byte is
/// appended when the codestream is odd. [`decode_jpeg_fragment`] removes that
/// trailing byte when reading the fragment.
///
/// # Errors
///
/// Returns an error when `layout` is not eight-bit unsigned grayscale, when the
/// sample count does not match `layout`, when the rescale is not invertible, or
/// when the provider rejects the request.
pub fn encode_jpeg_fragment(samples: &[f32], layout: PixelLayout, quality: u8) -> Result<Vec<u8>> {
    validate_encodable_layout(layout)?;
    let pixels = encode_grayscale_stored_bytes(samples.iter().copied(), layout)?;
    let width = u32::try_from(layout.cols).context("DICOM JPEG columns exceed u32")?;
    let height = u32::try_from(layout.rows).context("DICOM JPEG rows exceed u32")?;
    let mut fragment = jpeg::encode_gray(&pixels, width, height, quality)
        .context("failed to encode DICOM JPEG fragment")?;
    if !fragment.len().is_multiple_of(2) {
        fragment.push(0);
    }
    Ok(fragment)
}

fn validate_encodable_layout(layout: PixelLayout) -> Result<()> {
    layout.pixels_per_frame()?;
    layout.validate_rescale_parameters()?;
    if layout.samples_per_pixel != 1 {
        bail!(
            "JPEG baseline encoding is grayscale only; layout declares {} samples per pixel",
            layout.samples_per_pixel
        );
    }
    if layout.bits_allocated != 8 {
        bail!(
            "JPEG baseline encoding is eight-bit only; layout allocates {} bits",
            layout.bits_allocated
        );
    }
    if layout.bits_stored != 8 {
        bail!(
            "JPEG baseline encoding is eight-bit only; layout stores {} bits",
            layout.bits_stored
        );
    }
    if layout.pixel_representation != PixelSignedness::Unsigned {
        bail!("JPEG baseline encoding cannot represent signed DICOM samples");
    }
    Ok(())
}

fn strip_dicom_padding(fragment: &[u8]) -> &[u8] {
    if fragment.len().is_multiple_of(2) && matches!(fragment, [.., 0xff, 0xd9, 0x00 | 0xd9 | 0xff])
    {
        &fragment[..fragment.len() - 1]
    } else {
        fragment
    }
}

fn decode_limits(fragment: &[u8], layout: PixelLayout) -> Result<DecodeLimits> {
    layout.bytes_per_frame()?;
    let pixels = layout.pixels_per_frame()?;
    let width = u32::try_from(layout.cols).context("DICOM JPEG columns exceed u32")?;
    let height = u32::try_from(layout.rows).context("DICOM JPEG rows exceed u32")?;
    let max_working_bytes = jpeg::working_storage_bound(width, height)
        .context("failed to derive DICOM JPEG working storage bound")?;

    Ok(DecodeLimits {
        max_encoded_bytes: fragment.len().max(1),
        max_dimension: width.max(height).max(1),
        max_pixels: pixels,
        max_working_bytes,
    })
}

fn validate_jpeg_layout(decoded: &DecodedImage, layout: PixelLayout) -> Result<usize> {
    let width =
        usize::try_from(decoded.width()).context("JPEG width exceeds the host address space")?;
    let height =
        usize::try_from(decoded.height()).context("JPEG height exceeds the host address space")?;
    let pixel_format = decoded.format();
    let sample_precision = decoded.sample_precision();
    let decoded_len = decoded.pixels().len();
    if width != layout.cols || height != layout.rows {
        bail!(
            "JPEG dimensions {}x{} do not match DICOM layout {}x{}",
            width,
            height,
            layout.cols,
            layout.rows
        );
    }
    let (expected_samples_per_pixel, bytes_per_sample, precision_range) = match pixel_format {
        PixelFormat::Gray => (1, 1, 2..=8),
        PixelFormat::GrayWide => (1, 2, 9..=16),
        PixelFormat::Rgb => (3, 1, 8..=8),
        PixelFormat::RgbWide => (3, 2, 12..=12),
        _ => bail!("JPEG decoder returned an unsupported pixel format"),
    };
    if !precision_range.contains(&sample_precision) {
        bail!(
            "JPEG decoded format {:?} is incompatible with sample precision {}",
            pixel_format,
            sample_precision
        );
    }
    // Some lossless CT exports code the allocated word. The shared
    // sample converter checks every word against BitsStored before rescaling.
    let uses_allocated_word = decoded.compression() == Compression::Lossless
        && pixel_format == PixelFormat::GrayWide
        && u16::from(sample_precision) == layout.bits_allocated
        && layout.bits_stored < layout.bits_allocated;
    if layout.bits_stored != u16::from(sample_precision) && !uses_allocated_word {
        bail!(
            "JPEG sample precision {} does not match DICOM BitsStored={}",
            sample_precision,
            layout.bits_stored
        );
    }
    if layout.samples_per_pixel != expected_samples_per_pixel {
        bail!(
            "JPEG decoded format {:?} requires samples_per_pixel={}; layout declares {}",
            pixel_format,
            expected_samples_per_pixel,
            layout.samples_per_pixel
        );
    }

    let expected_bytes = layout
        .samples_per_frame()?
        .checked_mul(bytes_per_sample)
        .context("JPEG decoded byte length overflow")?;
    if decoded_len != expected_bytes {
        bail!(
            "JPEG decoder returned {} bytes; expected {} bytes for decoded format {:?}",
            decoded_len,
            expected_bytes,
            pixel_format
        );
    }
    Ok(bytes_per_sample)
}

fn decode_jpeg_samples(
    decoded: &DecodedImage,
    sample_precision: u8,
    bytes_per_sample: usize,
    layout: PixelLayout,
    padding: Option<&RangeInclusive<i64>>,
) -> Result<(Vec<f32>, StoredPaddingMask)> {
    let bytes = decoded.pixels();
    if !matches!(bytes_per_sample, 1 | 2) {
        bail!(
            "JPEG sample representation precision={} bytes_per_sample={} is unsupported",
            sample_precision,
            bytes_per_sample
        );
    }
    if !bytes.len().is_multiple_of(bytes_per_sample) {
        bail!(
            "JPEG decoder returned {} bytes, not divisible by bytes_per_sample={}",
            bytes.len(),
            bytes_per_sample
        );
    }
    let samples = bytes.chunks_exact(bytes_per_sample).map(|sample| {
        if bytes_per_sample == 1 {
            u16::from(sample[0])
        } else {
            u16::from_ne_bytes([sample[0], sample[1]])
        }
    });
    if layout.pixel_representation.is_signed() && sample_precision < decoded.sample_precision() {
        // A wider lossless carrier may hold either the low-order representation
        // or its signed extension. The sign belongs to BitsStored.
        let mask = u16::MAX >> (16 - sample_precision);
        let sign = 1 << (sample_precision - 1);
        let normalized = samples.map(|raw| {
            let low = raw & mask;
            if raw == low || (low & sign != 0 && raw == (low | !mask)) {
                low
            } else {
                raw
            }
        });
        return decode_compressed_samples(normalized, sample_precision, layout, padding);
    }
    decode_compressed_samples(samples, sample_precision, layout, padding)
}

#[cfg(test)]
#[path = "tests_jpeg_decode.rs"]
mod tests_decode;

#[cfg(test)]
#[path = "tests_jpeg_encode.rs"]
mod tests_encode;
