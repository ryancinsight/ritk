//! DICOM image contract for decoded JPEG-LS samples.

use anyhow::{bail, Context, Result};

use super::decoder::JpegLsDecoder;
use super::parser::parse_jpeg_ls_headers;
use std::ops::RangeInclusive;

use crate::pixel_layout::{decode_compressed_samples, StoredPaddingMask};
use crate::PixelLayout;

/// Decode a JPEG-LS encapsulated DICOM frame.
///
/// `fragment` is the complete JPEG-LS frame byte stream from SOI through EOI.
/// `layout` is the DICOM pixel layout contract used for final native-byte
/// conversion and modality LUT application.
pub fn decode_jpeg_ls_fragment(fragment: &[u8], layout: PixelLayout) -> Result<Vec<f32>> {
    Ok(decode_jpeg_ls_with_padding(fragment, layout, false, None)?.0)
}

/// Decode a lossless (.80) DICOM frame, rejecting nonzero JPEG-LS NEAR.
pub fn decode_jpeg_ls_lossless_fragment(fragment: &[u8], layout: PixelLayout) -> Result<Vec<f32>> {
    Ok(decode_jpeg_ls_with_padding(fragment, layout, true, None)?.0)
}

/// Decode a JPEG-LS frame and mark samples whose stored integer lies in `padding`.
///
/// `lossless` rejects nonzero NEAR. The range is compared before the modality
/// transform; near-lossless frames are tested on the decoded integer, as for
/// lossy JPEG 2000. Like JPEG 2000, a range requires a monochrome layout.
///
/// # Errors
/// Returns the decode errors of [`decode_jpeg_ls_fragment`], an error for a
/// range with RGB samples, or an allocation error while marking padding.
pub fn decode_jpeg_ls_with_padding(
    fragment: &[u8],
    layout: PixelLayout,
    lossless: bool,
    padding: Option<RangeInclusive<i64>>,
) -> Result<(Vec<f32>, StoredPaddingMask)> {
    let mut decoder = JpegLsDecoder::new();
    let scan_data =
        parse_jpeg_ls_headers(&mut decoder, fragment).context("Failed to parse JPEG-LS headers")?;

    if decoder.width != layout.cols || decoder.height != layout.rows {
        bail!(
            "JPEG-LS dimensions {}x{} do not match DICOM layout {}x{}",
            decoder.width,
            decoder.height,
            layout.cols,
            layout.rows
        );
    }
    if decoder.bits_per_sample != u32::from(layout.bits_stored) {
        bail!(
            "JPEG-LS precision {} does not match DICOM BitsStored={}",
            decoder.bits_per_sample,
            layout.bits_stored
        );
    }

    if layout.samples_per_pixel == 3 {
        anyhow::ensure!(
            layout.pixel_representation == crate::PixelSignedness::Unsigned,
            "DICOM RGB JPEG-LS must use unsigned samples"
        );
        anyhow::ensure!(
            matches!(layout.bits_allocated, 8 | 16),
            "DICOM RGB JPEG-LS BitsAllocated must be 8 or 16"
        );
        layout.bytes_per_frame()?;
        layout.validate_rescale_parameters()?;
        anyhow::ensure!(
            padding.is_none(),
            "JPEG-LS padding requires a monochrome layout"
        );
        let pixels = super::rgb::decode_rgb(&mut decoder, scan_data, layout, lossless)?;
        let samples = pixels.len();
        return Ok((pixels, StoredPaddingMask::new(samples)));
    }
    anyhow::ensure!(
        !lossless || decoder.near == 0,
        "DICOM JPEG-LS Lossless requires NEAR=0"
    );

    let decoded_bytes = decoder
        .decode_fragment(scan_data)
        .context("JPEG-LS decode failed")?;

    let sample_precision = u8::try_from(decoder.bits_per_sample)
        .context("JPEG-LS precision does not fit the supported sample representation")?;
    let bytes_per_sample = usize::from(sample_precision).div_ceil(8);
    let samples = decoded_bytes.chunks_exact(bytes_per_sample).map(|sample| {
        if bytes_per_sample == 1 {
            u16::from(sample[0])
        } else {
            u16::from_le_bytes([sample[0], sample[1]])
        }
    });
    decode_compressed_samples(samples, sample_precision, layout, padding.as_ref())
}
