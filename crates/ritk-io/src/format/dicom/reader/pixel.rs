//! Per-slice pixel decoding for the DICOM series reader.

use std::fmt;

use anyhow::{bail, Context, Result};
use ritk_dicom::dataset::DicomFile;
use ritk_dicom::dataset::DicomTag;
#[cfg(test)]
use ritk_dicom::{decode_native_pixel_bytes_checked, PixelSignedness};
use ritk_dicom::{
    parse_bytes_with_budget, parse_file_with_budget, DecodeFrameRequest, NativeBackend,
    ParseBudget, PixelLayout, TransferSyntaxKind,
};

use ritk_codecs::pixel_layout::StoredPaddingMask;

use super::types::DicomSliceMetadata;

/// Decode raw pixel bytes into f32 values applying per-slice rescale LUT.
///
/// # Invariants
/// - `bits_allocated=8`: each byte is one unsigned sample.
/// - `bits_allocated` selects the byte container width.
/// - `bits_stored` selects the meaningful magnitude and two's-complement sign bit.
///
/// Mathematical derivation: F(x) = x × RescaleSlope + RescaleIntercept
/// per DICOM PS3.3 C.7.6.3.1.4.
#[cfg(test)]
pub(super) fn decode_pixel_bytes(
    bytes: &[u8],
    bits_allocated: u16,
    bits_stored: u16,
    pixel_representation: PixelSignedness,
    slope: f32,
    intercept: f32,
) -> Vec<f32> {
    let bytes_per_sample = usize::from(bits_allocated / 8);
    decode_native_pixel_bytes_checked(
        bytes,
        PixelLayout {
            rows: 1,
            cols: bytes.len() / bytes_per_sample,
            samples_per_pixel: 1,
            bits_allocated,
            bits_stored,
            pixel_representation,
            rescale_slope: slope,
            rescale_intercept: intercept,
        },
    )
    .expect("invariant: test helper receives complete byte-addressable samples")
}

pub(super) fn ensure_scalar_samples_per_pixel(
    samples_per_pixel: usize,
    source: impl fmt::Display,
) -> Result<()> {
    if samples_per_pixel == 1 {
        return Ok(());
    }
    bail!(
        "DICOM scalar volume loader supports only SamplesPerPixel=1; {source} declares \
         SamplesPerPixel={samples_per_pixel}. Decode RGB/color frames through the codec \
         boundary or a color-volume loader"
    )
}

pub(super) fn read_slice_pixels(
    slice: &DicomSliceMetadata,
    budget: &ParseBudget,
    destination: &mut [f32],
) -> Result<StoredPaddingMask> {
    let obj = if let Some(bytes) = &slice.part10_bytes {
        parse_bytes_with_budget::<NativeBackend>(bytes, budget)
            .with_context(|| format!("failed to parse DICOM bytes for {:?}", slice.path))?
    } else {
        parse_file_with_budget::<NativeBackend, _>(&slice.path, budget)
            .with_context(|| format!("failed to open DICOM slice {:?}", slice.path))?
    };
    decode_pixels_from_object(&obj, slice, destination)
}

pub(super) fn decode_pixels_from_object(
    obj: &DicomFile,
    slice: &DicomSliceMetadata,
    destination: &mut [f32],
) -> Result<StoredPaddingMask> {
    let ts = slice
        .transfer_syntax_uid
        .as_deref()
        .map(TransferSyntaxKind::from_uid)
        .unwrap_or_else(|| TransferSyntaxKind::from_uid(obj.meta().transfer_syntax()));

    let rows = obj
        .element(DicomTag::new(0x0028, 0x0010))
        .with_context(|| format!("Rows (0028,0010) absent in {:?}", slice.path))?
        .to_str()
        .with_context(|| format!("Rows (0028,0010) unreadable in {:?}", slice.path))?
        .trim()
        .parse::<usize>()
        .with_context(|| format!("Rows (0028,0010) invalid in {:?}", slice.path))?;

    let cols = obj
        .element(DicomTag::new(0x0028, 0x0011))
        .with_context(|| format!("Columns (0028,0011) absent in {:?}", slice.path))?
        .to_str()
        .with_context(|| format!("Columns (0028,0011) unreadable in {:?}", slice.path))?
        .trim()
        .parse::<usize>()
        .with_context(|| format!("Columns (0028,0011) invalid in {:?}", slice.path))?;

    let samples_per_pixel = obj
        .element(DicomTag::new(0x0028, 0x0002))
        .ok()
        .and_then(|e| e.to_str().ok())
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(1);

    ensure_scalar_samples_per_pixel(samples_per_pixel, slice.path.display())?;

    NativeBackend::decode_frame_into(
        obj,
        DecodeFrameRequest {
            frame_index: 0,
            transfer_syntax: ts,
            stored_padding: slice.stored_padding,
            layout: PixelLayout {
                rows,
                cols,
                samples_per_pixel,
                bits_allocated: slice.bits_allocated,
                bits_stored: slice.bits_stored,
                pixel_representation: slice.pixel_representation,
                rescale_slope: slice.rescale_slope,
                rescale_intercept: slice.rescale_intercept,
            },
        },
        destination,
    )
    .with_context(|| format!("DICOM backend decode failed for slice {:?}", slice.path))
}
