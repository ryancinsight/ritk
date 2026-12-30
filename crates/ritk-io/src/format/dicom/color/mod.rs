//! DICOM color volume loading.
//!
//! This module is the color-volume counterpart to the scalar DICOM loaders.
//! It preserves RGB samples in a typed `ColorVolume<f32, B, 3>` instead of forcing
//! multi-sample frames through scalar `Image<f32, B, 3>`.

use std::path::Path;

use anyhow::{bail, Context, Result};
use ritk_dicom::dataset::DicomFile;
use ritk_dicom::dataset::DicomTag;
use ritk_dicom::{
    decode_frame_with, parse_bytes_with_budget, parse_file_with, parse_file_with_budget,
    DecodeFrameRequest, NativeBackend, PixelLayout, PixelSignedness, TransferSyntaxKind,
};

use super::color_common::{
    interleave_rgb_frame, planar_configuration, read_optional, read_required, required_string,
    rgb_sample_order, sample_precision, RGB_CHANNELS,
};
use super::reader::{self, DicomReadMetadata, DicomSliceMetadata};

/// Check whether a directory contains a DICOM RGB colour series.
///
/// Iterates through the files in `path`, attempting to parse each as DICOM
/// until one succeeds (skipping non-DICOM files like `DICOMDIR`, thumbnails,
/// or hidden files). Inspects `PhotometricInterpretation` (0028,0004) and
/// `SamplesPerPixel` (0028,0002) on the first successfully parsed file.
///
/// Returns `true` for three RGB components, including JPEG 2000 YBR_RCT or
/// YBR_ICT frames decoded through the inverse component transform.
///
/// Returns `false` when the first parseable file is not RGB, or `Err` when
/// no DICOM file could be found or parsed.
pub fn is_rgb_dicom_series<P: AsRef<Path>>(path: P) -> Result<bool> {
    let dir = path.as_ref();
    let mut entries = std::fs::read_dir(dir)
        .with_context(|| format!("cannot read DICOM directory '{}'", dir.display()))?
        .filter_map(|e| e.ok())
        .filter(|e| e.path().is_file())
        .peekable();

    if entries.peek().is_none() {
        bail!("no files found in '{}'", dir.display());
    }

    // Try each file until one parses as valid DICOM — skips DICOMDIR,
    // thumbnails, and other non-DICOM files.
    for entry in entries {
        let obj = match parse_file_with::<NativeBackend, _>(entry.path()) {
            Ok(o) => o,
            Err(_) => continue,
        };

        let samples = read_optional::<usize>(&obj, DicomTag::new(0x0028, 0x0002)).unwrap_or(1);
        if samples != RGB_CHANNELS {
            return Ok(false);
        }
        let photometric = required_string(
            &obj,
            DicomTag::new(0x0028, 0x0004),
            "PhotometricInterpretation",
        )?;
        return Ok(
            TransferSyntaxKind::from_uid(obj.meta().transfer_syntax()).decodes_to_rgb(&photometric)
        );
    }

    bail!("no parseable DICOM files found in '{}'", dir.display())
}

/// Read a DICOM RGB series directory into a flat interleaved-RGB buffer.
///
/// Substrate-agnostic counterpart of [`load_color_volume_flat`] that scans a
/// directory first. The returned buffer holds `depth·rows·cols·3` `f32`
/// samples in `[depth, rows, cols, 3]` row-major order (channel fastest),
/// paired with that shape and the resolved series metadata. Only
/// byte-addressable unsigned RGB data is accepted; native color-by-plane
/// slices (PlanarConfiguration=1) are interleaved on decode. Scalar, palette,
/// YBR, CMYK, and signed color data are rejected.
pub fn load_color_volume_flat_from_path<P: AsRef<Path>>(
    path: P,
) -> Result<(Vec<f32>, [usize; 4], DicomReadMetadata)> {
    let series = reader::scan::scan_dicom_directory(path)?;
    load_color_volume_flat(series.metadata)
}

/// Decode a pre-scanned DICOM RGB series into a flat interleaved-RGB buffer.
///
/// This is the shared, substrate-free core of the DICOM colour read path: it
/// performs the pixel decode, interleaves the RGB samples into a flat `f32`
/// buffer, and validates per-slice geometry, without constructing any tensor
/// carrier. Callers wrap the buffer in their chosen image container
/// (`ritk_image::Image::from_flat`). Pixel decode uses `part10_bytes`
/// from the slice metadata when present, falling back to file-path I/O.
///
/// Returns `(flat, [depth, rows, cols, 3], metadata)` with `metadata.dimensions`
/// normalised to `[rows, cols, depth]`.
///
/// Slice metadata and optional Part-10 payloads remain borrowed during decode.
/// The first validated frame becomes the output buffer, so malformed first
/// frames do not trigger a speculative volume allocation and valid series do
/// not copy that frame into a second allocation.
pub fn load_color_volume_flat(
    metadata: DicomReadMetadata,
) -> Result<(Vec<f32>, [usize; 4], DicomReadMetadata)> {
    let (pixels, shape) = decode_color_series(&metadata)?;
    Ok((pixels, shape, metadata))
}

/// Decode a pre-scanned RGB series without taking or copying its metadata.
///
/// Returns flat interleaved samples and their depth, row, column, channel shape.
/// Cached Part-10 payloads are borrowed, falling back to slice paths if absent.
///
/// # Errors
///
/// Returns the same validation and decode errors as the owned RGB loader,
/// including an integer slice with absent, repeated or inconsistent `BitsStored`.
/// The series shares one display range, so mixed depths are refused.
pub fn decode_color_series(metadata: &DicomReadMetadata) -> Result<(Vec<f32>, [usize; 4])> {
    decode_color_series_with_budget(metadata, &super::DicomReadBudget::DEFAULT)
}

/// Decode a scanned RGB series within the caller's member and output limits.
/// # Errors
/// Returns validation, workspace or decode failures.
pub fn decode_color_series_with_budget(
    metadata: &DicomReadMetadata,
    budget: &super::DicomReadBudget,
) -> Result<(Vec<f32>, [usize; 4])> {
    budget.checked_instances(metadata.slices.len())?;
    if metadata.slices.is_empty() {
        bail!("DICOM color series is empty");
    }

    let rows = metadata.dimensions[0];
    let cols = metadata.dimensions[1];
    let depth = metadata.dimensions[2];

    if rows == 0 || cols == 0 || depth == 0 {
        bail!("DICOM color series has invalid zero dimensions");
    }

    if metadata.slices.len() != depth {
        bail!(
            "DICOM color series slice count {} does not match metadata depth {}",
            metadata.slices.len(),
            depth
        );
    }

    let frame_samples = rows
        .checked_mul(cols)
        .and_then(|n| n.checked_mul(RGB_CHANNELS))
        .context("DICOM color frame sample count overflow")?;

    let total_samples = frame_samples
        .checked_mul(depth)
        .context("DICOM color volume sample count overflow")?;

    budget.checked_decoded_bytes(
        total_samples
            .checked_mul(size_of::<f32>())
            .context("DICOM color output size overflow")?,
    )?;
    let bounded_volume_capacity =
        consus_io::bounded_capacity(total_samples, std::mem::size_of::<f32>());
    let mut volume = Vec::new();
    let mut scratch = Vec::new();
    // The viewer scales every slice by the series BitsStored, so each
    // instance must store samples at that precision (#1311).
    let series = SeriesLayout {
        rows,
        cols,
        bits_stored: metadata
            .bits_stored
            .unwrap_or(metadata.slices[0].bits_stored),
    };

    for slice in &metadata.slices {
        let frame = if let Some(ref bytes) = slice.part10_bytes {
            read_rgb_slice_samples_from_bytes(bytes, slice, series, &mut scratch, budget)
        } else {
            read_rgb_slice_samples(slice, series, &mut scratch, budget)
        }
        .with_context(|| format!("failed to decode DICOM RGB slice {:?}", slice.path))?;

        if frame.len() != frame_samples {
            bail!(
                "DICOM RGB slice {:?} returned {} samples; expected {}",
                slice.path,
                frame.len(),
                frame_samples
            );
        }

        if volume.is_empty() {
            // `rows`/`cols` are header-derived. Defer even the bounded
            // reservation until one frame has decoded to the declared
            // geometry, so a hostile short Pixel Data element fails without
            // allocating the speculative volume buffer. Reuse the decoded
            // frame as the output allocation instead of copying it.
            volume = frame;
            if bounded_volume_capacity > volume.len() {
                volume.reserve(bounded_volume_capacity - volume.len());
            }
        } else {
            volume.extend(frame);
        }
    }

    Ok((volume, [depth, rows, cols, RGB_CHANNELS]))
}

/// Geometry and stored precision every slice of a classic RGB series shares.
#[derive(Clone, Copy)]
struct SeriesLayout {
    rows: usize,
    cols: usize,
    /// BitsStored (0028,0101) of the series, which fixes the display range.
    bits_stored: u16,
}

/// Decode RGB pixel samples from a file-based DICOM slice.
fn read_rgb_slice_samples(
    slice: &DicomSliceMetadata,
    series: SeriesLayout,
    scratch: &mut Vec<f32>,
    budget: &super::DicomReadBudget,
) -> Result<Vec<f32>> {
    let obj = parse_file_with_budget::<NativeBackend, _>(&slice.path, &budget.parser())
        .with_context(|| format!("failed to open DICOM slice {:?}", slice.path))?;

    let transfer_syntax = obj.meta().transfer_syntax();
    let ts = TransferSyntaxKind::from_uid(transfer_syntax);

    validate_and_decode_rgb_slice(&obj, slice, ts, series, scratch)
}

/// Decode RGB pixel samples from in-memory Part-10 bytes (zero-disk path
/// for SCP-received instances).
fn read_rgb_slice_samples_from_bytes(
    part10_bytes: &[u8],
    slice: &DicomSliceMetadata,
    series: SeriesLayout,
    scratch: &mut Vec<f32>,
    budget: &super::DicomReadBudget,
) -> Result<Vec<f32>> {
    let obj = parse_bytes_with_budget::<NativeBackend>(part10_bytes, &budget.parser())
        .with_context(|| format!("failed to parse DICOM bytes for {:?}", slice.path))?;

    let transfer_syntax = obj.meta().transfer_syntax();
    let ts = TransferSyntaxKind::from_uid(transfer_syntax);

    validate_and_decode_rgb_slice(&obj, slice, ts, series, scratch)
}

/// Shared RGB validation and pixel-decode logic operating on an already-parsed
/// DICOM object.
///
/// Both [`read_rgb_slice_samples`] and [`read_rgb_slice_samples_from_bytes`]
/// delegate to this function after obtaining a `DicomFile` from
/// their respective parse paths. Native color-by-plane frames are
/// interleaved through `scratch`.
fn validate_and_decode_rgb_slice(
    obj: &DicomFile,
    slice: &DicomSliceMetadata,
    ts: TransferSyntaxKind,
    series: SeriesLayout,
    scratch: &mut Vec<f32>,
) -> Result<Vec<f32>> {
    let (expected_rows, expected_cols) = (series.rows, series.cols);
    if ts.is_compressed() && !ts.is_codec_supported() {
        bail!(
            "DICOM RGB series: compressed transfer syntax in slice {:?} is not supported",
            slice.path
        );
    }
    if ts.is_big_endian() {
        bail!(
            "DICOM RGB series: big-endian transfer syntax in slice {:?} is not supported",
            slice.path
        );
    }

    let rows = read_required::<usize>(obj, DicomTag::new(0x0028, 0x0010), "Rows")?;
    let cols = read_required::<usize>(obj, DicomTag::new(0x0028, 0x0011), "Columns")?;

    if rows != expected_rows || cols != expected_cols {
        bail!(
            "DICOM RGB slice {:?} dimensions {}x{} do not match series {}x{}",
            slice.path,
            rows,
            cols,
            expected_rows,
            expected_cols
        );
    }

    let samples_per_pixel = read_optional::<usize>(obj, DicomTag::new(0x0028, 0x0002)).unwrap_or(1);
    if samples_per_pixel != RGB_CHANNELS {
        bail!(
            "DICOM color volume loader supports only RGB SamplesPerPixel=3; {:?} declares SamplesPerPixel={}",
            slice.path,
            samples_per_pixel
        );
    }

    let photometric = required_string(
        obj,
        DicomTag::new(0x0028, 0x0004),
        "PhotometricInterpretation",
    )?;
    if !ts.decodes_to_rgb(&photometric) {
        bail!(
            "DICOM color volume loader supports only PhotometricInterpretation=RGB; {:?} declares {}",
            slice.path,
            photometric.trim()
        );
    }

    let sample_order = planar_configuration(obj)
        .and_then(|planar| rgb_sample_order(planar, &ts))
        .with_context(|| format!("DICOM RGB slice {:?}", slice.path))?;

    let bits_allocated =
        read_optional::<u16>(obj, DicomTag::new(0x0028, 0x0100)).unwrap_or(slice.bits_allocated);
    // The received Part 10 data can differ from the earlier scan. A missing
    // or repeated precision cannot establish the shared RGB display range.
    let bits_stored = sample_precision(obj)?;
    if !matches!(bits_allocated, 8 | 16) {
        bail!(
            "DICOM RGB color volume loader supports BitsAllocated=8 or 16; {:?} declares {}",
            slice.path,
            bits_allocated
        );
    }
    if bits_stored != series.bits_stored {
        bail!(
            "DICOM RGB series mixes sample depths: slice {:?} (SOP Instance {}) declares BitsStored={}, the series declares BitsStored={}",
            slice.path,
            slice.sop_instance_uid.as_deref().unwrap_or("unknown"),
            bits_stored,
            series.bits_stored
        );
    }

    let pixel_representation: PixelSignedness =
        read_optional::<u16>(obj, DicomTag::new(0x0028, 0x0103))
            .and_then(|v| PixelSignedness::try_from(v).ok())
            .unwrap_or(slice.pixel_representation);
    if pixel_representation != PixelSignedness::Unsigned {
        bail!(
            "DICOM RGB color volume loader supports only unsigned samples; {:?} declares PixelRepresentation={}",
            slice.path,
            u16::from(pixel_representation)
        );
    }

    let decoded = decode_frame_with::<NativeBackend>(
        obj,
        DecodeFrameRequest {
            stored_padding: None,
            frame_index: 0,
            transfer_syntax: ts,
            layout: PixelLayout {
                rows,
                cols,
                samples_per_pixel,
                bits_allocated,
                bits_stored,
                pixel_representation,
                rescale_slope: 1.0,
                rescale_intercept: 0.0,
            },
        },
    )
    .with_context(|| format!("DICOM backend decode failed for RGB slice {:?}", slice.path))?;

    let pixel_count = rows
        .checked_mul(cols)
        .context("DICOM RGB slice pixel count overflow")?;
    let mut pixels = decoded.pixels;
    interleave_rgb_frame(sample_order, &mut pixels, pixel_count, scratch)
        .with_context(|| format!("DICOM RGB slice {:?}", slice.path))?;
    Ok(pixels)
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_codec_planar;
#[cfg(test)]
mod tests_planar;
#[cfg(test)]
mod tests_planar_wide;
#[cfg(test)]
mod tests_precision;
