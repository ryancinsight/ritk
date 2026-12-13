use anyhow::{bail, Context, Result};
use ritk_dicom::dataset::Dataset;
use ritk_dicom::dataset::DicomTag;
use ritk_dicom::dataset::Value;
use ritk_dicom::{parse_file_with, NativeBackend};
use std::path::Path;

use super::fractional::{FractionalCoding, FractionalType};
use super::label_identity::read_label_id;
use super::types::{
    DicomSegmentInfo, DicomSegmentation, SegmentAlgorithmType, SegmentationType, SEG_SOP_CLASS_UID,
};
use crate::format::dicom::tag_parse::read_nested_scalar;

/// Read a DICOM Segmentation Storage file at `path` into [`DicomSegmentation`].
///
/// # Errors
/// - `path` does not exist or is not readable.
/// - The file's MediaStorageSOPClassUID is not `1.2.840.10008.5.1.4.1.1.66.4`.
/// - Required tags (Rows, Columns, BitsAllocated, PixelData) are absent.
/// - Segmentation Type is neither BINARY nor FRACTIONAL (e.g. LABELMAP).
/// - A FRACTIONAL object has only one of Segmentation Fractional Type and
///   Maximum Fractional Value, or an invalid value in either (PS3.3 C.8.20.2).
/// - PixelData length is inconsistent with declared frame geometry.
pub fn read_dicom_seg<P: AsRef<Path>>(path: P) -> Result<DicomSegmentation> {
    let path = path.as_ref();

    let obj = parse_file_with::<NativeBackend, _>(path)
        .with_context(|| format!("open DICOM file: {}", path.display()))?;
    decode(&obj)
}

impl crate::DicomReadMetadata {
    /// Read a SEG sharing the coordinate frame of this image stack (PS3.3 A.51.1).
    /// The stack must have a common study and frame. Only the frame must
    /// match the SEG. Callers still need to validate spatial sampling.
    ///
    /// # Errors
    /// Reject absent, invalid or inconsistent identities and any
    /// [SEG decoding error](read_dicom_seg). Use [read_dicom_seg] for
    /// standalone files without an established image reference.
    pub fn read_segmentation(&self, path: impl AsRef<Path>) -> Result<DicomSegmentation> {
        let (_, frame) = self
            .common_spatial_reference()
            .context("missing or inconsistent image frame of reference")?;
        // Check the same object whose pixels will be decoded. Equality to
        // the validated stack UID proves scalar UID syntax and length.
        let obj = parse_file_with::<NativeBackend, _>(path).context("cannot parse DICOM SEG")?;
        let matched = obj
            .get(DicomTag::new(0x0020, 0x0052))
            .filter(|entry| entry.vr() == ritk_dicom::dataset::VR::UI)
            .and_then(|entry| entry.to_str().ok())
            .is_some_and(|value| value == frame);
        if !matched {
            bail!("missing, invalid or mismatched SEG frame of reference");
        }
        // Keep file-controlled values out of the workstation status line.
        decode(&obj).context("invalid or unsupported DICOM SEG")
    }
}

fn decode(obj: &ritk_dicom::dataset::DicomFile) -> Result<DicomSegmentation> {
    let sop = obj.meta().media_storage_sop_class_uid();
    let sop = sop.trim_end_matches('\0').trim();
    if sop != SEG_SOP_CLASS_UID {
        bail!("SOP Class {} is not Segmentation Storage", sop);
    }

    let rows: usize = obj
        .element(DicomTag::new(0x0028, 0x0010))
        .ok()
        .and_then(|e| e.to_str().ok().and_then(|s| s.trim().parse().ok()))
        .ok_or_else(|| anyhow::anyhow!("missing or unparseable Rows (0028,0010)"))?;

    let cols: usize = obj
        .element(DicomTag::new(0x0028, 0x0011))
        .ok()
        .and_then(|e| e.to_str().ok().and_then(|s| s.trim().parse().ok()))
        .ok_or_else(|| anyhow::anyhow!("missing or unparseable Columns (0028,0011)"))?;

    let n_frames: usize = obj
        .element(DicomTag::new(0x0028, 0x0008))
        .ok()
        .and_then(|e| e.to_num::<i32>().ok())
        .map(|v| v.max(1) as usize)
        .unwrap_or(1);

    let bits_allocated: u16 = obj
        .element(DicomTag::new(0x0028, 0x0100))
        .ok()
        .and_then(|e| e.to_str().ok().and_then(|s| s.trim().parse().ok()))
        .unwrap_or(1);

    let segmentation_type = match read_trimmed(obj, DicomTag::new(0x0062, 0x0001)) {
        None => SegmentationType::Binary,
        Some(value) => SegmentationType::from_dicom_str(&value).with_context(|| {
            format!("Segmentation Type (0062,0001) {value} is not supported; ritk reads BINARY and FRACTIONAL")
        })?,
    };
    let fractional = parse_fractional_coding(obj, &segmentation_type)?;

    tracing::debug!(
        "read_dicom_seg: header rows={} cols={} n_frames={} bits_allocated={} seg_type={}",
        rows,
        cols,
        n_frames,
        bits_allocated,
        segmentation_type.as_dicom_str()
    );

    let segments = parse_segment_sequence(obj);
    let (frame_segment_numbers, image_position_per_frame) =
        parse_per_frame_functional_groups(obj, n_frames);
    let (image_orientation, pixel_spacing, slice_thickness) = parse_shared_functional_groups(obj);

    let px_bytes = obj
        .element(DicomTag::new(0x7FE0, 0x0010))
        .context("missing PixelData (7FE0,0010)")?
        .to_bytes()
        .context("PixelData to_bytes")?;

    let pixel_data = unpack_pixel_data(
        &px_bytes,
        n_frames,
        rows,
        cols,
        bits_allocated,
        &segmentation_type,
    );
    let pixel_data = pixel_data?;

    Ok(DicomSegmentation {
        rows,
        cols,
        n_frames,
        bits_allocated,
        segmentation_type,
        fractional,
        segments,
        frame_segment_numbers,
        pixel_data,
        image_position_per_frame,
        image_orientation,
        pixel_spacing,
        slice_thickness,
    })
}

/// Read a string element at this level, trimmed of padding.
fn read_trimmed(obj: &Dataset, tag: DicomTag) -> Option<String> {
    obj.element(tag)
        .ok()
        .and_then(|e| e.to_str().ok())
        .map(|s| s.trim_end_matches('\0').trim().to_owned())
}

/// Read Segmentation Fractional Type (0062,0010) and Maximum Fractional Value
/// (0062,000E), Type 1C for FRACTIONAL (PS3.3 C.8.20.2).
///
/// A FRACTIONAL object without either attribute is the form ritk wrote before
/// #1472; it is accepted as `None` and read as nonzero-inside. Any other
/// incomplete or invalid coding is refused rather than guessed.
fn parse_fractional_coding(
    obj: &Dataset,
    segmentation_type: &SegmentationType,
) -> Result<Option<FractionalCoding>> {
    if *segmentation_type != SegmentationType::Fractional {
        return Ok(None);
    }
    let kind = read_trimmed(obj, DicomTag::new(0x0062, 0x0010));
    let maximum = obj.element(DicomTag::new(0x0062, 0x000E)).ok();
    if kind.is_none() && maximum.is_none() {
        tracing::warn!(
            "FRACTIONAL DICOM-SEG lacks Segmentation Fractional Type and Maximum Fractional \
             Value; reading nonzero samples as inside"
        );
        return Ok(None);
    }
    let kind =
        kind.context("FRACTIONAL DICOM-SEG lacks Segmentation Fractional Type (0062,0010)")?;
    let kind = FractionalType::from_dicom_str(&kind).with_context(|| {
        format!("Segmentation Fractional Type (0062,0010) {kind} is not PROBABILITY or OCCUPANCY")
    })?;
    let maximum = maximum
        .context("FRACTIONAL DICOM-SEG lacks Maximum Fractional Value (0062,000E)")?
        .to_num::<u16>()
        .context("Maximum Fractional Value (0062,000E) is not an unsigned 16-bit value")?;
    // BitsStored is 8 for FRACTIONAL, so 1.0 is coded by a value in 1..=255.
    let coding = u8::try_from(maximum)
        .ok()
        .and_then(|maximum| FractionalCoding::new(kind, maximum))
        .with_context(|| {
            format!("Maximum Fractional Value (0062,000E) {maximum} is outside 1..=255")
        })?;
    Ok(Some(coding))
}

/// Parse `\`-separated DICOM Decimal String into a fixed-size `f64` array.
fn parse_ds_backslash<const N: usize>(s: &str) -> Option<[f64; N]> {
    let parts: Vec<f64> = s
        .trim()
        .split('\\')
        .filter_map(|p| p.trim().parse::<f64>().ok())
        .collect();
    if parts.len() >= N {
        let mut arr = [0.0_f64; N];
        arr.copy_from_slice(&parts[..N]);
        Some(arr)
    } else {
        None
    }
}

/// Navigate `item → seq_tag → items[0] → inner_tag` and parse as DS array.
fn read_nested_ds<const N: usize>(
    item: &Dataset,
    seq_tag: DicomTag,
    inner_tag: DicomTag,
) -> Option<[f64; N]> {
    let elem = item.element(seq_tag).ok()?;
    if let Value::Sequence(seq) = elem.value() {
        let inner = seq.items().first()?;
        inner
            .element(inner_tag)
            .ok()?
            .to_str()
            .ok()
            .and_then(|s| parse_ds_backslash::<N>(&s))
    } else {
        None
    }
}

/// Extract `Vec<DicomSegmentInfo>` from SegmentSequence (0062,0002).
fn parse_segment_sequence(obj: &Dataset) -> Vec<DicomSegmentInfo> {
    let elem = match obj.element(DicomTag::new(0x0062, 0x0002)) {
        Ok(e) => e,
        Err(_) => return Vec::new(),
    };
    let seq = match elem.value() {
        Value::Sequence(s) => s,
        _ => return Vec::new(),
    };
    seq.items()
        .iter()
        .map(|item: &Dataset| {
            let segment_number = item
                .element(DicomTag::new(0x0062, 0x0004))
                .ok()
                .and_then(|e| e.to_num::<u16>().ok())
                .unwrap_or(0);
            let segment_label = item
                .element(DicomTag::new(0x0062, 0x0005))
                .ok()
                .and_then(|e| {
                    e.to_str()
                        .ok()
                        .map(|s: std::borrow::Cow<str>| s.trim().to_owned())
                })
                .unwrap_or_default();
            let segment_description = item
                .element(DicomTag::new(0x0062, 0x0006))
                .ok()
                .and_then(|e| {
                    e.to_str()
                        .ok()
                        .map(|s: std::borrow::Cow<str>| s.trim().to_owned())
                })
                .filter(|s: &String| !s.is_empty());
            let algorithm_type = item
                .element(DicomTag::new(0x0062, 0x0008))
                .ok()
                .and_then(|e| {
                    e.to_str()
                        .ok()
                        .map(|s: std::borrow::Cow<str>| s.trim().to_owned())
                })
                .filter(|s: &String| !s.is_empty())
                .map(|s| SegmentAlgorithmType::from_dicom_str(&s));
            DicomSegmentInfo {
                segment_number,
                label_id: read_label_id(item),
                segment_label,
                segment_description,
                algorithm_type,
            }
        })
        .collect()
}

/// Referenced Segment Number from a functional-group item's Segment
/// Identification Sequence (0062,000A) → (0062,000B).
fn referenced_segment_number(fg_item: &Dataset) -> Option<u16> {
    let e = fg_item.element(DicomTag::new(0x0062, 0x000A)).ok()?;
    let Value::Sequence(seq) = e.value() else {
        return None;
    };
    seq.items()
        .first()?
        .element(DicomTag::new(0x0062, 0x000B))
        .ok()?
        .to_num::<u16>()
        .ok()
}

/// Extract per-frame segment numbers and image positions from (5200,9230).
///
/// The Segment Identification functional group (PS3.3 C.8.20.3) may sit in the
/// Shared Functional Groups (5200,9229) instead, as PS3.3 C.7.6.16 allows for
/// any functional group whose value every frame shares; a frame without its own
/// reference uses the shared one.
fn parse_per_frame_functional_groups(
    obj: &Dataset,
    n_frames: usize,
) -> (Vec<u16>, Vec<Option<[f64; 3]>>) {
    let sequence_items = |tag: DicomTag| -> Vec<Dataset> {
        obj.element(tag)
            .ok()
            .and_then(|e| {
                if let Value::Sequence(seq) = e.value() {
                    Some(seq.items().to_vec())
                } else {
                    None
                }
            })
            .unwrap_or_default()
    };
    let pf_items = sequence_items(DicomTag::new(0x5200, 0x9230));
    let shared_segment = sequence_items(DicomTag::new(0x5200, 0x9229))
        .first()
        .and_then(referenced_segment_number);

    let mut seg_numbers = Vec::with_capacity(n_frames);
    let mut positions = Vec::with_capacity(n_frames);

    for k in 0..n_frames {
        if let Some(pf_item) = pf_items.get(k) {
            let seg_num = referenced_segment_number(pf_item)
                .or(shared_segment)
                .unwrap_or(0);

            let pos = read_nested_ds::<3>(
                pf_item,
                DicomTag::new(0x0020, 0x9113),
                DicomTag::new(0x0020, 0x0032),
            );

            seg_numbers.push(seg_num);
            positions.push(pos);
        } else {
            seg_numbers.push(shared_segment.unwrap_or(0));
            positions.push(None);
        }
    }

    (seg_numbers, positions)
}

/// Extract orientation, pixel spacing, and slice thickness from shared FG (5200,9229).
fn parse_shared_functional_groups(
    obj: &Dataset,
) -> (Option<[f64; 6]>, Option<[f64; 2]>, Option<f64>) {
    let shared_item: Option<Dataset> =
        obj.element(DicomTag::new(0x5200, 0x9229))
            .ok()
            .and_then(|e| {
                if let Value::Sequence(seq) = e.value() {
                    seq.items().first().cloned()
                } else {
                    None
                }
            });

    let item = match shared_item {
        Some(i) => i,
        None => return (None, None, None),
    };

    let orientation = read_nested_ds::<6>(
        &item,
        DicomTag::new(0x0020, 0x9116),
        DicomTag::new(0x0020, 0x0037),
    );
    let pixel_spacing = read_nested_ds::<2>(
        &item,
        DicomTag::new(0x0028, 0x9110),
        DicomTag::new(0x0028, 0x0030),
    );
    let slice_thickness = read_nested_scalar::<f64>(
        &item,
        DicomTag::new(0x0028, 0x9110),
        DicomTag::new(0x0018, 0x0050),
    );

    (orientation, pixel_spacing, slice_thickness)
}

/// Unpack raw PixelData bytes into per-frame decoded pixel vectors.
///
/// # BINARY unpacking (BitsAllocated == 1)
///
/// Frames form one contiguous stream of bits without individual padding.
/// Pixel i of frame f:
///   index    = f * rows * cols + i
///   raw_byte = px_bytes[index / 8]
///   bit      = index % 8
///   value    = (raw_byte >> bit) & 1
///
/// # FRACTIONAL (BitsAllocated == 8)
///
/// Pixel i of frame f = px_bytes[f * rows * cols + i]
fn unpack_pixel_data(
    px_bytes: &[u8],
    n_frames: usize,
    rows: usize,
    cols: usize,
    bits_allocated: u16,
    segmentation_type: &SegmentationType,
) -> Result<Vec<Vec<u8>>> {
    let n_pixels = rows.checked_mul(cols).context("SEG frame size overflows")?;
    let sample_count = n_frames
        .checked_mul(n_pixels)
        .context("SEG sample count overflows")?;
    if n_pixels == 0 || n_frames == 0 {
        bail!("SEG dimensions must be non-zero");
    }

    match (bits_allocated, segmentation_type) {
        (1, SegmentationType::Binary) => {
            let expected = sample_count.div_ceil(8);
            if px_bytes.len() < expected {
                bail!(
                    "PixelData too short for BINARY: got {} bytes, need {}",
                    px_bytes.len(),
                    expected
                );
            }
            let mut frames = Vec::with_capacity(n_frames);
            for f in 0..n_frames {
                let base = f * n_pixels;
                let mut decoded = Vec::with_capacity(n_pixels);
                for i in 0..n_pixels {
                    let index = base + i;
                    let byte_idx = index / 8;
                    let bit_pos = index % 8;
                    let v = (px_bytes[byte_idx] >> bit_pos) & 1;
                    decoded.push(v);
                }
                frames.push(decoded);
            }
            Ok(frames)
        }
        (8, SegmentationType::Fractional) => {
            let frame_bytes = n_pixels;
            let expected = sample_count;
            if px_bytes.len() < expected {
                bail!(
                    "PixelData too short for FRACTIONAL: got {} bytes, need {}",
                    px_bytes.len(),
                    expected
                );
            }
            let frames = (0..n_frames)
                .map(|f| px_bytes[f * frame_bytes..(f + 1) * frame_bytes].to_vec())
                .collect();
            Ok(frames)
        }
        _ => bail!(
            "unsupported BitsAllocated={} for segmentation_type={}",
            bits_allocated,
            segmentation_type.as_dicom_str()
        ),
    }
}
