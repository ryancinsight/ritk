//! RT Dose reader — parse a DICOM RT Dose Storage file into [`RtDoseGrid`].

use anyhow::{bail, Context, Result};
use arrayvec::ArrayString;
use ritk_dicom::dataset::DicomTag;
use ritk_dicom::dataset::Value;
use ritk_dicom::{parse_file_with, NativeBackend};
use std::path::Path;

use super::ds_parse::{parse_ds_backslash, parse_frame_offsets};
use super::types::{RtDoseGrid, RtDoseSummationType, RtDoseType, RT_DOSE_SOP_CLASS_UID};
use crate::format::dicom::reader::types::truncate_arraystring;

/// Read an RT Dose Storage DICOM file at `path` into an [`RtDoseGrid`].
///
/// # Errors
/// - `path` does not exist or is not readable.
/// - The file's `MediaStorageSOPClassUID` ≠ `1.2.840.10008.5.1.4.1.1.481.2`.
/// - Required tags (Rows, Columns, PixelData) are absent.
/// - Dose Units (3004,0002) is absent or not `GY` (relative dose and legacy
///   files that store a summation keyword there are refused).
/// - Bits Allocated/Stored/High Bit/Pixel Representation describe an encoding
///   other than 16- or 32-bit samples with Bits Stored = Bits Allocated and
///   High Bit = Bits Stored − 1, or signed samples for a non-ERROR Dose Type
///   (PS3.3 C.8.8.3.4).
/// - `PixelData` length is not exactly `n_frames * rows * cols * BitsAllocated / 8` bytes.
/// - Present DS vector fields have the wrong component count or invalid components.
/// - A multi-frame dose lacks GridFrameOffsetVector (3004,000C), or the
///   vector's first element is neither 0 (option a) nor ImagePositionPatient z
///   with an axial ImageOrientationPatient (option b), PS3.3 C.8.8.3.2.
pub fn read_rt_dose<P: AsRef<Path>>(path: P) -> Result<RtDoseGrid> {
    let path = path.as_ref();
    let obj = parse_file_with::<NativeBackend, _>(path)
        .with_context(|| format!("open DICOM file: {}", path.display()))?;

    let sop = obj.meta().media_storage_sop_class_uid();
    let sop = sop.trim_end_matches('\0').trim();
    if sop != RT_DOSE_SOP_CLASS_UID {
        bail!(
            "SOP Class UID '{}' is not RT Dose Storage ({})",
            sop,
            RT_DOSE_SOP_CLASS_UID
        );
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
        .map(|e| {
            let value = e
                .to_num::<i32>()
                .context("unparseable NumberOfFrames (0028,0008)")?;
            if value <= 0 {
                bail!("NumberOfFrames (0028,0008) must be positive, got {value}");
            }
            Ok(value as usize)
        })
        .transpose()?
        .unwrap_or(1);

    let dose_grid_scaling: f64 = obj
        .element(DicomTag::new(0x3004, 0x000E))
        .ok()
        .and_then(|e| e.to_str().ok().and_then(|s| s.trim().parse().ok()))
        .unwrap_or(1.0);

    // Dose Units (3004,0002) is Type 1 (PS3.3 C.8.8.3). `dose_gy` is only
    // defensible for GY: relative doses and legacy files that put a summation
    // keyword in this tag are refused before any Gy-labelled analytics.
    let dose_units = obj
        .element(DicomTag::new(0x3004, 0x0002))
        .ok()
        .and_then(|e| e.to_str().ok().map(|s| s.trim().to_owned()));
    match dose_units.as_deref() {
        Some("GY") => {}
        Some("RELATIVE") => {
            bail!("RT Dose Dose Units (3004,0002) is RELATIVE; only absolute GY dose is supported")
        }
        None | Some("") => {
            bail!("RT Dose is missing Dose Units (3004,0002); refusing to label values as Gy")
        }
        Some(other)
            if !matches!(
                RtDoseSummationType::from_dicom_str(other),
                RtDoseSummationType::Other(_)
            ) =>
        {
            bail!(
                "RT Dose Dose Units (3004,0002) holds the Dose Summation Type value '{other}' \
                 (legacy malformed file); the dose units are undefined"
            )
        }
        Some(other) => bail!("RT Dose Dose Units (3004,0002) '{other}' is not GY or RELATIVE"),
    }

    let dose_summation_type = obj
        .element(DicomTag::new(0x3004, 0x000A))
        .ok()
        .and_then(|e| e.to_str().ok().map(|s| s.trim().to_owned()))
        .map(|s| RtDoseSummationType::from_dicom_str(&s))
        .unwrap_or_else(|| RtDoseSummationType::Other(ArrayString::new()));

    let dose_type = obj
        .element(DicomTag::new(0x3004, 0x0004))
        .ok()
        .and_then(|e| e.to_str().ok().map(|s| s.trim().to_owned()))
        .map(|s| RtDoseType::from_dicom_str(&s))
        .unwrap_or(RtDoseType::Physical);

    let raw_frame_offsets: Option<Vec<f64>> = obj
        .element(DicomTag::new(0x3004, 0x000C))
        .ok()
        .map(|e| {
            let raw = e
                .to_str()
                .context("Read GridFrameOffsetVector (3004,000C)")?;
            parse_frame_offsets(raw.trim(), n_frames)
        })
        .transpose()?;

    let px_bytes = obj
        .element(DicomTag::new(0x7FE0, 0x0010))
        .context("missing PixelData (7FE0,0010)")?
        .to_bytes()
        .context("PixelData to_bytes")?;

    let n_voxels = n_frames
        .checked_mul(rows)
        .and_then(|value| value.checked_mul(cols))
        .ok_or_else(|| {
            anyhow::anyhow!(
                "RT Dose voxel count overflow: n_frames={} rows={} cols={}",
                n_frames,
                rows,
                cols
            )
        })?;
    let encoding = PixelEncoding::read(&obj, &dose_type)?;
    let sample_bytes = encoding.bytes();
    let expected_bytes = n_voxels.checked_mul(sample_bytes).ok_or_else(|| {
        anyhow::anyhow!(
            "RT Dose byte count overflow: {} voxels × {} bytes",
            n_voxels,
            sample_bytes
        )
    })?;
    if px_bytes.len() != expected_bytes {
        bail!(
            "PixelData length mismatch for RT Dose: got {} bytes, expected {} ({} voxels × {} bytes)",
            px_bytes.len(),
            expected_bytes,
            n_voxels,
            sample_bytes
        );
    }

    let dose_gy: Vec<f64> = px_bytes
        .chunks_exact(sample_bytes)
        .take(n_voxels)
        .map(|c| encoding.decode(c) * dose_grid_scaling)
        .collect();

    let image_position: Option<[f64; 3]> = obj
        .element(DicomTag::new(0x0020, 0x0032))
        .ok()
        .map(|e| {
            let raw = e
                .to_str()
                .context("Read ImagePositionPatient (0020,0032)")?;
            parse_ds_backslash::<3>(&raw, "ImagePositionPatient (0020,0032)")
        })
        .transpose()?;

    let image_orientation: Option<[f64; 6]> = obj
        .element(DicomTag::new(0x0020, 0x0037))
        .ok()
        .map(|e| {
            let raw = e
                .to_str()
                .context("Read ImageOrientationPatient (0020,0037)")?;
            parse_ds_backslash::<6>(&raw, "ImageOrientationPatient (0020,0037)")
        })
        .transpose()?;

    let pixel_spacing: Option<[f64; 2]> = obj
        .element(DicomTag::new(0x0028, 0x0030))
        .ok()
        .map(|e| {
            let raw = e.to_str().context("Read PixelSpacing (0028,0030)")?;
            parse_ds_backslash::<2>(&raw, "PixelSpacing (0028,0030)")
        })
        .transpose()?;

    let frame_offsets = normalize_frame_offsets(
        raw_frame_offsets,
        n_frames,
        image_position,
        image_orientation,
    )?;

    let referenced_rt_plan_sop_instance_uid: Option<ArrayString<64>> = obj
        .element(DicomTag::new(0x300C, 0x0002))
        .ok()
        .and_then(|e| match e.value() {
            Value::Sequence(seq) => seq.items().first().and_then(|item| {
                item.element(DicomTag::new(0x0008, 0x1155))
                    .ok()
                    .and_then(|el| el.to_str().ok().map(|s| s.trim().to_owned()))
                    .filter(|s| !s.is_empty())
                    .map(|s| match ArrayString::<64>::from(s.as_str()) {
                        Ok(v) => v,
                        Err(_) => {
                            tracing::warn!(
                                "ReferencedRTPlanSOPInstanceUID exceeds 64 chars, truncating: {}",
                                &s[..64]
                            );
                            truncate_arraystring::<64>(s.as_str())
                        }
                    })
            }),
            _ => None,
        });

    tracing::debug!(
        "read_rt_dose: rows={} cols={} n_frames={} scaling={} n_voxels={}",
        rows,
        cols,
        n_frames,
        dose_grid_scaling,
        n_voxels,
    );

    Ok(RtDoseGrid {
        rows,
        cols,
        n_frames,
        dose_type,
        dose_summation_type,
        dose_grid_scaling,
        frame_offsets,
        dose_gy,
        image_position,
        image_orientation,
        pixel_spacing,
        referenced_rt_plan_sop_instance_uid,
    })
}

/// Declared RT Dose sample encoding (PS3.3 C.8.8.3.4).
#[derive(Debug, Clone, Copy)]
struct PixelEncoding {
    bits: u16,
    signed: bool,
}

impl PixelEncoding {
    fn read(obj: &ritk_dicom::dataset::Dataset, dose_type: &RtDoseType) -> Result<Self> {
        let tag = |element: u16, name: &str| -> Result<Option<u16>> {
            obj.element(DicomTag::new(0x0028, element))
                .ok()
                .map(|e| {
                    e.to_num::<u16>()
                        .with_context(|| format!("unparseable {name} (0028,{element:04X})"))
                })
                .transpose()
        };
        // Absent attributes keep the historical 32-bit unsigned interpretation.
        let bits = tag(0x0100, "BitsAllocated")?.unwrap_or(32);
        if bits != 16 && bits != 32 {
            bail!("RT Dose BitsAllocated (0028,0100) must be 16 or 32, got {bits}");
        }
        let stored = tag(0x0101, "BitsStored")?.unwrap_or(bits);
        if stored != bits {
            bail!("RT Dose BitsStored (0028,0101) must equal BitsAllocated {bits}, got {stored}");
        }
        let high = tag(0x0102, "HighBit")?.unwrap_or(bits - 1);
        if high != bits - 1 {
            bail!(
                "RT Dose HighBit (0028,0102) must be {}, got {high}",
                bits - 1
            );
        }
        let signed = match tag(0x0103, "PixelRepresentation")?.unwrap_or(0) {
            0 => false,
            1 if *dose_type == RtDoseType::Error => true,
            1 => bail!(
                "RT Dose PixelRepresentation (0028,0103) is signed but DoseType is {}; \
                 only ERROR dose may be signed",
                dose_type.as_dicom_str()
            ),
            other => bail!("RT Dose PixelRepresentation (0028,0103) must be 0 or 1, got {other}"),
        };
        Ok(Self { bits, signed })
    }

    fn bytes(self) -> usize {
        usize::from(self.bits / 8)
    }

    fn decode(self, c: &[u8]) -> f64 {
        match (self.bits, self.signed) {
            (16, false) => f64::from(u16::from_le_bytes([c[0], c[1]])),
            (16, true) => f64::from(i16::from_le_bytes([c[0], c[1]])),
            (_, false) => f64::from(u32::from_le_bytes([c[0], c[1], c[2], c[3]])),
            (_, true) => f64::from(i32::from_le_bytes([c[0], c[1], c[2], c[3]])),
        }
    }
}

/// Tolerance in mm for matching DS-encoded positions (PS3.5 DS has ≤ 16 chars).
const GRID_OFFSET_TOLERANCE_MM: f64 = 1e-3;
/// Tolerance for recognising the axial orientation (1,0,0,0,1,0).
const AXIAL_ORIENTATION_TOLERANCE: f64 = 1e-4;

/// Normalize Grid Frame Offset Vector (3004,000C) to option (a): offsets
/// relative to ImagePositionPatient along the row × column normal.
///
/// PS3.3 C.8.8.3.2 allows option (b) only when the first offset equals
/// IPP z and the orientation is axial (1,0,0,0,1,0); its offsets are absolute
/// patient z, so IPP z is subtracted. Any other non-zero first element is
/// refused. The vector is mandatory for multi-frame doses; a single-frame dose
/// without it lies on its IPP plane.
fn normalize_frame_offsets(
    offsets: Option<Vec<f64>>,
    n_frames: usize,
    image_position: Option<[f64; 3]>,
    image_orientation: Option<[f64; 6]>,
) -> Result<Vec<f64>> {
    let Some(mut offsets) = offsets else {
        if n_frames == 1 {
            return Ok(vec![0.0]);
        }
        bail!(
            "multi-frame RT Dose ({n_frames} frames) is missing GridFrameOffsetVector (3004,000C)"
        );
    };
    let first = offsets[0];
    if first.abs() <= GRID_OFFSET_TOLERANCE_MM {
        return Ok(offsets);
    }
    const AXIAL: [f64; 6] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let axial = image_orientation.is_some_and(|iop| {
        iop.iter()
            .zip(AXIAL)
            .all(|(value, expected)| (value - expected).abs() <= AXIAL_ORIENTATION_TOLERANCE)
    });
    match image_position {
        Some(ipp) if axial && (first - ipp[2]).abs() <= GRID_OFFSET_TOLERANCE_MM => {
            for offset in &mut offsets {
                *offset -= ipp[2];
            }
            Ok(offsets)
        }
        _ => bail!(
            "GridFrameOffsetVector (3004,000C) first element {first} is neither 0 (relative, \
             option a) nor ImagePositionPatient z with axial orientation (absolute, option b)"
        ),
    }
}
