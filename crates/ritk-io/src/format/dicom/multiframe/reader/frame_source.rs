//! Instance-local geometry and pixel decoding.

use std::path::Path;

use anyhow::{bail, Context, Result};
use ritk_codecs::pixel_layout::StoredPaddingMask;
use ritk_dicom::{dataset::DicomFile, pixel::StoredPaddingRange};
use ritk_dicom::{
    decode_frame_with, DecodeFrameRequest, NativeBackend, PixelLayout, TransferSyntaxKind,
};

use super::super::{
    enhanced_pet::FrameMapping,
    per_frame::extract_functional_groups,
    types::{MultiFrameInfo, PerFrameInfo},
};
use super::header::extract_multiframe_header;
use crate::format::dicom::reader::DicomReadBudget;

#[derive(Clone, Copy)]
pub(in super::super) struct FrameAddress {
    pub source: usize,
    pub local: usize,
}

pub(in super::super) struct FrameSource<'a> {
    pub obj: &'a DicomFile,
    pub path: &'a Path,
    pub info: MultiFrameInfo,
    pub geometry: Vec<PerFrameInfo>,
    syntax: TransferSyntaxKind,
    padding: Option<StoredPaddingRange>,
    native_samples: Option<usize>,
}

impl<'a> FrameSource<'a> {
    pub(super) fn read(
        path: &'a Path,
        obj: &'a DicomFile,
        budget: &DicomReadBudget,
    ) -> Result<Self> {
        // Guard: compressed transfer syntaxes are not natively decodable by ritk-io.
        // Pixel data from compressed objects cannot be interpreted as raw u16/u8 samples.
        let ts_uid = obj.meta().transfer_syntax();
        let ts = TransferSyntaxKind::from_uid(ts_uid);
        if ts.is_compressed() && !ts.is_codec_supported() {
            bail!(
                "DICOM multiframe: compressed transfer syntax '{}' in {:?} is not supported \
             (not natively decoded and no codec registered); \
             decompress the file or use a supported transfer syntax",
                ts_uid,
                path
            );
        }

        let info = extract_multiframe_header(path, obj)?;
        if info.rows == 0 || info.cols == 0 {
            bail!(
                "DICOM multiframe: rows={} cols={} must be >0 in {:?}",
                info.rows,
                info.cols,
                path
            );
        }
        if info.samples_per_pixel != 1 {
            bail!(
                "DICOM multiframe scalar volume loader supports only SamplesPerPixel=1; \
             {:?} declares SamplesPerPixel={}. \
             Decode RGB/color frames through the codec boundary or a color-volume loader",
                path,
                info.samples_per_pixel
            );
        }

        if info.n_frames == 0 {
            bail!(
                "DICOM multiframe: NumberOfFrames must be greater than zero in {:?}",
                path
            );
        }

        let source_bytes = info
            .n_frames
            .checked_mul(info.rows)
            .and_then(|count| count.checked_mul(info.cols))
            .and_then(|count| count.checked_mul(size_of::<f32>()))
            .context("DICOM multiframe decoded byte count overflows usize")?;
        budget.checked_decoded_bytes(source_bytes)?;
        let geometry = extract_functional_groups(obj, info.n_frames);
        let padding =
            StoredPaddingRange::from_dataset(obj, info.pixel_representation, info.bits_stored)?;

        let samples = source_bytes / size_of::<f32>();
        let native_samples = Self::has_native_words(obj, &info, &ts, samples).then_some(samples);
        Ok(Self {
            native_samples,
            obj,
            path,
            info,
            geometry,
            syntax: ts,
            padding,
        })
    }

    /// A single uncompressed scalar carrier can justify a full reservation.
    /// Never size it solely from header dimensions or an encapsulated length.
    fn has_native_words(
        obj: &DicomFile,
        info: &MultiFrameInfo,
        syntax: &TransferSyntaxKind,
        samples: usize,
    ) -> bool {
        use ritk_dicom::dataset::{DicomTag, PrimitiveValue};
        if info.bits_allocated != 16 || syntax.is_encapsulated() {
            return false;
        }
        let field = obj.get(DicomTag::new(0x7fe0, 0x0010));
        matches!(
            field.and_then(|element| element.value().primitive()),
            Some(PrimitiveValue::Bytes(bytes)) if samples.checked_mul(2) == Some(bytes.len())
        )
    }

    /// Avoid relocating a half-gigabyte display buffer for the last few frames.
    /// The caller already enforced the decoded budget for all output carriers.
    pub(super) fn display_buffer(sources: &[Self], samples: usize) -> Result<Vec<f32>> {
        anyhow::ensure!(
            !ritk_dicom::FileReadCancel::is_cancelled(),
            "DICOM decode cancelled"
        );
        let capacity = match sources {
            [source] if source.native_samples == Some(samples) => samples,
            _ => ritk_core::io_bounds::bounded_capacity(samples, size_of::<f32>()),
        };
        let mut data = Vec::new();
        data.try_reserve_exact(capacity)
            .context("reserve DICOM display buffer")?;
        Ok(data)
    }

    /// Append one calibrated frame and OR its stored-value padding into `mask`.
    ///
    /// Padding is classified by the shared decoder on the extracted stored
    /// integer, before modality rescale, exactly as for classic slices.
    pub(super) fn append_frame(
        &self,
        frame_idx: usize,
        frame_pixels: usize,
        decoded_elements: usize,
        floats: &mut Vec<f32>,
        mask: &mut StoredPaddingMask,
        suv: Option<&mut Vec<f32>>,
    ) -> Result<()> {
        let Self {
            obj,
            path,
            info,
            geometry,
            syntax: ts,
            padding,
            native_samples,
        } = self;
        let quantitative = suv.is_some();
        let frame_info = geometry.get(frame_idx);
        let slope = frame_info
            .and_then(|pfi| pfi.rescale_slope)
            .unwrap_or(info.rescale_slope) as f32;
        let intercept = frame_info
            .and_then(|pfi| pfi.rescale_intercept)
            .unwrap_or(info.rescale_intercept) as f32;

        let mapping = suv
            .as_ref()
            .and_then(|_| FrameMapping::read(obj, frame_idx));
        // Only a mapped PET frame needs the stored integers. Keep the
        // two-stage transform for special encodings and non-finite metadata.
        let raw = quantitative
            && (mapping.is_some()
                || native_samples.is_none()
                || !slope.is_finite()
                || !intercept.is_finite());
        let request = DecodeFrameRequest {
            stored_padding: *padding,
            frame_index: u32::try_from(frame_idx)
                .context("DICOM multiframe frame index exceeds u32")?,
            transfer_syntax: ts.clone(),
            layout: PixelLayout {
                rows: info.rows,
                cols: info.cols,
                samples_per_pixel: 1,
                bits_allocated: info.bits_allocated,
                bits_stored: info.bits_stored,
                pixel_representation: info.pixel_representation,
                rescale_slope: if raw { 1.0 } else { slope },
                rescale_intercept: if raw { 0.0 } else { intercept },
            },
        };
        let offset = floats.len();
        let context = || format!("DICOM backend failed for frame {frame_idx} in {path:?}");
        let frame_padding = if native_samples.is_some() {
            // Only extend the output before decode for verified native storage.
            // An error discards the entire in-progress volume.
            reserve_frame(floats, frame_pixels, decoded_elements)?;
            floats.resize(offset + frame_pixels, 0.0);
            NativeBackend::decode_frame_into(obj, request, &mut floats[offset..])
                .with_context(context)?
        } else {
            let frame = decode_frame_with::<NativeBackend>(obj, request).with_context(context)?;
            anyhow::ensure!(frame.pixels.len() == frame_pixels,
                "DICOM multiframe: frame {frame_idx} in {path:?} decoded {} pixels; expected {frame_pixels}",
                frame.pixels.len());
            reserve_frame(floats, frame_pixels, decoded_elements)?;
            floats.extend_from_slice(&frame.pixels);
            frame.padding
        };
        mask.or_from(&frame_padding, offset)
            .with_context(|| format!("DICOM multiframe padding mask merge failed in {path:?}"))?;
        let frame = &mut floats[offset..];
        if let Some(suv) = suv {
            if let Some(mapping) = mapping {
                align_uptake(suv, offset, frame_pixels, decoded_elements)?;
                suv.extend(frame.iter().enumerate().map(|(index, &stored)| {
                    if frame_padding.is_padding(index) == Some(true) {
                        return f32::NAN;
                    }
                    mapping
                        .sample(stored)
                        .map_or(f32::NAN, |value| value.into_base() as f32)
                }));
            } else if !suv.is_empty() {
                reserve_frame(suv, frame_pixels, decoded_elements)?;
                suv.resize(offset + frame_pixels, f32::NAN);
            }
            if raw {
                for stored in frame {
                    *stored = *stored * slope + intercept;
                }
            }
        }
        Ok(())
    }
}

/// Allocate only once a mapping exists. Earlier unmapped frames occupy
/// their original offsets with unavailable values, including after resampling.
fn align_uptake(suv: &mut Vec<f32>, offset: usize, frame: usize, total: usize) -> Result<()> {
    let gap = offset
        .checked_sub(suv.len())
        .context("uptake exceeds display length")?;
    reserve_frame(
        suv,
        gap.checked_add(frame).context("uptake length overflow")?,
        total,
    )?;
    suv.resize(offset, f32::NAN);
    Ok(())
}

#[test]
fn a_late_mapping_keeps_unmapped_planes_unavailable() -> Result<()> {
    let mut suv = Vec::new();
    align_uptake(&mut suv, 6, 3, 12)?;
    suv.extend([1., 2., 3.]);
    align_uptake(&mut suv, 9, 3, 12)?;
    assert!(suv[..6].iter().all(|v| v.is_nan()));
    assert_eq!(suv[6..], [1., 2., 3.]);
    assert!(align_uptake(&mut suv, 12, 3, 12).is_err());
    Ok(())
}

/// Keep geometric growth while capping the last request at the budgeted
/// sample count. A 257-plane stack must not reserve room for 512 planes.
/// Only grow by one frame or one doubling as the actual input advances.
fn reserve_frame(buffer: &mut Vec<f32>, frame: usize, total: usize) -> Result<()> {
    let required = buffer
        .len()
        .checked_add(frame)
        .context("frame length overflow")?;
    anyhow::ensure!(required <= total, "frame exceeds validated sample count");
    if required > buffer.capacity() {
        let target = buffer.capacity().saturating_mul(2).max(required).min(total);
        buffer
            .try_reserve_exact(target - buffer.len())
            .context("reserve DICOM samples")?;
    }
    Ok(())
}
