//! Reserve a code for padding. Preserve integral modality values whenever
//! possible and only quantize when the frame needs a fractional scale.
use super::super::decimal_string::format_dicom_decimal;
use crate::StoredPaddingMask;
use anyhow::{ensure, Result};
use ritk_dicom::dataset::{Dataset, DicomTag, PrimitiveValue, SmallVec, VR};

pub(super) fn encode(
    obj: &mut Dataset,
    data: &[f32],
    padding: &StoredPaddingMask,
    start: usize,
    storage: super::storage::Storage<'_>,
) -> Result<()> {
    let padded = |i| padding.is_padding(start + i) == Some(true);
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    let mut integral = true;
    let mut has_padding = false;
    for (i, &sample) in data.iter().enumerate() {
        if padded(i) {
            has_padding = true;
            continue;
        }
        ensure!(
            sample.is_finite(),
            "Nonfinite DICOM sample at {}",
            start + i
        );
        let x = f64::from(sample);
        min = min.min(x);
        max = max.max(x);
        integral &= x.fract() == 0.;
    }
    if !min.is_finite() {
        min = 0.;
        max = 0.;
    }
    let direct = matches!(storage, super::storage::Storage::Mr { .. });
    if direct || matches!(storage, super::storage::Storage::Pet(_)) {
        min = 0.;
    }
    let limit = if has_padding { 65534. } else { 65535. };
    let range = max - min;
    let step = if range == 0. || (integral && range <= limit) {
        1.
    } else {
        range / limit
    };
    ensure!(
        (step as f32) > 0. && (range as f32).is_finite(),
        "DICOM sample range cannot be represented"
    );
    let mut codes = Vec::with_capacity(data.len());
    for (i, &x) in data.iter().enumerate() {
        codes.push(if padded(i) {
            u16::MAX
        } else {
            ((f64::from(x) - min) / step).round().clamp(0., limit) as u16
        });
    }
    if has_padding {
        obj.put_value(DicomTag::new(0x28, 0x120), VR::US, u16::MAX);
    }
    if !direct {
        obj.put_value(
            DicomTag::new(0x28, 0x1052),
            VR::DS,
            format_dicom_decimal(min)?,
        );
        obj.put_value(
            DicomTag::new(0x28, 0x1053),
            VR::DS,
            format_dicom_decimal(step)?,
        );
    }
    obj.put_value(
        DicomTag::new(0x7fe0, 0x10),
        VR::OW,
        PrimitiveValue::U16(SmallVec::from_vec(codes)),
    );
    Ok(())
}
