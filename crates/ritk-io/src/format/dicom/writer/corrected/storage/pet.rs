//! PS3.3 C.8.9. Static emission images require a consistent series clock,
//! with the frame reference time and decay factor of the actual plane.
use super::CorrectedSeries;
use crate::format::dicom::repair::value::{date_is_valid, time_is_valid};
use crate::DicomSliceMetadata;
use ritk_dicom::dataset::{DataElement, Dataset, DicomTag as Tag, Length, Sequence, Value, VR};

pub(super) const CLASS: &str = "1.2.840.10008.5.1.4.1.1.128";

fn text(s: &DicomSliceMetadata, g: u16, e: u16) -> &str {
    s.preservation
        .object
        .get(Tag::new(g, e))
        .and_then(|n| n.value.as_text())
        .map(str::trim)
        .unwrap_or("")
}

fn decimal(x: &str) -> bool {
    x.len() <= 16 && x.parse::<f64>().is_ok_and(f64::is_finite)
}

pub(super) fn eligible(v: &CorrectedSeries<'_>) -> bool {
    let m = v.source;
    let Some(first) = m.slices.first() else {
        return false;
    };
    let correction = text(first, 0x54, 0x1102);
    let corrected = text(first, 0x28, 0x51);
    m.slice_sources.is_none()
        && m.slices.len() == v.shape[0]
        && u16::try_from(v.shape[0]).is_ok()
        && date_is_valid(text(first, 8, 0x21))
        && time_is_valid(text(first, 8, 0x31))
        && matches!(correction, "START" | "ADMIN" | "NONE")
        && corrected.split('\\').any(|x| x == "DECY") == (correction != "NONE")
        && corrected.split('\\').all(|x| {
            x.len() <= 16
                && x.bytes().all(|b| {
                    b.is_ascii_uppercase() || b.is_ascii_digit() || matches!(b, b' ' | b'_')
                })
        })
        && m.slices.iter().all(|s| {
            let duration = text(s, 0x18, 0x1242);
            let factor = text(s, 0x54, 0x1321);
            s.sop_class_uid.as_deref() == Some(CLASS)
                && text(s, 0x54, 0x1000) == r"STATIC\IMAGE"
                && text(s, 0x54, 0x1002) == "EMISSION"
                && [(8, 0x21), (8, 0x31), (0x54, 0x1102), (0x28, 0x51)]
                    .iter()
                    .all(|&(g, e)| text(s, g, e) == text(first, g, e))
                && decimal(text(s, 0x54, 0x1300))
                && (if correction == "NONE" {
                    factor.is_empty() || (decimal(factor) && factor.parse::<f64>() == Ok(1.0))
                } else {
                    decimal(factor) && factor.parse::<f64>().is_ok_and(|f| f > 0.)
                })
                && date_is_valid(text(s, 8, 0x22))
                && time_is_valid(text(s, 8, 0x32))
                && duration.len() <= 12
                && duration.parse::<i32>().is_ok_and(|t| t > 0)
        })
        && v.pixels
            .iter()
            .enumerate()
            .all(|(i, &x)| x >= 0. || v.padding.is_padding(i) == Some(true))
}

pub(super) fn emit(obj: &mut Dataset, slices: &[DicomSliceMetadata], z: usize) {
    let s = &slices[z];
    for (g, e, vr) in [
        (8, 0x21, VR::DA),
        (8, 0x31, VR::TM),
        (8, 0x22, VR::DA),
        (8, 0x32, VR::TM),
        (0x18, 0x1242, VR::IS),
        (0x28, 0x51, VR::CS),
        (0x54, 0x1000, VR::CS),
        (0x54, 0x1002, VR::CS),
        (0x54, 0x1102, VR::CS),
        (0x54, 0x1300, VR::DS),
    ] {
        obj.put_value(Tag::new(g, e), vr, text(s, g, e));
    }
    if text(s, 0x54, 0x1102) != "NONE" {
        obj.put_value(Tag::new(0x54, 0x1321), VR::DS, text(s, 0x54, 0x1321));
    }
    obj.put_value(Tag::new(0x18, 0x1181), VR::CS, "");
    obj.put_value(Tag::new(0x54, 0x81), VR::US, slices.len() as u16);
    obj.put_value(Tag::new(0x54, 0x1330), VR::US, (z + 1) as u16);
    // Type 2. Do not import injection history or enable new SUV calibration.
    for e in [0x16, 0x410, 0x414] {
        obj.put(DataElement::new(
            Tag::new(0x54, e),
            VR::SQ,
            Value::Sequence(Sequence::new(Vec::new(), Length::Defined)),
        ));
    }
}
