//! Shared utility helpers for DICOM module parsing.

use ritk_dicom::dataset::Dataset;
use ritk_dicom::dataset::DicomTag;
use ritk_dicom::dataset::Value;

/// Navigate `item → seq_tag → items[0] → inner_tag` and parse the first
/// item's value as a single scalar `T` via DS string representation.
///
/// Returns `None` if the sequence is absent, has no items, or the value
/// fails to parse.
pub(in crate::format::dicom) fn read_nested_scalar<T: std::str::FromStr>(
    item: &Dataset,
    seq_tag: DicomTag,
    inner_tag: DicomTag,
) -> Option<T> {
    let elem = item.element(seq_tag).ok()?;
    if let Value::Sequence(seq) = elem.value() {
        let inner = seq.items().first()?;
        inner
            .element(inner_tag)
            .ok()?
            .to_str()
            .ok()
            .and_then(|s| s.trim().parse::<T>().ok())
    } else {
        None
    }
}

/// Parse a DT/TM fractional suffix to integral microseconds without allocation.
/// The empty suffix denotes no fraction; a bare decimal point is not a fraction.
pub(super) fn fraction_micros(text: &str) -> Option<i64> {
    if text.is_empty() {
        return Some(0);
    }
    let digits = text.strip_prefix('.')?;
    if !(1..=6).contains(&digits.len()) || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let value: i64 = digits.parse().ok()?;
    Some(value * 10_i64.pow(u32::try_from(6 - digits.len()).ok()?))
}
