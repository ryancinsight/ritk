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

/// Components of a DICOM clock label, retaining its stated precision.
pub(super) struct ParsedTm<'a> {
    pub(super) hour: u32,
    pub(super) minute: Option<u32>,
    pub(super) second: Option<u32>,
    pub(super) fraction: &'a str,
    pub(super) micros: i64,
    pub(super) canonical: bool,
}

fn clock_pair(text: &str) -> Option<u32> {
    if text.len() != 2 || !text.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    text.parse().ok()
}

/// Admit standard TM, legacy ACR-NEMA clocks, and recoverable spelling defects.
/// Fractions on reduced clocks retain the previous browse interpretation
/// (omitted fields sort as zero), but must not be rewritten as precise times.
pub(super) fn parse_tm(input: &str) -> Option<ParsedTm<'_>> {
    let text = input.trim_matches(|c: char| c.is_whitespace() || c == '\0');
    let (clock, suffix) = text.split_at(text.find('.').unwrap_or(text.len()));
    let legacy = clock.contains(':');
    let (hour, minute, second) = if legacy {
        let mut parts = clock.split(':');
        let hour = clock_pair(parts.next()?)?;
        let minute = Some(clock_pair(parts.next()?)?);
        let second = match parts.next() {
            Some(part) => Some(clock_pair(part)?),
            None => None,
        };
        if parts.next().is_some() {
            return None;
        }
        (hour, minute, second)
    } else {
        if !matches!(clock.len(), 2 | 4 | 6) {
            return None;
        }
        let hour = clock_pair(clock.get(..2)?)?;
        let minute = match clock.get(2..4) {
            Some(part) => Some(clock_pair(part)?),
            None if clock.len() == 2 => None,
            None => return None,
        };
        let second = match clock.get(4..6) {
            Some(part) => Some(clock_pair(part)?),
            None if clock.len() < 6 => None,
            None => return None,
        };
        (hour, minute, second)
    };
    if hour > 23 || minute.is_some_and(|m| m > 59) || second.is_some_and(|s| s > 60) {
        return None;
    }

    let fraction = suffix.strip_prefix('.').unwrap_or("");
    if !fraction.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    // Extra decimal digits can be removed only when they are all zero.
    let fraction = if fraction.len() > 6 {
        if !fraction[6..].bytes().all(|byte| byte == b'0') {
            return None;
        }
        &fraction[..6]
    } else {
        fraction
    };
    let micros = if fraction.is_empty() {
        0
    } else {
        fraction_micros(&suffix[..fraction.len() + 1])?
    };
    let canonical = input == text
        && !legacy
        && (suffix.is_empty() || (second.is_some() && !fraction.is_empty() && suffix.len() <= 7));
    Some(ParsedTm {
        hour,
        minute,
        second,
        fraction,
        micros,
        canonical,
    })
}
