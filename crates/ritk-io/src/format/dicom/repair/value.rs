//! Rewrites of single values that older or careless writers encode outside
//! the value representation's grammar.
//!
//! Each function takes one value with its padding already removed and returns
//! the conformant spelling of the same value, or `None` when the value is
//! already conformant or no rewrite is known. A rewrite never changes what the
//! value denotes:
//!
//! - DA: PS3.5 Table 6.2-1 fixes `YYYYMMDD` and names the ACR-NEMA form
//!   `YYYY.MM.DD` as a spelling readers may meet.
//! - TM: the same table fixes `HHMMSS.FFFFFF` with trailing components
//!   optional and names the ACR-NEMA form `HH:MM:SS.frac`.
//! - UI: PS3.5 section 9.1 forbids leading zeros in a component and states
//!   that they carry no meaning, so `1.02.3` and `1.2.3` name one object.

use std::fmt::Write;

use horae_civil_time::CivilDate;

use crate::format::dicom::identity::uid_is_valid;
use crate::format::dicom::tag_parse::parse_tm;

fn digits(text: &str) -> bool {
    !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit())
}

/// `YYYYMMDD` naming a day of the Gregorian calendar.
pub(in crate::format::dicom) fn date_is_valid(value: &str) -> bool {
    if value.len() != 8 || !digits(value) {
        return false;
    }
    let (Ok(year), Ok(month), Ok(day)) = (
        value[..4].parse::<u16>(),
        value[4..6].parse::<u8>(),
        value[6..].parse::<u8>(),
    ) else {
        return false;
    };
    CivilDate::new(year, month, day).is_ok()
}

/// Standard unpadded TM grammar; seconds reach 60 for a leap second.
pub(in crate::format::dicom) fn time_is_valid(value: &str) -> bool {
    parse_tm(value).is_some_and(|clock| clock.canonical)
}

/// `YYYY.MM.DD` as `YYYYMMDD`.
pub(super) fn date(value: &str) -> Option<String> {
    let mut parts = value.split('.');
    let (year, month, day) = (parts.next()?, parts.next()?, parts.next()?);
    let lengths_fit = year.len() == 4 && month.len() == 2 && day.len() == 2;
    let repaired = [year, month, day].concat();
    (parts.next().is_none() && lengths_fit && date_is_valid(&repaired)).then_some(repaired)
}

/// Normalize recoverable TM spelling without inventing missing precision.
///
/// In particular, fractions attached to a reduced clock are admitted for
/// browsing but left untouched by repair because their intended precision
/// is uncertain.
pub(super) fn time(value: &str) -> Option<String> {
    let clock = parse_tm(value)?;
    if clock.canonical || !clock.lossless || (!clock.fraction.is_empty() && clock.second.is_none())
    {
        return None;
    }
    let mut repaired = String::with_capacity(13);
    write!(&mut repaired, "{:02}", clock.hour).ok()?;
    if let Some(minute) = clock.minute {
        write!(&mut repaired, "{minute:02}").ok()?;
    }
    if let Some(second) = clock.second {
        write!(&mut repaired, "{second:02}").ok()?;
    }
    if !clock.fraction.is_empty() {
        repaired.push('.');
        repaired.push_str(clock.fraction);
    }
    Some(repaired)
}

/// A UID with surrounding spaces removed and leading zeros dropped from each
/// component.
pub(super) fn uid(value: &str) -> Option<String> {
    if uid_is_valid(value) {
        return None;
    }
    let repaired = value
        .trim_matches(|c: char| c == ' ' || c == '\0')
        .split('.')
        .map(|component| {
            let significant = component.trim_start_matches('0');
            if significant.is_empty() && !component.is_empty() {
                "0"
            } else {
                significant
            }
        })
        .collect::<Vec<&str>>()
        .join(".");
    uid_is_valid(&repaired).then_some(repaired)
}

#[cfg(test)]
mod tests;
