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
    pub(super) submicroseconds: f64,
    pub(super) lossless: bool,
    pub(super) canonical: bool,
}

fn clock_component(text: &str) -> Option<u32> {
    if !(1..=2).contains(&text.len()) || !text.bytes().all(|byte| byte.is_ascii_digit()) {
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
        let hour = clock_component(parts.next()?)?;
        let minute = Some(clock_component(parts.next()?)?);
        let second = match parts.next() {
            Some(part) => Some(clock_component(part)?),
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
        let hour = clock_component(clock.get(..2)?)?;
        let minute = match clock.get(2..4) {
            Some(part) => Some(clock_component(part)?),
            None if clock.len() == 2 => None,
            None => return None,
        };
        let second = match clock.get(4..6) {
            Some(part) => Some(clock_component(part)?),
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
    // Browsing can use extra precision even when a lossless TM rewrite is
    // impossible. Bound the numeric work to 15 decimal places, already finer
    // than binary64 can distinguish across a day. Preserve the source text.
    let (fraction, extra) = fraction.split_at(fraction.len().min(6));
    let lossless = extra.bytes().all(|byte| byte == b'0');
    let extra = &extra[..extra.len().min(9)];
    let submicroseconds = if extra.is_empty() {
        0.0
    } else {
        let digits: u32 = extra.parse().ok()?;
        f64::from(digits) / (1_000_000.0 * 10_f64.powi(i32::try_from(extra.len()).ok()?))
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
        submicroseconds,
        lossless,
        canonical,
    })
}

/// Resolve the classic scalar Modality LUT coefficients in the precision of
/// the pixel layout. Each absent or zero-length value retains its identity
/// coefficient. A malformed declaration must never silently change the units.
///
/// [PS3.5 §6.2](https://dicom.nema.org/medical/dicom/current/output/chtml/part05/sect_6.2.html)
/// permits ASCII spaces at either edge of a DS. Parse the entire component
/// directly to avoid a second rounding through a wider intermediate.
pub(super) fn scalar_rescale(obj: &Dataset) -> anyhow::Result<(f32, f32)> {
    use ritk_dicom::tags;

    fn coefficient(obj: &Dataset, tag: DicomTag, name: &str, default: f32) -> anyhow::Result<f32> {
        use anyhow::{ensure, Context};
        use ritk_dicom::dataset::VR;

        let Some(element) = obj.get(tag) else {
            return Ok(default);
        };
        ensure!(element.vr() == VR::DS, "{name} {tag} must have VR DS");
        match element.value().cardinality() {
            0 => return Ok(default),
            1 => {}
            _ => anyhow::bail!("{name} {tag} must contain a single value"),
        }
        let text = element.to_str()?;
        ensure!(text.len() <= 16, "{name} {tag} exceeds the DS length limit");
        let text = text.trim_matches(' ');
        let number = text
            .parse::<f32>()
            .with_context(|| format!("invalid {name} {tag} decimal"))?;
        ensure!(number.is_finite(), "{name} {tag} is not finite");
        // Underflow rounds to zero. The exact value is zero iff every
        // significand digit is zero, independently of the exponent.
        if number == 0.0 {
            let significand = text.split_once(['e', 'E']).map_or(text, |(s, _)| s);
            ensure!(
                !significand.bytes().any(|b| matches!(b, b'1'..=b'9')),
                "{name} {tag} underflows the scalar pixel format"
            );
        }
        Ok(number)
    }

    Ok((
        coefficient(obj, tags::RESCALE_SLOPE, "RescaleSlope", 1.)?,
        coefficient(obj, tags::RESCALE_INTERCEPT, "RescaleIntercept", 0.)?,
    ))
}
