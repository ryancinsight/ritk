//! Preserve exact DICOM Decimal String midpoints through CT rectification.
use super::PatientStack;
use ritk_io::{DicomReadMetadata, DicomTag, SliceSource};

/// Decimal String is limited to 16 bytes, so its signed significand fits i64.
/// Scaling three values to a common exponent uses checked integer arithmetic.
/// Unrepresentable alignments cannot establish a tie.
#[derive(Clone, Copy, Debug)]
struct Decimal {
    digits: i64,
    exponent: i32,
}

impl Decimal {
    fn parse(value: &str) -> Option<Self> {
        let value = value.trim();
        if value.len() > 16 {
            return None;
        }
        let (mantissa, exponent) = match value.split_once(['e', 'E']) {
            Some((m, e)) => (m, e.parse::<i32>().ok()?),
            None => (value, 0),
        };
        let fraction = mantissa.split_once('.').map_or("", |(_, tail)| tail);
        let digits = mantissa.strip_prefix(['+', '-']).unwrap_or(mantissa);
        let mut number = 0_i64;
        let mut point = false;
        for c in digits.bytes() {
            match c {
                b'.' if !point => point = true,
                b'0'..=b'9' => number = number * 10 + i64::from(c - b'0'),
                _ => return None,
            }
        }
        if digits.is_empty() || digits == "." {
            return None;
        }
        Some(Self {
            digits: if mantissa.starts_with('-') {
                -number
            } else {
                number
            },
            exponent: exponent.checked_sub(i32::try_from(fraction.len()).ok()?)?,
        })
    }

    fn bisects(self, a: Self, b: Self) -> Option<bool> {
        let base = self.exponent.min(a.exponent).min(b.exponent);
        let units = |x: Self| {
            let shift = u32::try_from(x.exponent.checked_sub(base)?).ok()?;
            i128::from(x.digits).checked_mul(10_i128.checked_pow(shift)?)
        };
        Some(units(self)?.checked_mul(2)? == units(a)?.checked_add(units(b)?)?)
    }
}

#[derive(Debug)]
pub(super) struct Origin([Decimal; 3]);

impl Origin {
    pub(super) fn measured(meta: &DicomReadMetadata) -> Option<Vec<Self>> {
        // Copied and interpolated pixels are on a new depth grid. Their
        // original instance positions cannot settle a displayed-plane tie.
        if let Some(sources) = &meta.slice_sources
            && (sources.len() != meta.slices.len()
                || !sources.iter().enumerate().all(|(i, s)| {
                    matches!(
                        *s, SliceSource::Rectified(k) | SliceSource::Acquired(k) if k == i
                    )
                }))
        {
            return None;
        }
        meta.slices
            .iter()
            .map(|slice| {
                let node = slice.preservation.object.get(DicomTag::new(0x20, 0x32))?;
                let mut coords = node.value.as_text()?.split('\\');
                let xyz = [
                    Decimal::parse(coords.next()?)?,
                    Decimal::parse(coords.next()?)?,
                    Decimal::parse(coords.next()?)?,
                ];
                coords.next().is_none().then_some(Self(xyz))
            })
            .collect()
    }
}

impl PatientStack {
    /// For equal bases, projection onto the shared normal annihilates the
    /// in-plane displacement from IPP to the displayed center. Thus the
    /// exact vector identity 2 IPP_s = IPP_lo + IPP_hi proves equality of
    /// signed normal distances even after translating the rectified image.
    /// No tolerance band changes the result on either side of the bisector.
    pub(super) fn bisects_previous(
        &self,
        index: usize,
        target: &Self,
        upper: usize,
    ) -> Option<bool> {
        if self.column != target.column || self.row != target.row {
            return None;
        }
        let p = self.origins.as_ref()?.get(index)?;
        let origins = target.origins.as_ref()?;
        let a = origins.get(upper.checked_sub(1)?)?;
        let b = origins.get(upper)?;
        for axis in 0..3 {
            if !p.0[axis].bisects(a.0[axis], b.0[axis])? {
                return Some(false);
            }
        }
        Some(true)
    }
}

#[cfg(test)]
mod tests {
    use super::Decimal;
    use tracing::info_span;
    #[test]
    fn decimal_bisectors_do_not_absorb_neighbors_or_overflow() {
        let _trace = crate::tests::trace();
        let (a, b) = info_span!("arrange").in_scope(|| {
            (
                Decimal::parse("-1.25").expect("negative lower position"),
                Decimal::parse("+225e-2").expect("positive upper position"),
            )
        });
        for (value, expected) in [
            (".5", Some(true)),
            ("0.49999999999999", Some(false)),
            ("0.50000000000001", Some(false)),
            ("1e100", None),
        ] {
            let actual = info_span!("act", value)
                .in_scope(|| Decimal::parse(value).and_then(|p| p.bisects(a, b)));
            info_span!("assert").in_scope(|| assert_eq!(actual, expected));
        }
    }
}
