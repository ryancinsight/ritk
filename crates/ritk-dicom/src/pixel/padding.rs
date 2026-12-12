//! Integer Pixel Padding Value and Range Limit are SS/US stored values.
//! Their own value representation is independent of pixel-cell HighBit.

use super::PixelSignedness;
use crate::{
    dataset::{DataElement, Dataset, VR},
    DicomTag,
};
use anyhow::{ensure, Result};
use std::ops::RangeInclusive;

/// Inclusive integer padding endpoints in the decoded stored-value domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StoredPaddingRange {
    first: i32,
    last: i32,
}

impl StoredPaddingRange {
    /// Read the per-instance SS/US endpoints, allowing either photometric ordering.
    pub fn from_dataset(
        dataset: &Dataset,
        signedness: PixelSignedness,
        bits_stored: u16,
    ) -> Result<Option<Self>> {
        let limit = dataset.get(DicomTag::new(0x0028, 0x0121));
        let Some(value) = dataset.get(DicomTag::new(0x0028, 0x0120)) else {
            ensure!(
                limit.is_none(),
                "Pixel Padding Range Limit requires Pixel Padding Value"
            );
            return Ok(None);
        };
        ensure!(
            bits_stored > 0,
            "Pixel Padding requires positive BitsStored"
        );
        let signed = signedness.is_signed();
        let bound = 1_i32 << (bits_stored.min(16) - u16::from(signed));
        let minimum = if signed { -bound } else { 0 };
        let endpoint = |field: &DataElement| -> Result<i32> {
            ensure!(
                field.vr() == (if signed { VR::SS } else { VR::US })
                    && field.value().cardinality() == 1,
                "Pixel Padding endpoint must be a single SS/US matching PixelRepresentation"
            );
            let code = field.to_num::<i32>()?;
            ensure!(
                (minimum..bound).contains(&code),
                "Pixel Padding endpoint outside BitsStored"
            );
            Ok(code)
        };
        let a = endpoint(value)?;
        let b = limit.map_or(Ok(a), endpoint)?;
        if a != b {
            let photo = dataset
                .element(crate::tags::PHOTOMETRIC_INTERPRETATION)?
                .to_str()?;
            let descending = photo.trim() == "MONOCHROME1";
            ensure!(
                (a > b) == descending,
                "Pixel Padding Range Limit contradicts {photo}"
            );
        }
        Ok(Some(Self {
            first: a.min(b),
            last: a.max(b),
        }))
    }

    /// Test an identity-decoded integer frame. All SS/US endpoints and
    /// their adjacent integers are exactly representable in binary32.
    #[must_use]
    pub fn contains_decoded(self, stored: f32) -> bool {
        (f64::from(self.first)..=f64::from(self.last)).contains(&f64::from(stored))
    }

    /// Test an exact, extracted integer sample before modality calibration.
    #[must_use]
    pub fn contains(self, stored: i128) -> bool {
        (i128::from(self.first)..=i128::from(self.last)).contains(&stored)
    }

    /// Inclusive stored endpoints for decoders that classify `i64` samples.
    ///
    /// The endpoints are the SS/US integers. They are not modality outputs.
    #[must_use]
    pub fn as_stored_i64(self) -> RangeInclusive<i64> {
        i64::from(self.first)..=i64::from(self.last)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tags::PHOTOMETRIC_INTERPRETATION;

    #[test]
    fn monochrome_one_signed_endpoints_are_inclusive_and_checked() -> Result<()> {
        let mut dataset = Dataset::new();
        dataset.put_value(PHOTOMETRIC_INTERPRETATION, VR::CS, "MONOCHROME1");
        let value = DicomTag::new(0x28, 0x120);
        let limit = DicomTag::new(0x28, 0x121);
        let parse = |d: &Dataset| StoredPaddingRange::from_dataset(d, PixelSignedness::Signed, 12);
        assert!(parse(&dataset)?.is_none());
        dataset.put_value(limit, VR::SS, -3_i16);
        assert!(parse(&dataset).is_err());
        dataset.put_value(value, VR::SS, -1_i16);
        let range = parse(&dataset)?.expect("declared range");
        assert_eq!(
            [-4, -3, -2, -1, 0].map(|i| range.contains(i)),
            [false, true, true, true, false]
        );
        dataset.put_value(value, VR::SS, -4_i16);
        assert!(parse(&dataset).is_err());
        dataset.put_value(value, VR::US, 1_u16);
        assert!(parse(&dataset).is_err());
        dataset.put_value(value, VR::SS, 2048_i16);
        assert!(parse(&dataset).is_err());
        Ok(())
    }
}
