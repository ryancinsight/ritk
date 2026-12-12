//! FRACTIONAL segmentation coding (DICOM PS3.3 C.8.20.2).
//!
//! A FRACTIONAL Segmentation stores, per pixel, an unsigned value `v` that
//! means the fraction `v / MaximumFractionalValue`. Segmentation Fractional
//! Type (0062,0010) says whether that fraction is a PROBABILITY or an
//! OCCUPANCY; Maximum Fractional Value (0062,000E) is the stored value that
//! represents 1.0. Both are Type 1C, required when Segmentation Type is
//! FRACTIONAL. BitsAllocated and BitsStored are 8 for FRACTIONAL, so the
//! maximum lies in `1..=255`.
//!
//! [`FractionalCoding`] is the one place that turns stored values into
//! fractions and membership, for the writer, the reader and the label-map
//! converter alike.

/// Segmentation Fractional Type (0062,0010), PS3.3 C.8.20.2.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FractionalType {
    /// The fraction is the probability that the pixel belongs to the segment.
    Probability,
    /// The fraction is the part of the pixel's volume that the segment occupies.
    Occupancy,
}

impl FractionalType {
    /// Parse the DICOM CS value; `None` for any other value.
    pub fn from_dicom_str(s: &str) -> Option<Self> {
        match s.trim() {
            "PROBABILITY" => Some(Self::Probability),
            "OCCUPANCY" => Some(Self::Occupancy),
            _ => None,
        }
    }

    /// Return the DICOM CS value.
    pub fn as_dicom_str(&self) -> &'static str {
        match self {
            Self::Probability => "PROBABILITY",
            Self::Occupancy => "OCCUPANCY",
        }
    }
}

/// How a FRACTIONAL Segmentation codes fractions in its stored samples.
///
/// # Invariant
/// `maximum() >= 1`: Maximum Fractional Value is the stored value for 1.0.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FractionalCoding {
    kind: FractionalType,
    maximum: u8,
}

impl FractionalCoding {
    /// Build a coding whose stored value `maximum` represents the fraction 1.0.
    ///
    /// Returns `None` when `maximum` is 0, which cannot represent 1.0.
    pub fn new(kind: FractionalType, maximum: u8) -> Option<Self> {
        (maximum != 0).then_some(Self { kind, maximum })
    }

    /// Segmentation Fractional Type (0062,0010).
    pub fn kind(&self) -> FractionalType {
        self.kind
    }

    /// Maximum Fractional Value (0062,000E): the stored value for 1.0.
    pub fn maximum(&self) -> u8 {
        self.maximum
    }

    /// The fraction `stored / maximum` that a stored sample represents.
    ///
    /// Generic over the stored word so the same rule serves 8-bit samples and
    /// the US-valued attribute range.
    pub fn fraction<W: Into<u32>>(&self, stored: W) -> f64 {
        f64::from(stored.into()) / f64::from(self.maximum)
    }

    /// Whether a stored sample is inside the segment: fraction ≥ 0.5.
    ///
    /// Evaluated exactly in integers as `2·stored ≥ maximum`, so the result
    /// does not depend on floating-point rounding. With the customary maximum
    /// 255 this is `stored >= 128`.
    pub fn contains<W: Into<u32>>(&self, stored: W) -> bool {
        2 * u64::from(stored.into()) >= u64::from(self.maximum)
    }
}
