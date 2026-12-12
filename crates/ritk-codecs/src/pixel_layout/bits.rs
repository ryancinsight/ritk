//! Position of a DICOM integer sample within its allocated pixel cell.

use super::PixelSignedness;

/// A validated contiguous field, numbered from bit zero at the least significant end.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StoredBitField {
    low: u16,
    width: u16,
}

/// The declared stored field does not fit inside the allocated pixel cell.
#[derive(Debug, Clone, Copy, thiserror::Error)]
#[error("DICOM HighBit={high_bit} cannot place BitsStored={stored} in BitsAllocated={allocated}")]
pub struct InvalidHighBit {
    pub high_bit: u16,
    pub stored: u16,
    pub allocated: u16,
}

impl StoredBitField {
    /// Resolve a missing HighBit to the current DICOM low-aligned convention.
    pub fn new(allocated: u16, stored: u16, high_bit: Option<u16>) -> Result<Self, InvalidHighBit> {
        let high_bit = high_bit.unwrap_or(stored.saturating_sub(1));
        if stored == 0 || high_bit >= allocated || high_bit < stored - 1 {
            return Err(InvalidHighBit {
                high_bit,
                stored,
                allocated,
            });
        }
        Ok(Self {
            low: high_bit - (stored - 1),
            width: stored,
        })
    }

    /// Number of unused low-order bits.
    pub const fn low(self) -> u16 {
        self.low
    }

    /// Number of meaningful bits, including the two's-complement sign bit.
    pub const fn width(self) -> u16 {
        self.width
    }

    // Only called after validating the byte-addressable (at most 32-bit) codec layout.
    pub(super) fn extract(self, word: i64, signedness: PixelSignedness) -> i64 {
        let modulus = 1_i64 << self.width;
        let code = (word >> self.low) & (modulus - 1);
        if signedness.is_signed() && code >= modulus / 2 {
            code - modulus
        } else {
            code
        }
    }
}
