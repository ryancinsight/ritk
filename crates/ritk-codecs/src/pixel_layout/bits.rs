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

    /// Rewrite one pixel cell so that only its stored field carries data.
    ///
    /// Bits below the field become zero. Bits above it become zero for
    /// unsigned samples and copies of the sign bit for signed ones, so the
    /// field keeps its value and a reader that takes the whole cell as one
    /// two's-complement integer reads the same number. This removes an
    /// overlay or anything else kept in the unused bits (retired PS3.5 8.1.2
    /// embedded overlays). `word` is the cell read as an unsigned integer of
    /// at most 32 bits; the result is meaningful in the cell's low
    /// BitsAllocated bits.
    #[must_use]
    pub fn canonical(self, word: i64, signedness: PixelSignedness) -> i64 {
        self.extract(word, signedness) << self.low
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

#[cfg(test)]
mod tests {
    use super::{PixelSignedness, StoredBitField};

    #[test]
    fn canonical_clears_unused_bits_and_keeps_the_stored_value() {
        // BitsAllocated 16, BitsStored 12, HighBit 11, overlay at bit 12.
        let field = StoredBitField::new(16, 12, Some(11)).expect("field");
        let unsigned = PixelSignedness::Unsigned;
        assert_eq!(field.canonical(0x1ABC, unsigned), 0x0ABC);
        assert_eq!(field.canonical(0xFABC, unsigned), 0x0ABC);
        // Signed: -5 is 0xFFB in 12 bits; the cell must read as -5 in 16.
        let signed = PixelSignedness::Signed;
        assert_eq!(field.canonical(0x1FFB, signed) as u16, 0xFFFB);
        assert_eq!(field.canonical(0x1005, signed) as u16, 0x0005);
        // Shifted field: bits 2..=13, so bits 0, 1, 14 and 15 are unused.
        let shifted = StoredBitField::new(16, 12, Some(13)).expect("field");
        assert_eq!(shifted.canonical(0xC007, unsigned), 0x0004);
        assert_eq!(shifted.canonical(0x2003, signed) as u16, 0xE000);
    }
}
