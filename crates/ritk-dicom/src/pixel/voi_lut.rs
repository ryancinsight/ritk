//! VOI LUT tables from the VOI LUT Sequence (0028,3010).
//!
//! PS3.3 C.11.2.1.1 describes each table with LUT Descriptor (0028,3002) and
//! LUT Data (0028,3006). Input below the first mapped value maps to the first
//! entry, and input past the last entry maps to the last entry.

use std::fmt;

/// LUT Descriptor (0028,3002).
pub const LUT_DESCRIPTOR_TAG: crate::DicomTag = crate::DicomTag::new(0x0028, 0x3002);
/// LUT Data (0028,3006).
pub const LUT_DATA_TAG: crate::DicomTag = crate::DicomTag::new(0x0028, 0x3006);

/// LUT Data as the dataset stores it.
#[derive(Debug, Clone, Copy)]
pub enum VoiLutData<'a> {
    /// Decoded US values, one entry per value.
    Words(&'a [u16]),
    /// OW payload in little-endian byte order.
    Bytes(&'a [u8]),
}

/// Why a VOI LUT item cannot be used.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VoiLutError {
    /// An element is missing or its value cannot be read as numbers.
    Unreadable(&'static str),
    /// The descriptor does not hold exactly three values.
    DescriptorLength(usize),
    /// Bits per entry outside 8 to 16.
    BitsPerEntry(i64),
    /// The first mapped value does not fit the 16-bit input range.
    FirstMapped(i64),
    /// The entry count is not 0 (65536) or a value up to 65535.
    EntryCount(i64),
    /// LUT Data holds fewer entries than the descriptor declares.
    ShortData { expected: usize, found: usize },
}

impl fmt::Display for VoiLutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unreadable(element) => write!(f, "{element} is missing or unreadable"),
            Self::DescriptorLength(n) => write!(f, "LUT Descriptor has {n} values, expected 3"),
            Self::BitsPerEntry(bits) => {
                write!(f, "LUT Descriptor bits per entry {bits} is not 8 to 16")
            }
            Self::FirstMapped(value) => write!(
                f,
                "LUT Descriptor first mapped value {value} is out of range"
            ),
            Self::EntryCount(count) => {
                write!(f, "LUT Descriptor entry count {count} is out of range")
            }
            Self::ShortData { expected, found } => {
                write!(
                    f,
                    "LUT Data holds {found} entries, descriptor declares {expected}"
                )
            }
        }
    }
}

impl std::error::Error for VoiLutError {}

/// One VOI LUT: a table from modality values to display values.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VoiLut {
    first_mapped: i32,
    bits: u8,
    entries: Vec<u16>,
}

impl VoiLut {
    /// Build a table from LUT Descriptor values and LUT Data.
    ///
    /// `signed_input` is true when Pixel Representation is 1. The first
    /// mapped value is then read as signed even when it was encoded as US.
    /// Eight-bit entries may be stored one per 16-bit word or packed two per
    /// word; the data length decides which.
    pub fn new(
        descriptor: &[i64],
        signed_input: bool,
        data: VoiLutData<'_>,
    ) -> Result<Self, VoiLutError> {
        let &[count, first, bits] = descriptor else {
            return Err(VoiLutError::DescriptorLength(descriptor.len()));
        };
        if !(8..=16).contains(&bits) {
            return Err(VoiLutError::BitsPerEntry(bits));
        }
        // PS3.3 C.11.2.1.1: the entry count is unsigned even when the
        // descriptor was decoded as SS.
        let count = match count {
            0 => 65_536,
            -32_768..=-1 => (count + 65_536) as usize,
            1..=65_535 => count as usize,
            _ => return Err(VoiLutError::EntryCount(count)),
        };
        let first_mapped = match first {
            32_768..=65_535 if signed_input => first - 65_536,
            -32_768..=65_535 => first,
            _ => return Err(VoiLutError::FirstMapped(first)),
        } as i32;
        let entries: Vec<u16> = match data {
            VoiLutData::Words(words) => words.iter().take(count).copied().collect(),
            // Packed bytes fill `count` bytes, plus one byte of even padding.
            VoiLutData::Bytes(bytes) if bits == 8 && bytes.len() <= count + 1 => {
                bytes.iter().take(count).map(|&v| u16::from(v)).collect()
            }
            VoiLutData::Bytes(bytes) => bytes
                .chunks_exact(2)
                .take(count)
                .map(|w| u16::from_le_bytes([w[0], w[1]]))
                .collect(),
        };
        if entries.len() < count {
            return Err(VoiLutError::ShortData {
                expected: count,
                found: entries.len(),
            });
        }
        // Some tables declare fewer bits than their entries use; scale by
        // the wider depth so those entries are not cut off.
        let used = 16 - entries.iter().max().map_or(16, |v| v.leading_zeros());
        Ok(Self {
            first_mapped,
            bits: (bits as u32).max(used) as u8,
            entries,
        })
    }

    /// Input value mapped to the first entry.
    pub fn first_mapped(&self) -> i32 {
        self.first_mapped
    }

    /// Bits per entry: the declared depth, or wider when an entry needs it.
    pub fn bits(&self) -> u8 {
        self.bits
    }

    /// Table entries in input order.
    pub fn entries(&self) -> &[u16] {
        &self.entries
    }

    /// Entry for a modality value; fractional input is floored.
    pub fn lookup(&self, input: f64) -> u16 {
        let offset = (input.floor() - f64::from(self.first_mapped)).max(0.0);
        let last = self.entries.len() - 1;
        let index = if offset.is_nan() {
            0
        } else {
            (offset as usize).min(last)
        };
        self.entries[index]
    }

    /// Entry for a modality value scaled to 0..=1 by the entry bit depth.
    pub fn normalized(&self, input: f64) -> f32 {
        f32::from(self.lookup(input)) / f32::from(u16::MAX >> (16 - self.bits))
    }
}

#[cfg(test)]
#[path = "voi_lut_tests.rs"]
mod tests;
