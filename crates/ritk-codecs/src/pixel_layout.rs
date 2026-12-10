//! Pixel layout and native sample decoding.
//!
//! # Contract
//! [`decode_native_pixel_bytes_checked`] applies the modality transform
//! `output = sample * slope + intercept`; [`decode_stored_pixel_frame`]
//! returns the untransformed typed samples.

use anyhow::{bail, Result};

mod bits;
pub use bits::{InvalidHighBit, StoredBitField};

mod padding;
pub use padding::{PaddingMarkError, StoredPaddingMask};

mod compressed;
mod stored;
pub(crate) use compressed::{decode_compressed_samples, encode_grayscale_stored_bytes};
pub use stored::{decode_stored_pixel_frame, decode_stored_pixel_frame_at, StoredPixelError};

/// Pixel signedness, replacing ad-hoc `u16` / `bool` representations.
///
/// DICOM PixelRepresentation (0028,0103) encodes signedness as 0 = unsigned,
/// 1 = signed two's complement. This enum lifts that convention into the type
/// system so invalid values (2, 3, …) are unrepresentable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PixelSignedness {
    /// Unsigned pixel representation (PixelRepresentation = 0).
    #[default]
    Unsigned,
    /// Signed (two's complement) pixel representation (PixelRepresentation = 1).
    Signed,
}

impl PixelSignedness {
    /// Returns `true` for [`Signed`](PixelSignedness::Signed).
    pub fn is_signed(self) -> bool {
        matches!(self, Self::Signed)
    }
}

impl From<PixelSignedness> for u16 {
    fn from(value: PixelSignedness) -> Self {
        u16::from(value.is_signed())
    }
}

impl TryFrom<u16> for PixelSignedness {
    type Error = anyhow::Error;

    fn try_from(value: u16) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::Unsigned),
            1 => Ok(Self::Signed),
            other => bail!("pixel_representation={} is invalid; expected 0 or 1", other),
        }
    }
}

impl std::fmt::Display for PixelSignedness {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unsigned => write!(f, "Unsigned(0)"),
            Self::Signed => write!(f, "Signed(1)"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PixelLayout {
    /// Pixel rows in one decoded frame.
    pub rows: usize,
    /// Pixel columns in one decoded frame.
    pub cols: usize,
    /// Samples in each pixel.
    pub samples_per_pixel: usize,
    /// Container width for each sample.
    pub bits_allocated: u16,
    /// Number of meaningful bits in each sample, including the sign bit.
    pub bits_stored: u16,
    /// Whether meaningful samples use unsigned or two's-complement representation.
    pub pixel_representation: PixelSignedness,
    /// Linear modality transform multiplier.
    pub rescale_slope: f32,
    /// Linear modality transform offset.
    pub rescale_intercept: f32,
}

impl PixelLayout {
    pub fn pixels_per_frame(self) -> Result<usize> {
        let pixels = self
            .rows
            .checked_mul(self.cols)
            .ok_or_else(|| anyhow::anyhow!("pixel layout rows*cols overflows usize"))?;
        if pixels == 0 {
            bail!(
                "pixel layout rows={} cols={} yields an empty frame",
                self.rows,
                self.cols
            );
        }
        Ok(pixels)
    }

    pub fn samples_per_frame(self) -> Result<usize> {
        let pixels = self.pixels_per_frame()?;
        if self.samples_per_pixel == 0 {
            bail!("samples_per_pixel=0 is invalid");
        }
        pixels
            .checked_mul(self.samples_per_pixel)
            .ok_or_else(|| anyhow::anyhow!("pixel layout sample count overflows usize"))
    }

    pub fn bytes_per_sample(self) -> Result<usize> {
        if self.bits_stored == 0 || self.bits_stored > self.bits_allocated {
            bail!(
                "bits_stored={} is outside 1..=bits_allocated ({})",
                self.bits_stored,
                self.bits_allocated
            );
        }
        if !self.bits_allocated.is_multiple_of(8) {
            bail!(
                "bits_allocated={} is not byte-addressable",
                self.bits_allocated
            );
        }
        let bytes = (self.bits_allocated / 8) as usize;
        if !(1..=4).contains(&bytes) {
            bail!(
                "bits_allocated={} gives bytes_per_sample={} outside 1..=4",
                self.bits_allocated,
                bytes
            );
        }
        Ok(bytes)
    }

    pub fn bytes_per_frame(self) -> Result<usize> {
        self.samples_per_frame()?
            .checked_mul(self.bytes_per_sample()?)
            .ok_or_else(|| anyhow::anyhow!("pixel layout byte count overflows usize"))
    }

    pub fn validate_rescale_parameters(self) -> Result<()> {
        if !self.rescale_slope.is_finite() {
            bail!("rescale_slope={} is not finite", self.rescale_slope);
        }
        if !self.rescale_intercept.is_finite() {
            bail!("rescale_intercept={} is not finite", self.rescale_intercept);
        }
        Ok(())
    }
}

#[inline]
fn apply_rescale(sample: f32, layout: &PixelLayout) -> f32 {
    sample * layout.rescale_slope + layout.rescale_intercept
}

fn decode_native_pixel_bytes_unchecked(
    bytes: &[u8],
    layout: PixelLayout,
    bits: StoredBitField,
) -> Vec<f32> {
    let sample = |raw| {
        use eunomia::FloatElement;
        apply_rescale(
            f32::from_integer(bits.extract(i64::from(raw), layout.pixel_representation)),
            &layout,
        )
    };
    match layout.bits_allocated {
        8 => bytes.iter().map(|&b| sample(u32::from(b))).collect(),
        16 => bytes
            .chunks_exact(2)
            .map(|c| {
                let raw = u32::from(u16::from_le_bytes([c[0], c[1]]));
                sample(raw)
            })
            .collect(),
        24 => bytes
            .chunks_exact(3)
            .map(|c| sample(u24(c, crate::ByteOrder::LeastSignificantByteFirst)))
            .collect(),
        32 => bytes
            .chunks_exact(4)
            .map(|c| {
                let raw = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                sample(raw)
            })
            .collect(),
        _ => Vec::new(),
    }
}

pub(super) fn u24(bytes: &[u8], byte_order: crate::ByteOrder) -> u32 {
    let [first, second, third] =
        <[u8; 3]>::try_from(bytes).expect("invariant: 24-bit samples contain exactly three bytes");
    match byte_order {
        crate::ByteOrder::LeastSignificantByteFirst => {
            u32::from(first) | (u32::from(second) << 8) | (u32::from(third) << 16)
        }
        crate::ByteOrder::MostSignificantByteFirst => {
            (u32::from(first) << 16) | (u32::from(second) << 8) | u32::from(third)
        }
    }
}

pub fn decode_native_pixel_bytes_checked(bytes: &[u8], layout: PixelLayout) -> Result<Vec<f32>> {
    decode_native_pixel_bytes_at(bytes, layout, None)
}

/// Decode native words using the HighBit declared for this frame.
pub fn decode_native_pixel_bytes_at(
    bytes: &[u8],
    layout: PixelLayout,
    high_bit: Option<u16>,
) -> Result<Vec<f32>> {
    layout.validate_rescale_parameters()?;
    let expected = layout.bytes_per_frame()?;
    if bytes.len() != expected {
        bail!(
            "native pixel byte length {} does not match expected frame byte length {}",
            bytes.len(),
            expected
        );
    }
    let bits = StoredBitField::new(layout.bits_allocated, layout.bits_stored, high_bit)?;
    Ok(decode_native_pixel_bytes_unchecked(bytes, layout, bits))
}

#[cfg(test)]
#[path = "pixel_layout/tests.rs"]
mod tests;

#[cfg(test)]
#[path = "pixel_layout/stored_tests.rs"]
mod stored_tests;
