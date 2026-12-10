//! Stored integer and IEEE floating-point values at their encoded precision.
use crate::PixelLayout;
use eunomia::{FloatElement, NumericElement};
use num_bigint::{BigInt, Sign};
use std::fmt::{self, Display};

// At 2^52, binary64 spacing reaches one; integer exactness extends through 2^53.
const ADJACENT_INTEGER_LIMIT: f64 = 4_503_599_627_370_496.0;

#[derive(Clone, Debug, PartialEq)]
pub enum StoredScalar {
    Unsigned(u64),
    Signed(i64),
    Wide(BigInt),
    Float(f32),
    Double(f64),
}

impl StoredScalar {
    pub(super) fn integer(word: &[u8], stored: u16, low: u16, signed: bool) -> Self {
        let word = &word[usize::from(low / 8)..];
        let offset = low % 8;
        let used = &word[..(usize::from(stored) + usize::from(offset)).div_ceil(8)];
        if stored <= 64 {
            let mut bytes = [0; 8];
            let len = used.len().min(8);
            bytes[..len].copy_from_slice(&used[..len]);
            let mut code = u64::from_le_bytes(bytes) >> offset;
            if let Some(&last) = used.get(8) {
                code |= u64::from(last) << (64 - offset);
            }
            let shift = 64 - stored;
            let aligned = code << shift;
            return if signed {
                Self::Signed(i64::from_le_bytes(aligned.to_le_bytes()) >> shift)
            } else {
                Self::Unsigned(aligned >> shift)
            };
        }
        let modulus = BigInt::from(1u8) << usize::from(stored);
        let value = (BigInt::from_bytes_le(num_bigint::Sign::Plus, used) >> usize::from(offset))
            & (&modulus - 1u8);
        Self::Wide(if signed && value.bit(u64::from(stored - 1)) {
            value - modulus
        } else {
            value
        })
    }

    fn to_f64(&self) -> f64 {
        match self {
            Self::Unsigned(n) => <u64 as NumericElement>::to_f64(*n),
            Self::Signed(n) => <i64 as NumericElement>::to_f64(*n),
            Self::Wide(n) => super::affine::scaled(n, 0),
            Self::Float(n) => f64::from(*n),
            Self::Double(n) => *n,
        }
    }

    /// Difference from a modality window centre before conversion to display precision.
    pub fn window_offset(&self, slope: f64, intercept: f64, center: f64) -> f64 {
        let approximate = self.to_f64();
        if slope.is_finite()
            && intercept.is_finite()
            && center.is_finite()
            && approximate.abs().max(center.abs()).max(intercept.abs()) >= ADJACENT_INTEGER_LIMIT
        {
            let (n, exponent) = match self {
                Self::Unsigned(n) => (BigInt::from(*n), 0),
                Self::Signed(n) => (BigInt::from(*n), 0),
                Self::Wide(n) => (n.clone(), 0),
                _ if approximate.is_finite() => {
                    let (mantissa, exponent) = super::affine::parts(approximate);
                    (BigInt::from(mantissa), exponent)
                }
                _ => return approximate.mul_add(slope, intercept - center),
            };
            return super::affine::centered(n, exponent, slope, intercept, center);
        }
        approximate.mul_add(slope, intercept - center)
    }

    pub(super) fn display_value(&self, layout: PixelLayout) -> f32 {
        if layout.rescale_slope == 1. && layout.rescale_intercept == 0. {
            return match self {
                Self::Signed(n) => f32::from_integer(*n),
                Self::Unsigned(n) => *n as f32,
                Self::Wide(n) => {
                    let value =
                        u128::try_from(n.magnitude()).map_or(f32::INFINITY, |word| word as f32);
                    if n.sign() == Sign::Minus {
                        -value
                    } else {
                        value
                    }
                }
                Self::Float(n) => *n,
                Self::Double(n) => f32::from_f64(*n),
            };
        }
        f32::from_f64(self.window_offset(
            f64::from(layout.rescale_slope),
            f64::from(layout.rescale_intercept),
            0.,
        ))
    }
}

impl Display for StoredScalar {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsigned(n) => Display::fmt(n, f),
            Self::Signed(n) => Display::fmt(n, f),
            Self::Wide(n) => Display::fmt(n, f),
            Self::Float(n) => Display::fmt(n, f),
            Self::Double(n) => Display::fmt(n, f),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout(slope: f32, intercept: f32) -> PixelLayout {
        PixelLayout {
            rows: 1,
            cols: 1,
            samples_per_pixel: 1,
            bits_allocated: 64,
            bits_stored: 64,
            pixel_representation: crate::PixelSignedness::Unsigned,
            rescale_slope: slope,
            rescale_intercept: intercept,
        }
    }

    #[test]
    fn all_byte_aligned_us_widths_admit_the_full_stored_sign_bit() {
        for bytes in 1u16..=u16::MAX / 8 {
            let allocated = bytes * 8;
            let raw = vec![0xff; usize::from(bytes)];
            let signed = StoredScalar::integer(&raw, allocated, 0, true);
            assert!(
                matches!(signed, StoredScalar::Signed(-1))
                    || matches!(signed,StoredScalar::Wide(ref n) if n == &BigInt::from(-1))
            );
            assert_eq!(
                StoredScalar::integer(&raw, 1, 0, false),
                StoredScalar::Unsigned(1)
            );
        }
    }

    #[test]
    fn shifted_wide_fields_cross_byte_and_machine_word_boundaries() {
        let mut bytes = [0xff; 10];
        // Clear field bit zero. All higher field bits, and all unused bits, stay set.
        bytes[1] = 0xf7;
        assert_eq!(
            StoredScalar::integer(&bytes, 64, 11, false),
            StoredScalar::Unsigned(u64::MAX - 1)
        );
        assert_eq!(
            StoredScalar::integer(&bytes, 64, 11, true),
            StoredScalar::Signed(-2)
        );
        assert_eq!(
            StoredScalar::integer(&bytes, 67, 11, true),
            StoredScalar::Wide(BigInt::from(-2))
        );
    }

    #[test]
    fn primitive_extremes_keep_native_ieee_rounding() {
        let identity = layout(1.0, 0.0);
        let signed = StoredScalar::Signed(i64::MIN);
        let unsigned = StoredScalar::Unsigned(u64::MAX);
        let midpoint = StoredScalar::Double(f64::from_bits(0x3ff0_0000_1000_0000));
        let negative_zero = StoredScalar::Double(-0.0);

        assert_eq!(signed.to_f64().to_bits(), (-2.0_f64.powi(63)).to_bits());
        assert_eq!(unsigned.to_f64().to_bits(), 2.0_f64.powi(64).to_bits());
        assert_eq!(
            signed.display_value(identity).to_bits(),
            (-2.0_f32.powi(63)).to_bits()
        );
        assert_eq!(
            midpoint.display_value(identity).to_bits(),
            1.0_f32.to_bits()
        );
        assert_eq!(
            negative_zero.display_value(identity).to_bits(),
            (-0.0_f32).to_bits()
        );
    }

    #[test]
    fn rescaling_retains_adjacent_wide_values_and_narrows_once() {
        let adjacent = StoredScalar::Unsigned((1u64 << 52) + 1);
        assert_eq!(
            adjacent.window_offset(1.0, 0.0, ADJACENT_INTEGER_LIMIT),
            1.0
        );

        let midpoint = StoredScalar::Double(f64::from_bits(0x3ff0_0000_1000_0000));
        assert_eq!(
            midpoint.display_value(layout(2.0, -1.0)).to_bits(),
            1.0_f32.next_up().to_bits()
        );
    }

    #[test]
    fn wide_display_keeps_sticky_bits_and_overflow_boundary() {
        let identity = layout(1.0, 0.0);
        let sticky: BigInt = (BigInt::from(1u8) << 99) + (BigInt::from(1u8) << 75) + 16u8;
        let rounded = 2.0_f32.powi(99).next_up();

        assert_eq!(
            StoredScalar::Wide(sticky.clone())
                .display_value(identity)
                .to_bits(),
            rounded.to_bits()
        );
        assert_eq!(
            StoredScalar::Wide(-sticky)
                .display_value(identity)
                .to_bits(),
            (-rounded).to_bits()
        );
        assert_eq!(
            StoredScalar::Wide(BigInt::from(u128::MAX))
                .display_value(identity)
                .to_bits(),
            f32::INFINITY.to_bits()
        );
        assert_eq!(
            StoredScalar::Wide(BigInt::from(1u8) << 128)
                .display_value(identity)
                .to_bits(),
            f32::INFINITY.to_bits()
        );
    }
}
