//! Exact stored-word comparisons for the native decoder.

use super::*;

#[test]
fn full_native_words_match_every_stored_pattern() -> Result<()> {
    let bytes: Vec<_> = (0..=u16::MAX).flat_map(u16::to_le_bytes).collect();
    for signedness in [PixelSignedness::Signed, PixelSignedness::Unsigned] {
        let layout = PixelLayout {
            rows: 256,
            cols: 256,
            samples_per_pixel: 1,
            bits_allocated: 16,
            bits_stored: 16,
            pixel_representation: signedness,
            rescale_slope: -0.0137,
            rescale_intercept: 22.625,
        };
        let owned = decode_native_pixel_bytes_checked(&bytes, layout)?;
        let mut plane = vec![f32::NAN; 65536];
        let mask = decode_native_pixel_bytes_into(&bytes, layout, Some(15), None, &mut plane)?;
        assert!(mask.is_empty());
        for word in 0..=u16::MAX {
            let value = if signedness.is_signed() && word >= 32768 {
                f32::from(word) - 65536.0
            } else {
                f32::from(word)
            };
            let expected = (value * layout.rescale_slope + layout.rescale_intercept).to_bits();
            assert_eq!(owned[usize::from(word)].to_bits(), expected);
            assert_eq!(plane[usize::from(word)].to_bits(), expected);
        }
        assert!(
            decode_native_pixel_bytes_into(&bytes, layout, Some(14), None, &mut plane).is_err()
        );
    }
    Ok(())
}

#[test]
fn native_word_shifts_match_the_general_decoder_at_every_field_position() -> Result<()> {
    let bytes: Vec<u8> = (0..=255_u16)
        .flat_map(|i| i.wrapping_mul(7919).to_le_bytes())
        .collect();
    for bits_stored in 1..=16 {
        for high in (bits_stored - 1)..16 {
            for pixel_representation in [PixelSignedness::Signed, PixelSignedness::Unsigned] {
                let layout = PixelLayout {
                    rows: 1,
                    cols: 256,
                    samples_per_pixel: 1,
                    bits_allocated: 16,
                    bits_stored,
                    pixel_representation,
                    rescale_slope: 1.125,
                    rescale_intercept: -43.25,
                };
                // An unreachable padding code forces the generic stored-bit path.
                let (reference, mask) = decode_native_pixel_bytes_with_padding(
                    &bytes,
                    layout,
                    Some(high),
                    Some(65536..=65536),
                )?;
                assert!(mask.is_empty());
                let mut plane = [f32::NAN; 256];
                decode_native_pixel_bytes_into(&bytes, layout, Some(high), None, &mut plane)?;
                assert!(plane
                    .iter()
                    .zip(reference)
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
            }
        }
    }
    Ok(())
}
