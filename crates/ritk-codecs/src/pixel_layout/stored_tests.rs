use std::fmt::Debug;

use crate::sample::Sample;
use crate::ByteOrder;

use super::{decode_stored_pixel_frame, PixelLayout, PixelSignedness, StoredPixelError};

fn layout(allocated: u16, stored: u16, signedness: PixelSignedness) -> PixelLayout {
    PixelLayout {
        rows: 1,
        cols: 3,
        samples_per_pixel: 1,
        bits_allocated: allocated,
        bits_stored: stored,
        pixel_representation: signedness,
        rescale_slope: 2.0,
        rescale_intercept: 5.0,
    }
}

fn encode(values: &[u32], width: u16, order: ByteOrder) -> Vec<u8> {
    let width = usize::from(width / 8);
    let mut bytes = Vec::with_capacity(values.len() * width);
    for value in values {
        match order {
            ByteOrder::LeastSignificantByteFirst => {
                bytes.extend_from_slice(&value.to_le_bytes()[..width]);
            }
            ByteOrder::MostSignificantByteFirst => {
                bytes.extend_from_slice(&value.to_be_bytes()[4 - width..]);
            }
        }
    }
    bytes
}

fn case<T, const N: usize>(layout: PixelLayout, raw: [u32; N], order: ByteOrder, expected: [T; N])
where
    T: Sample + PartialEq + Debug,
{
    let bytes = encode(&raw, layout.bits_allocated, order);
    let decoded = decode_stored_pixel_frame(&bytes, layout, order).expect("valid pixel frame");
    assert_eq!(decoded.sample_type(), T::SAMPLE_TYPE);
    let actual = decoded
        .try_into_samples::<T>()
        .expect("layout selects sample type");
    assert_eq!(actual.as_slice(), &expected);
}

macro_rules! cases {
    ($order:expr; $(($allocated:literal, $stored:literal, $sign:ident, $raw:expr, $expected:expr);)+) => {
        $(case(layout($allocated, $stored, PixelSignedness::$sign), $raw, $order, $expected);)+
    };
}

fn error(bytes: &[u8], layout: PixelLayout) -> StoredPixelError {
    decode_stored_pixel_frame(bytes, layout, ByteOrder::LeastSignificantByteFirst)
        .expect_err("invalid pixel frame")
}

fn rejects_layout(layout: PixelLayout) {
    assert!(matches!(
        error(&[], layout),
        StoredPixelError::InvalidLayout(actual) if actual == layout
    ));
}

#[test]
fn decodes_scalar_widths_and_masks_unused_bits_in_both_byte_orders() {
    for order in [
        ByteOrder::LeastSignificantByteFirst,
        ByteOrder::MostSignificantByteFirst,
    ] {
        cases!(order;
            (8, 8, Signed, [0xff, 0x80, 0x7f], [-1_i8, i8::MIN, i8::MAX]);
            (8, 8, Unsigned, [0, 0x80, 0xff], [0_u8, 128, u8::MAX]);
            (8, 4, Unsigned, [0xf0, 0x0f, 0xa5], [0_u8, 15, 5]);
            (16, 12, Signed, [0xf001, 0xf800, 0x07ff], [1_i16, -2048, 2047]);
            (16, 12, Unsigned, [0xf001, 0xf800, 0x07ff], [1_u16, 2048, 2047]);
            (16, 16, Unsigned, [0xffff, 0x8000, 0x7fff], [u16::MAX, 0x8000, 0x7fff]);
            (24, 24, Signed, [0xff_ffff, 0x80_0000, 0x7f_ffff], [-1_i32, -8_388_608, 8_388_607]);
            (24, 20, Signed, [0xf8_0001, 0xf7_ffff, 0xff_ffff], [-524_287_i32, 524_287, -1]);
            (24, 20, Unsigned, [0xf0_0001, 0xff_ffff, 0x80_0000], [1_u32, 1_048_575, 0]);
            (32, 32, Signed, [0xffff_ffff, 0x8000_0000, 0x7fff_ffff], [-1_i32, i32::MIN, i32::MAX]);
            (32, 12, Unsigned, [0xa000_0fff, 0xffff_f800, 0x0000_07ff], [0x0fff_u32, 0x0800, 0x07ff]);
            (32, 32, Unsigned, [16_777_217, u32::MAX, 1], [16_777_217_u32, u32::MAX, 1]);
        );
    }
}

#[test]
fn stored_samples_exclude_modality_rescale() {
    let mut layout = layout(32, 12, PixelSignedness::Signed);
    layout.rescale_slope = f32::NAN;
    layout.rescale_intercept = f32::INFINITY;
    case(
        layout,
        [0xa000_000f, 0xffff_f800, 0x0000_07ff],
        ByteOrder::LeastSignificantByteFirst,
        [15_i32, -2048, 2047],
    );
}

#[test]
fn rejects_non_scalar_malformed_and_unsupported_frames() {
    let color = PixelLayout {
        samples_per_pixel: 3,
        ..layout(8, 8, PixelSignedness::Unsigned)
    };
    assert!(matches!(
        error(&[], color),
        StoredPixelError::UnsupportedSamplesPerPixel { actual: 3 }
    ));
    assert!(matches!(
        error(&[1, 0], layout(16, 16, PixelSignedness::Unsigned)),
        StoredPixelError::ByteLengthMismatch {
            actual: 2,
            expected: 6
        }
    ));
    let empty = PixelLayout {
        rows: 0,
        ..layout(8, 8, PixelSignedness::Unsigned)
    };
    let overflowing = PixelLayout {
        rows: usize::MAX,
        cols: 2,
        ..layout(8, 8, PixelSignedness::Unsigned)
    };
    for layout in [
        layout(1, 1, PixelSignedness::Unsigned),
        layout(16, 17, PixelSignedness::Unsigned),
        empty,
        overflowing,
    ] {
        rejects_layout(layout);
    }
}

#[test]
fn shifted_fields_discard_dirty_bits_on_both_sides_in_either_byte_order() {
    use super::{decode_native_pixel_bytes_at, decode_stored_pixel_frame_at};
    for allocated in [8, 16, 24, 32] {
        let layout = layout(allocated, 4, PixelSignedness::Signed);
        for low in 0..=allocated - 4 {
            let words = [7_u32, 8, 15].map(|code| !(15 << low) | (code << low));
            for order in [
                ByteOrder::LeastSignificantByteFirst,
                ByteOrder::MostSignificantByteFirst,
            ] {
                let frame = encode(&words, allocated, order);
                let high = Some(low + 3);
                let exact =
                    decode_stored_pixel_frame_at(&frame, layout, order, high).expect("valid field");
                assert_eq!(
                    [0, 1, 2].map(|i| exact.integer_at(i)),
                    [Some(7), Some(-8), Some(-1)]
                );
                if order == ByteOrder::LeastSignificantByteFirst {
                    let scaled =
                        decode_native_pixel_bytes_at(&frame, layout, high).expect("valid field");
                    assert_eq!(scaled, [19., -11., 3.]);
                }
            }
        }
    }
}

// Signed five-bit fields occupy bits 2..=6. The two low bits and bit 7
// are deliberately set, so a decoder using container sign or order fails.
#[test]
fn direct_plane_preserves_shifted_samples_padding_and_frame_boundaries() -> anyhow::Result<()> {
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    for width in [8, 16, 24, 32] {
        let (layout, bytes) = tracing::info_span!("arrange", width).in_scope(|| {
            let layout = layout(width, 5, PixelSignedness::Signed);
            let bytes = encode(
                &[0xc3, 0x8f, 0xfb],
                width,
                ByteOrder::LeastSignificantByteFirst,
            );
            (layout, bytes)
        });
        let mut output = [43.0; 5];
        let (mask, owned) =
            tracing::info_span!("act", width).in_scope(|| -> anyhow::Result<_> {
                let mask = super::decode_native_pixel_bytes_into(
                    &bytes,
                    layout,
                    Some(6),
                    Some(-2..=-2),
                    &mut output[1..4],
                )?;
                let owned = super::decode_native_pixel_bytes_with_padding(
                    &bytes,
                    layout,
                    Some(6),
                    Some(-2..=-2),
                )?;
                Ok((mask, owned))
            })?;
        tracing::info_span!("assert", width).in_scope(|| {
            assert_eq!(output, [43.0, -27.0, 11.0, 1.0, 43.0]);
            assert_eq!(&output[1..4], owned.0);
            assert_eq!(mask, owned.1);
            assert_eq!(
                [0, 1, 2, 3].map(|i| mask.is_padding(i)),
                [Some(false), Some(false), Some(true), None]
            );
            for length in [2, 4] {
                let before = output;
                assert!(super::decode_native_pixel_bytes_into(
                    &bytes,
                    layout,
                    Some(6),
                    None,
                    &mut output[..length]
                )
                .is_err());
                assert_eq!(output, before);
            }
        });
    }
    Ok(())
}
