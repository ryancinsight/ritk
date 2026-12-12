//! Tests for the RLE Lossless encoder against PS3.5 Annex G.

use proptest::prelude::*;

use super::{encode_rle_lossless_frame, encode_segment};
use crate::packbits_decode;
use crate::rle::{decode_rle_lossless_fragment, HEADER_BYTES};
use crate::{PixelLayout, PixelSignedness};

fn segment(plane: &[u8], cols: usize) -> Vec<u8> {
    let mut out = Vec::new();
    encode_segment(plane, cols, &mut out);
    out
}

fn header_word(fragment: &[u8], index: usize) -> usize {
    let bytes: [u8; 4] = fragment[index * 4..index * 4 + 4]
        .try_into()
        .expect("header word is four bytes");
    usize::try_from(u32::from_le_bytes(bytes)).expect("u32 fits usize")
}

/// Segment `k` of `fragment`, from its header offset to the next offset or
/// the end of the fragment (PS3.5 G.5).
fn segment_bytes(fragment: &[u8], k: usize) -> &[u8] {
    let count = header_word(fragment, 0);
    let start = header_word(fragment, k + 1);
    let end = if k + 1 < count {
        header_word(fragment, k + 2)
    } else {
        fragment.len()
    };
    &fragment[start..end]
}

/// Split an encoded segment into the encoded bytes of each row, asserting
/// that every row ends exactly on a run boundary, so no run crosses a row
/// (PS3.5 G.3.1).
fn split_rows(encoded: &[u8], rows: usize, cols: usize) -> Vec<&[u8]> {
    let mut parts = Vec::with_capacity(rows);
    let mut pos = 0;
    for row in 0..rows {
        let start = pos;
        let mut decoded = 0;
        while decoded < cols {
            let header = encoded[pos] as i8;
            let (count, len) = match header {
                0..=127 => (header as usize + 1, header as usize + 2),
                -127..=-1 => ((-(header as i16)) as usize + 1, 2),
                _ => (0, 1),
            };
            decoded += count;
            pos += len;
        }
        assert_eq!(decoded, cols, "a run crosses the end of row {row}");
        parts.push(&encoded[start..pos]);
    }
    assert!(
        encoded.len() - pos <= 1,
        "only the single pad byte may follow the last row"
    );
    parts
}

fn layout(rows: usize, cols: usize, samples_per_pixel: usize, bits: u16) -> PixelLayout {
    PixelLayout {
        rows,
        cols,
        samples_per_pixel,
        bits_allocated: bits,
        bits_stored: bits,
        pixel_representation: PixelSignedness::Unsigned,
        rescale_slope: 1.0,
        rescale_intercept: 0.0,
    }
}

/// The #1469 repro: a uniform 4×4 frame of 1000 (0x03E8). Each segment is
/// four row-sized repeat runs of 4 (header 0xFD), never one run of 16.
#[test]
fn uniform_frame_emits_one_run_per_row_and_header_offsets() {
    let fragment = encode_rle_lossless_frame(&[1000u16; 16], 1, 4).expect("encode");
    assert_eq!(header_word(&fragment, 0), 2, "two segments for 16-bit data");
    assert_eq!(header_word(&fragment, 1), HEADER_BYTES);
    assert_eq!(header_word(&fragment, 2), HEADER_BYTES + 8);
    assert!(fragment[12..HEADER_BYTES].iter().all(|&b| b == 0));
    assert_eq!(segment_bytes(&fragment, 0), [0xFD, 0x03].repeat(4));
    assert_eq!(segment_bytes(&fragment, 1), [0xFD, 0xE8].repeat(4));
}

/// Runs of equal bytes that span row ends are cut at each row boundary, and
/// every row decodes on its own to exactly that row.
#[test]
fn rows_decode_independently_when_runs_would_cross_boundaries() {
    let cols = 4;
    let pixels: [u8; 16] = [1, 2, 9, 9, 9, 9, 3, 4, 5, 5, 5, 5, 5, 5, 5, 5];
    let fragment = encode_rle_lossless_frame(&pixels, 1, cols).expect("encode");
    let encoded = segment_bytes(&fragment, 0);
    let rows = split_rows(encoded, 4, cols);
    for (row, (part, expected)) in rows.iter().zip(pixels.chunks_exact(cols)).enumerate() {
        let decoded = packbits_decode(part, cols).expect("row decodes alone");
        assert_eq!(decoded, expected, "row {row}");
    }
    // The last two rows are one run of 8 fives in the byte stream, but two
    // repeat runs of 4 (header 0xFD) in the encoding.
    assert_eq!(rows[2], [0xFD, 5]);
    assert_eq!(rows[3], [0xFD, 5]);
}

/// Two identical rows of four equal bytes are two repeat runs, while one
/// eight-byte row is a single run.
#[test]
fn runs_stop_at_row_boundaries() {
    assert_eq!(segment(&[5; 8], 4), [0xFD, 5, 0xFD, 5]);
    assert_eq!(segment(&[5; 8], 8), [0xF9, 5]);
}

/// Rows of odd encoded length are not padded individually; only the whole
/// segment is padded, once, at its end (PS3.5 G.5).
#[test]
fn segment_is_padded_once_at_the_end() {
    assert_eq!(segment(&[1, 2, 1, 2], 2), [1, 1, 2, 1, 1, 2]);
    assert_eq!(segment(&[1, 2, 3, 1, 2, 3], 3), [2, 1, 2, 3, 2, 1, 2, 3]);
    assert_eq!(segment(&[1, 2], 2), [1, 1, 2, 0]);
}

/// An odd-length first segment is padded, so the second offset in the header
/// points past the pad byte and every segment starts at an even offset.
#[test]
fn odd_segment_is_padded_before_the_next_offset() {
    // Each segment is one two-byte literal run (three bytes) plus a pad.
    let fragment = encode_rle_lossless_frame(&[0x0107u16, 0x0207], 1, 2).expect("encode");
    assert_eq!(segment_bytes(&fragment, 0), [1, 1, 2, 0]);
    assert_eq!(header_word(&fragment, 2), HEADER_BYTES + 4);
    assert_eq!(segment_bytes(&fragment, 1), [1, 7, 7, 0]);
    assert!(fragment.len().is_multiple_of(2));
}

#[test]
fn rejects_frames_the_header_or_rows_cannot_describe() {
    assert!(
        encode_rle_lossless_frame(&[1u8; 4], 1, 0).is_err(),
        "zero columns"
    );
    assert!(
        encode_rle_lossless_frame(&[1u8; 5], 1, 2).is_err(),
        "partial row"
    );
    assert!(
        encode_rle_lossless_frame::<u8>(&[], 1, 2).is_err(),
        "empty frame"
    );
    assert!(
        encode_rle_lossless_frame(&[1u8; 4], 0, 2).is_err(),
        "no samples"
    );
    assert!(
        encode_rle_lossless_frame(&[1u16; 16], 8, 1).is_err(),
        "16 segments exceed the header"
    );
}

#[test]
fn rgb_frame_round_trips_through_the_decoder() {
    let samples: Vec<u8> = (0..2 * 3 * 3).map(|i| (i * 37 % 251) as u8).collect();
    let fragment = encode_rle_lossless_frame(&samples, 3, 3).expect("encode");
    assert_eq!(header_word(&fragment, 0), 3);
    let decoded = decode_rle_lossless_fragment(&fragment, layout(2, 3, 3, 8)).expect("decode");
    let expected: Vec<f32> = samples.iter().copied().map(f32::from).collect();
    assert_eq!(decoded, expected);
}

proptest! {
    /// 8-bit frames of any shape decode exactly, and every segment splits
    /// into whole rows.
    #[test]
    fn eight_bit_round_trip(
        rows in 1usize..=6,
        cols in 1usize..=300,
        seed in proptest::collection::vec(0u8..=3, 1..=64),
    ) {
        let pixels: Vec<u8> = (0..rows * cols).map(|i| seed[i % seed.len()] * 60).collect();
        let fragment = encode_rle_lossless_frame(&pixels, 1, cols).expect("encode");
        split_rows(segment_bytes(&fragment, 0), rows, cols);
        let decoded = decode_rle_lossless_fragment(&fragment, layout(rows, cols, 1, 8)).expect("decode");
        let expected: Vec<f32> = pixels.iter().copied().map(f32::from).collect();
        prop_assert_eq!(decoded, expected);
    }

    /// 16-bit frames decode exactly through the high- then low-byte segments.
    #[test]
    fn sixteen_bit_round_trip(
        rows in 1usize..=6,
        cols in 1usize..=300,
        seed in proptest::collection::vec(any::<u16>(), 1..=8),
    ) {
        let pixels: Vec<u16> = (0..rows * cols).map(|i| seed[(i / 5) % seed.len()]).collect();
        let fragment = encode_rle_lossless_frame(&pixels, 1, cols).expect("encode");
        for k in 0..2 {
            split_rows(segment_bytes(&fragment, k), rows, cols);
        }
        let decoded = decode_rle_lossless_fragment(&fragment, layout(rows, cols, 1, 16)).expect("decode");
        let expected: Vec<f32> = pixels.iter().copied().map(f32::from).collect();
        prop_assert_eq!(decoded, expected);
    }
}
