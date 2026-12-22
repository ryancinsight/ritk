//! DICOM RLE Lossless frame decoding and encoding (PS3.5 Annex G).
//!
//! # Correctness
//! PackBits is lossless and byte-plane reassembly is a permutation from DICOM
//! segment order to little-endian sample order, so decoded integer samples equal
//! the encoded samples exactly before modality LUT application.

use anyhow::{bail, Context, Result};
use consus_core::{read_integer, ByteOrder, EndianScalar};

use crate::packbits_decode;
use std::ops::RangeInclusive;

use crate::pixel_layout::{decode_native_pixel_bytes_with_padding, StoredPaddingMask};
use crate::PixelLayout;

mod encode;

pub use encode::encode_rle_lossless_frame;

/// Size of the RLE header: a segment count and 15 segment offsets, each a
/// little-endian `u32` (PS3.5 G.5).
const HEADER_BYTES: usize = 64;

/// Most segments the RLE header can address (PS3.5 G.5).
const MAX_SEGMENTS: usize = 15;

pub fn decode_rle_lossless_fragment(fragment: &[u8], layout: PixelLayout) -> Result<Vec<f32>> {
    Ok(decode_rle_lossless_fragment_with_padding(fragment, layout, None)?.0)
}

/// Decode an RLE Lossless frame and mark samples whose stored integer lies in `padding`.
///
/// The reassembled native words are classified by the native pixel decoder,
/// before the modality transform.
///
/// # Errors
/// Returns the errors of [`decode_rle_lossless_fragment`], or an allocation
/// error while marking the first padding sample.
pub fn decode_rle_lossless_fragment_with_padding(
    fragment: &[u8],
    layout: PixelLayout,
    padding: Option<RangeInclusive<i64>>,
) -> Result<(Vec<f32>, StoredPaddingMask)> {
    let pixels_per_frame = layout.pixels_per_frame()?;
    // Annex G.2 expands each binary composite pixel to a full byte before
    // forming the RLE byte plane. Native RLE output is therefore unpacked.
    let binary = layout.bits_allocated == 1;
    let layout = if binary {
        anyhow::ensure!(
            layout.samples_per_pixel == 1 && layout.bits_stored == 1,
            "invalid binary RLE layout"
        );
        PixelLayout {
            bits_allocated: 8,
            ..layout
        }
    } else {
        layout
    };
    let bytes_per_sample = layout.bytes_per_sample()?;
    let expected_segments = layout.samples_per_pixel * bytes_per_sample;
    if expected_segments == 0 || expected_segments > MAX_SEGMENTS {
        bail!(
            "RLE segment count {} is outside DICOM header capacity 1..=15",
            expected_segments
        );
    }
    if fragment.len() < HEADER_BYTES {
        bail!(
            "RLE fragment length {} is smaller than {} byte header",
            fragment.len(),
            HEADER_BYTES
        );
    }

    let n_segments = read_le::<u32>(fragment, 0, "RLE segment count")? as usize;
    if n_segments != expected_segments {
        bail!(
            "RLE header declares {} segments; expected {}",
            n_segments,
            expected_segments
        );
    }

    let offsets: Vec<usize> = (0..n_segments)
        .map(|k| read_le::<u32>(fragment, 4 + k * 4, "RLE segment offset").map(|v| v as usize))
        .collect::<Result<Vec<_>>>()?;
    for pair in offsets.windows(2) {
        if pair[0] >= pair[1] {
            bail!(
                "RLE segment offsets are not strictly increasing: {:?}",
                offsets
            );
        }
    }

    let mut segments = Vec::with_capacity(n_segments);
    for (idx, &offset) in offsets.iter().enumerate() {
        if offset >= fragment.len() {
            bail!(
                "RLE segment {} offset {} exceeds fragment length {}",
                idx,
                offset,
                fragment.len()
            );
        }
        let end = if idx + 1 < offsets.len() {
            offsets[idx + 1]
        } else {
            fragment.len()
        };
        let segment = packbits_decode(&fragment[offset..end], pixels_per_frame)
            .with_context(|| format!("RLE PackBits segment {idx} decode failed"))?;
        segments.push(segment);
    }

    if binary {
        let plane = &segments[0];
        anyhow::ensure!(
            plane.iter().all(|&v| v <= 1),
            "nonzero padding bits in binary RLE sample"
        );
        return decode_native_pixel_bytes_with_padding(plane, layout, None, padding);
    }

    // Precompute the segment access order: for each output byte position (sample, le_byte),
    // record which segment index to read. This avoids indexing `segments` with a range
    // loop variable, replacing triple-nested for loops with flat_map iterators.
    let segment_order: Vec<usize> = (0..layout.samples_per_pixel)
        .flat_map(|s| {
            (0..bytes_per_sample).map(move |b| s * bytes_per_sample + (bytes_per_sample - 1 - b))
        })
        .collect();

    let mut raw =
        Vec::with_capacity(pixels_per_frame * layout.samples_per_pixel * bytes_per_sample);
    let segs = &segments;
    raw.extend(
        (0..pixels_per_frame).flat_map(|pi| segment_order.iter().map(move |&si| segs[si][pi])),
    );

    decode_native_pixel_bytes_with_padding(&raw, layout, None, padding)
}

fn read_le<T: EndianScalar>(bytes: &[u8], offset: usize, field: &str) -> Result<T> {
    let end = offset
        .checked_add(T::BYTE_WIDTH)
        .ok_or_else(|| anyhow::anyhow!("{field} offset overflows usize"))?;
    bytes
        .get(offset..end)
        .and_then(|chunk| read_integer(chunk, ByteOrder::LittleEndian))
        .ok_or_else(|| anyhow::anyhow!("{field} at offset {offset} exceeds byte buffer"))
}

#[cfg(test)]
mod tests {
    #![expect(clippy::unwrap_used, reason = "ratchet RITK-UNWRAP-1")]
    use super::*;

    #[test]
    fn rle_8bit_grayscale_fragment_decodes_exact_values() {
        let pixels = [42u8, 7, 128, 255];
        let mut fragment = vec![0u8; 64];
        fragment[0..4].copy_from_slice(&1u32.to_le_bytes());
        fragment[4..8].copy_from_slice(&64u32.to_le_bytes());
        fragment.push((pixels.len() - 1) as u8);
        fragment.extend_from_slice(&pixels);

        let decoded = decode_rle_lossless_fragment(
            &fragment,
            PixelLayout {
                rows: 2,
                cols: 2,
                samples_per_pixel: 1,
                bits_allocated: 8,
                bits_stored: 8,
                pixel_representation: crate::PixelSignedness::Unsigned,
                rescale_slope: 1.0,
                rescale_intercept: 0.0,
            },
        )
        .unwrap();
        assert_eq!(decoded, vec![42.0, 7.0, 128.0, 255.0]);
    }
}
