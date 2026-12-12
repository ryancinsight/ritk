//! DICOM RLE Lossless frame encoding (PS3.5 Annex G).
//!
//! # Correctness
//! - Byte Segment `k` of a frame holds byte `k mod W` (most significant
//!   first) of sample component `k div W` of every pixel in raster order,
//!   where `W` is the sample width in bytes (PS3.5 G.2). The decoder inverts
//!   exactly this permutation.
//! - Each row of each segment is PackBits-encoded on its own: "Each row of
//!   the image shall be encoded separately and not cross a row boundary"
//!   (PS3.5 G.3.1). Row `r` of a segment is bytes `[r·cols, (r+1)·cols)`.
//! - Each segment, not each row, is padded once to an even length, and the
//!   header holds the segment count and each segment's byte offset from the
//!   start of the fragment as little-endian `u32` (PS3.5 G.5).

use anyhow::{ensure, Context, Result};
use consus_core::{ByteOrder, EndianScalar};

use super::{HEADER_BYTES, MAX_SEGMENTS};
use crate::packbits::packbits_encode_row;

#[cfg(test)]
mod tests;

/// Widest [`EndianScalar`] sample, in bytes.
const MAX_SAMPLE_BYTES: usize = 8;

/// Encode one frame of interleaved samples into a DICOM RLE Lossless
/// fragment: the 64-byte header followed by one PackBits segment per byte of
/// each sample component (PS3.5 Annex G).
///
/// `samples` holds `rows × cols × samples_per_pixel` values in raster order
/// with the components of a pixel adjacent (Planar Configuration 0). The
/// sample type fixes the number of segments per component, so 8-bit data
/// gives one segment per component and 16-bit data gives two (high byte
/// first).
///
/// # Errors
/// Returns an error when `cols` or `samples_per_pixel` is zero, when
/// `samples` is empty or does not hold whole rows, when the frame needs more
/// than the 15 segments the header can address, or when a segment offset
/// does not fit the header's `u32`.
pub fn encode_rle_lossless_frame<T: EndianScalar + Copy>(
    samples: &[T],
    samples_per_pixel: usize,
    cols: usize,
) -> Result<Vec<u8>> {
    let sample_bytes = T::BYTE_WIDTH;
    let segment_count = samples_per_pixel
        .checked_mul(sample_bytes)
        .context("RLE segment count overflows usize")?;
    ensure!(
        (1..=MAX_SEGMENTS).contains(&segment_count),
        "RLE frame needs {segment_count} segments; the header addresses 1..={MAX_SEGMENTS}"
    );
    ensure!(cols > 0, "RLE frame must have at least one column");
    let row_samples = cols
        .checked_mul(samples_per_pixel)
        .context("RLE row length overflows usize")?;
    ensure!(
        !samples.is_empty() && samples.len().is_multiple_of(row_samples),
        "RLE frame of {} samples is not a whole number of {cols}-column rows of {samples_per_pixel} samples per pixel",
        samples.len()
    );
    let pixels = samples.len() / samples_per_pixel;

    let planes = byte_planes(samples, samples_per_pixel, pixels)?;

    let mut out = vec![0u8; HEADER_BYTES];
    out.reserve(planes.len() + planes.len() / 64 + 2 * segment_count);
    write_header_word(&mut out, 0, segment_count)?;
    for (k, plane) in planes.chunks_exact(pixels).enumerate() {
        let offset = out.len();
        write_header_word(&mut out, k + 1, offset)?;
        encode_segment(plane, cols, &mut out);
    }
    Ok(out)
}

/// Split interleaved samples into the frame's Byte Segments, stored one after
/// another in a single buffer of `segment_count × pixels` bytes (PS3.5 G.2).
fn byte_planes<T: EndianScalar + Copy>(
    samples: &[T],
    samples_per_pixel: usize,
    pixels: usize,
) -> Result<Vec<u8>> {
    let sample_bytes = T::BYTE_WIDTH;
    let mut planes = vec![0u8; samples_per_pixel * sample_bytes * pixels];
    let mut scratch = [0u8; MAX_SAMPLE_BYTES];
    let big_endian = scratch
        .get_mut(..sample_bytes)
        .context("RLE sample is wider than 8 bytes")?;
    for (pixel, components) in samples.chunks_exact(samples_per_pixel).enumerate() {
        for (component, &sample) in components.iter().enumerate() {
            sample
                .to_bytes(big_endian, ByteOrder::BigEndian)
                .context("RLE sample does not fill its byte width")?;
            for (byte_index, &byte) in big_endian.iter().enumerate() {
                planes[(component * sample_bytes + byte_index) * pixels + pixel] = byte;
            }
        }
    }
    Ok(planes)
}

/// Append one Byte Segment to `out`: each `cols`-byte row PackBits-encoded on
/// its own (PS3.5 G.3.1), then one pad byte if the segment's length is odd.
///
/// The header and every earlier segment have even length, so the segment's
/// parity is the parity of `out`.
fn encode_segment(plane: &[u8], cols: usize, out: &mut Vec<u8>) {
    for row in plane.chunks_exact(cols) {
        packbits_encode_row(row, out);
    }
    if !out.len().is_multiple_of(2) {
        out.push(0);
    }
}

/// Write header word `index` (0 is the segment count, `k + 1` is the offset
/// of segment `k`) as a little-endian `u32`.
fn write_header_word(out: &mut [u8], index: usize, value: usize) -> Result<()> {
    let value = u32::try_from(value).context("RLE header value exceeds u32")?;
    let start = index * 4;
    out.get_mut(start..start + 4)
        .context("RLE header word index is out of range")?
        .copy_from_slice(&value.to_le_bytes());
    Ok(())
}
