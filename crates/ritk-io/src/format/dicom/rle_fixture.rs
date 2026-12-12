//! Hand-built DICOM RLE Lossless fragments for tests (PS3.5 Annex G).

const HEADER_BYTES: usize = 64;

/// Append the PackBits runs of one row (PS3.5 G.3.1), without padding.
///
/// - Header byte h encodes run type:
///   - h ∈ [0, 127]: literal run of (h + 1) bytes.
///   - h ∈ [129, 255]: repeat run of (257 − h) copies of the following byte.
///   - h = 128 (0x80): no-op.
/// - Repeat count ∈ [2, 128], header = 257 − count ∈ [129, 255].
/// - Literal count ∈ [1, 128], header = count − 1 ∈ [0, 127].
fn packbits_row(data: &[u8], out: &mut Vec<u8>) {
    let mut i = 0;
    while i < data.len() {
        let mut repeat = 1usize;
        while i + repeat < data.len() && data[i + repeat] == data[i] && repeat < 128 {
            repeat += 1;
        }
        if repeat >= 2 {
            out.push((257 - repeat) as u8);
            out.push(data[i]);
            i += repeat;
            continue;
        }
        let lit_start = i;
        let mut lit = 1usize;
        while i + lit < data.len() && lit < 128 {
            if i + lit + 1 < data.len() && data[i + lit] == data[i + lit + 1] {
                break;
            }
            lit += 1;
        }
        out.push((lit - 1) as u8);
        out.extend_from_slice(&data[lit_start..lit_start + lit]);
        i += lit;
    }
}

/// Encode one byte plane of `cols`-sample rows as an RLE segment.
///
/// PS3.5 G.3.1 requires each row to be encoded separately, so no run crosses
/// a row boundary, and the whole segment, not each row, is padded once to
/// even length.
fn rle_segment(plane: &[u8], cols: usize) -> Vec<u8> {
    assert!(
        cols > 0 && plane.len().is_multiple_of(cols),
        "plane holds whole rows"
    );
    let mut out = Vec::with_capacity(plane.len() + plane.len() / 128 + 2);
    for row in plane.chunks_exact(cols) {
        packbits_row(row, &mut out);
    }
    if out.len() % 2 != 0 {
        out.push(0x00);
    }
    out
}

/// Assemble a single-segment DICOM RLE Lossless fragment for 8-bit
/// single-channel data of `cols` columns: the 64-byte header (one segment
/// at offset 64) followed by the segment (PS3.5 Annex G.4.1).
pub(crate) fn build_rle_fragment(pixels: &[u8], cols: usize) -> Vec<u8> {
    build_rle_fragment_from_planes(&[pixels], cols)
}

/// Assemble a multi-segment RLE Lossless fragment, one segment per byte
/// plane of `cols`-sample rows (for 8-bit RGB: the R, G and B planes,
/// PS3.5 Annex G.2).
///
/// The 64-byte header holds the segment count and then each segment's offset
/// from the start of the fragment, all `u32` little-endian.
pub(crate) fn build_rle_fragment_from_planes(planes: &[&[u8]], cols: usize) -> Vec<u8> {
    assert!(
        (1..=15).contains(&planes.len()),
        "RLE allows 1..=15 segments"
    );
    let segments: Vec<Vec<u8>> = planes
        .iter()
        .map(|plane| rle_segment(plane, cols))
        .collect();
    let mut header = [0u32; 16];
    header[0] = u32::try_from(segments.len()).expect("segment count fits u32");
    let mut offset = HEADER_BYTES;
    for (slot, segment) in header[1..].iter_mut().zip(&segments) {
        *slot = u32::try_from(offset).expect("segment offset fits u32");
        offset += segment.len();
    }
    let mut out = Vec::with_capacity(offset);
    for word in header {
        out.extend_from_slice(&word.to_le_bytes());
    }
    for segment in &segments {
        out.extend_from_slice(segment);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::rle_segment;

    /// Two identical rows of four equal bytes are two repeat runs of 4
    /// (header 253), never one run of 8 across the row boundary.
    #[test]
    fn runs_stop_at_row_boundaries() {
        assert_eq!(rle_segment(&[5; 8], 4), [253, 5, 253, 5]);
        assert_eq!(rle_segment(&[5; 8], 8), [249, 5]);
    }

    /// Rows of odd encoded length are not padded individually; only the
    /// whole segment is padded, once, at its end.
    #[test]
    fn segment_is_padded_once_at_the_end() {
        assert_eq!(rle_segment(&[1, 2, 1, 2], 2), [1, 1, 2, 1, 1, 2]);
        assert_eq!(
            rle_segment(&[1, 2, 3, 1, 2, 3], 3),
            [2, 1, 2, 3, 2, 1, 2, 3]
        );
        assert_eq!(rle_segment(&[1, 2], 2), [1, 1, 2, 0]);
    }
}
