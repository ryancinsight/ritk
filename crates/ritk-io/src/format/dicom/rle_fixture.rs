//! Hand-built DICOM RLE Lossless fragments for tests (PS3.5 Annex G).

const HEADER_BYTES: usize = 64;

/// DICOM RLE Lossless PackBits encoder per DICOM PS3.5 Annex G.3.1.
///
/// Specification:
/// - Header byte h encodes run type:
///   - h ∈ [0, 127]: literal run of (h + 1) bytes.
///   - h ∈ [129, 255]: repeat run of (257 − h) copies of the following byte.
///   - h = 128 (0x80): no-op.
/// - Repeat count ∈ [2, 128], header = 257 − count ∈ [129, 255].
/// - Literal count ∈ [1, 128], header = count − 1 ∈ [0, 127].
/// - Segment padded to even length per PS3.5 Annex G.3.2.
pub(crate) fn packbits_encode(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() + data.len() / 128 + 2);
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
    if out.len() % 2 != 0 {
        out.push(0x00);
    }
    out
}

/// Assemble a single-segment DICOM RLE Lossless fragment for 8-bit
/// single-channel data: the 64-byte header (one segment at offset 64)
/// followed by the PackBits segment (PS3.5 Annex G.4.1).
pub(crate) fn build_rle_fragment(pixels: &[u8]) -> Vec<u8> {
    build_rle_fragment_from_planes(&[pixels])
}

/// Assemble a multi-segment RLE Lossless fragment, one PackBits segment per
/// byte plane (for 8-bit RGB: the R, G and B planes, PS3.5 Annex G.2).
///
/// The 64-byte header holds the segment count and then each segment's offset
/// from the start of the fragment, all `u32` little-endian.
pub(crate) fn build_rle_fragment_from_planes(planes: &[&[u8]]) -> Vec<u8> {
    assert!(
        (1..=15).contains(&planes.len()),
        "RLE allows 1..=15 segments"
    );
    let segments: Vec<Vec<u8>> = planes.iter().map(|plane| packbits_encode(plane)).collect();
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
