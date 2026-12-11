//! Test-only RGB codestreams for the codec PlanarConfiguration tests (#1374).
//!
//! Codec streams decode to interleaved samples whatever PlanarConfiguration
//! declares, so each fixture is encoded once and written under both header
//! values. These fixtures check that the loaders tolerate a planar=1 header
//! on a codec stream; they do not qualify the conformance of such headers,
//! and the JPEG-LS streams do not qualify multi-component JPEG-LS support.
//!
//! JPEG baseline is assembled from three grayscale scans of the `image`
//! crate's encoder under explicit RGB components; JPEG 2000 lossless comes
//! from OpenJPEG, and JPEG-LS from CharLS.

/// JPEG Baseline (Process 1) transfer syntax.
pub(crate) const JPEG_BASELINE: &str = "1.2.840.10008.1.2.4.50";
/// JPEG 2000 Image Compression (Lossless Only) transfer syntax.
pub(crate) const JPEG_2000_LOSSLESS: &str = "1.2.840.10008.1.2.4.90";

/// Rows x columns of the JPEG frames: two 8 x 8 blocks per component.
pub(crate) const JPEG_DIMENSIONS: [u16; 2] = [8, 16];
/// Largest per-sample difference accepted between the JPEG input and its
/// decoded samples: the quality-100 quantizer is 1, so only DCT rounding
/// remains. A YCbCr reading of the RGB components misses by far more.
pub(crate) const JPEG_TOLERANCE: f32 = 2.0;

/// Interleaved 8-bit RGB for JPEG frame `frame`.
///
/// Red is `20 + 4x + 4y + 10f`, green is `230 - 6x - 3y` and blue is a
/// checkerboard of 128 and 168: the channels are unrelated, so a decoder
/// that applied a YCbCr transform to them would not reproduce the input.
pub(crate) fn jpeg_rgb_samples(frame: u8) -> Vec<u8> {
    let [rows, cols] = JPEG_DIMENSIONS;
    (0..rows)
        .flat_map(|y| (0..cols).map(move |x| (x, y)))
        .flat_map(|(x, y)| {
            [
                20 + 4 * x + 4 * y + 10 * u16::from(frame),
                230 - 6 * x - 3 * y,
                128 + 40 * ((x + y) % 2),
            ]
        })
        .map(|value| u8::try_from(value).expect("JPEG sample fits u8"))
        .collect()
}

/// Encode interleaved RGB samples of [`JPEG_DIMENSIONS`] as one baseline
/// JPEG fragment whose components are explicitly RGB, padded to even length
/// (PS3.5 A.4).
///
/// Each channel is encoded as a grayscale image; its scan becomes one
/// non-interleaved scan of a three-component frame with component ids
/// `R`, `G`, `B` and an Adobe APP14 segment declaring transform 0, so no
/// color transform is applied on encode or decode.
pub(crate) fn jpeg_baseline_rgb(samples: &[u8]) -> Vec<u8> {
    let [rows, cols] = JPEG_DIMENSIONS;
    let scans = [0, 1, 2].map(|c| {
        let plane: Vec<u8> = samples.iter().skip(c).step_by(3).copied().collect();
        let mut gray = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut gray, 100)
            .encode(
                &plane,
                cols.into(),
                rows.into(),
                image::ExtendedColorType::L8,
            )
            .expect("grayscale JPEG encode");
        GrayScan::parse(&gray)
    });
    let [red, green, blue] = &scans;
    assert!(
        [green, blue].iter().all(|scan| scan.tables == red.tables),
        "all channels share the quality-100 tables"
    );
    let mut out = vec![0xFF, 0xD8];
    segment(&mut out, 0xEE, b"Adobe\x00\x64\x00\x00\x00\x00\x00");
    out.extend_from_slice(&red.tables);
    let mut frame = vec![8];
    frame.extend_from_slice(&rows.to_be_bytes());
    frame.extend_from_slice(&cols.to_be_bytes());
    frame.push(3);
    for id in *b"RGB" {
        frame.extend_from_slice(&[id, 0x11, 0]);
    }
    segment(&mut out, 0xC0, &frame);
    for (id, scan) in b"RGB".iter().zip(&scans) {
        segment(&mut out, 0xDA, &[1, *id, 0x00, 0, 63, 0]);
        out.extend_from_slice(&scan.entropy);
    }
    out.extend_from_slice(&[0xFF, 0xD9]);
    pad_even(out)
}

/// The DQT and DHT segments and the entropy-coded scan of a single-scan
/// grayscale baseline JPEG.
struct GrayScan {
    tables: Vec<u8>,
    entropy: Vec<u8>,
}

impl GrayScan {
    fn parse(jpeg: &[u8]) -> Self {
        let mut tables = Vec::new();
        let mut at = 2;
        loop {
            assert_eq!(jpeg[at], 0xFF, "marker at {at}");
            let marker = jpeg[at + 1];
            let end = at + 2 + usize::from(u16::from_be_bytes([jpeg[at + 2], jpeg[at + 3]]));
            match marker {
                0xDB | 0xC4 => tables.extend_from_slice(&jpeg[at..end]),
                0xDA => {
                    assert_eq!(&jpeg[jpeg.len() - 2..], [0xFF, 0xD9], "scan ends at EOI");
                    let entropy = jpeg[end..jpeg.len() - 2].to_vec();
                    return Self { tables, entropy };
                }
                _ => {}
            }
            at = end;
        }
    }
}

/// Append marker segment `marker` with `payload` and its length field.
fn segment(out: &mut Vec<u8>, marker: u8, payload: &[u8]) {
    let length = u16::try_from(payload.len() + 2).expect("JPEG segment length");
    out.extend_from_slice(&[0xFF, marker]);
    out.extend_from_slice(&length.to_be_bytes());
    out.extend_from_slice(payload);
}

/// Rows x columns of the JPEG 2000 fixture.
pub(crate) const J2K_DIMENSIONS: [u16; 2] = [33, 35];

/// The three-component, transform-free, reversible JPEG 2000 codestream,
/// padded to even length.
///
/// The file is a copy of `ritk-codecs`' `classic-color-rgb.j2c` profile
/// fixture (OpenJPEG 2.5.3, two decompositions, color transform disabled),
/// kept in this crate so the packaged `ritk-io` tests build on their own.
pub(crate) fn j2k_lossless_rgb() -> Vec<u8> {
    pad_even(include_bytes!("../../../tests/fixtures/jpeg2000/classic-color-rgb.j2c").to_vec())
}

/// The samples encoded in [`j2k_lossless_rgb`], interleaved: channel `c` of
/// the pixel at column `x`, row `y` is
/// `(11x + 17y + 57c + (c + 1)(x XOR y)) mod 256`.
pub(crate) fn j2k_rgb_samples() -> Vec<u8> {
    let [rows, cols] = J2K_DIMENSIONS.map(usize::from);
    (0..rows * cols)
        .flat_map(|i| {
            let (x, y) = (i % cols, i / cols);
            (0..3).map(move |c| (11 * x + 17 * y + 57 * c + (c + 1) * (x ^ y)) % 256)
        })
        .map(|value| u8::try_from(value).expect("reduced modulo 256"))
        .collect()
}

fn pad_even(mut fragment: Vec<u8>) -> Vec<u8> {
    if fragment.len() % 2 == 1 {
        fragment.push(0);
    }
    fragment
}

/// CharLS 2.4.2 fixtures from the JPEG-LS codec generator. Local copies keep
/// the packaged I/O crate tests independent of sibling checkout paths.
pub(crate) fn jls_lossless_rgb_frames() -> [Vec<u8>; 2] {
    [
        pad_even(include_bytes!("../../../tests/fixtures/jpeg_ls/rgb8-mode0.jls").to_vec()),
        pad_even(include_bytes!("../../../tests/fixtures/jpeg_ls/rgb8-mode2-second.jls").to_vec()),
    ]
}

pub(crate) const JPEG_LS_LOSSLESS: &str = "1.2.840.10008.1.2.4.80";
pub(crate) const JLS_DIMENSIONS: [u16; 2] = [9, 13];

pub(crate) fn jls_rgb_samples(offset: u16) -> Vec<f32> {
    let [rows, cols] = JLS_DIMENSIONS;
    (0..rows)
        .flat_map(|y| (0..cols).map(move |x| (x, y)))
        .flat_map(|(x, y)| {
            (0..3).map(move |c| {
                if x < 4 && y < 3 {
                    0.0
                } else {
                    f32::from((31 * x + 43 * y + 701 * c + (x ^ y) * (c + 1) * 19 + offset) % 256)
                }
            })
        })
        .collect()
}

/// Near-lossless production stream and independent CharLS pixel oracle.
pub(crate) fn jls_near_lossless_rgb() -> (Vec<u8>, Vec<f32>) {
    let fragment = include_bytes!("../../../tests/fixtures/jpeg_ls/rgb8-near100-mode1.jls");
    let expected = include_bytes!("../../../tests/fixtures/jpeg_ls/rgb8-near100-mode1.rgb16le");
    (
        pad_even(fragment.to_vec()),
        expected
            .chunks_exact(2)
            .map(|sample| f32::from(u16::from_le_bytes([sample[0], sample[1]])))
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::{jpeg_baseline_rgb, jpeg_rgb_samples};

    /// The JPEG fixture declares RGB explicitly: Adobe transform 0, component
    /// ids `R`, `G`, `B`, and no JFIF segment (which would imply YCbCr).
    #[test]
    fn jpeg_fixture_declares_explicit_rgb_components() {
        let jpeg = jpeg_baseline_rgb(&jpeg_rgb_samples(0));
        assert_eq!(&jpeg[2..6], &[0xFF, 0xEE, 0, 14]);
        assert_eq!(&jpeg[6..11], b"Adobe");
        assert_eq!(jpeg[17], 0, "Adobe transform 0: no color transform");
        assert!(!jpeg.windows(4).any(|w| w == b"JFIF"));
        let sof = jpeg
            .windows(2)
            .position(|w| w == [0xFF, 0xC0])
            .expect("baseline SOF0");
        assert_eq!(jpeg[sof + 9], 3);
        let ids = [sof + 10, sof + 13, sof + 16].map(|at| jpeg[at]);
        assert_eq!(&ids, b"RGB");
    }
}
