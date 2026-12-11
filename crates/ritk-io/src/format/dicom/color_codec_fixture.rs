//! Test-only RGB codestreams for the codec PlanarConfiguration tests (#1374).
//!
//! Codec streams decode to interleaved samples whatever PlanarConfiguration
//! declares, so each fixture is encoded once and written under both header
//! values. JPEG baseline comes from the `image` crate's encoder; JPEG 2000
//! lossless comes from OpenJPEG, and JPEG-LS from CharLS.

/// JPEG Baseline (Process 1) transfer syntax.
pub(crate) const JPEG_BASELINE: &str = "1.2.840.10008.1.2.4.50";
/// JPEG 2000 Image Compression (Lossless Only) transfer syntax.
pub(crate) const JPEG_2000_LOSSLESS: &str = "1.2.840.10008.1.2.4.90";

/// Rows x columns of the JPEG frames: one 4:2:2 MCU row, two MCUs wide.
pub(crate) const JPEG_DIMENSIONS: [u16; 2] = [8, 16];
/// Largest per-sample difference accepted between the JPEG input and its
/// decoded samples at quality 100.
pub(crate) const JPEG_TOLERANCE: f32 = 4.0;

/// Rows x columns of the JPEG 2000 fixture.
pub(crate) const J2K_DIMENSIONS: [u16; 2] = [33, 35];

/// Interleaved 8-bit RGB for JPEG frame `frame`.
///
/// Red is `20 + 4x + 4y + 10f`, green is red + 60 and blue is red + 120. The
/// three channels differ while their differences stay constant, so the 4:2:2
/// chroma subsampling loses nothing and the quality-100 DCT error stays
/// within [`JPEG_TOLERANCE`].
pub(crate) fn jpeg_rgb_samples(frame: u8) -> Vec<u8> {
    let [rows, cols] = JPEG_DIMENSIONS;
    (0..rows)
        .flat_map(|y| (0..cols).map(move |x| 20 + 4 * x + 4 * y + 10 * u16::from(frame)))
        .flat_map(|red| [red, red + 60, red + 120])
        .map(|value| u8::try_from(value).expect("JPEG sample fits u8"))
        .collect()
}

/// Encode interleaved RGB samples of [`JPEG_DIMENSIONS`] as one baseline
/// JPEG fragment, padded to even length (PS3.5 A.4).
pub(crate) fn jpeg_baseline_rgb(samples: &[u8]) -> Vec<u8> {
    let [rows, cols] = JPEG_DIMENSIONS.map(u32::from);
    let mut fragment = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut fragment, 100)
        .encode(samples, cols, rows, image::ExtendedColorType::Rgb8)
        .expect("RGB JPEG encode");
    pad_even(fragment)
}

/// The three-component, transform-free, reversible JPEG 2000 codestream
/// documented in `ritk-codecs/tests/fixtures/jpeg2000/profiles/README.md`,
/// padded to even length.
pub(crate) fn j2k_lossless_rgb() -> Vec<u8> {
    pad_even(
        include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../ritk-codecs/tests/fixtures/jpeg2000/profiles/classic-color-rgb.j2c"
        ))
        .to_vec(),
    )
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
