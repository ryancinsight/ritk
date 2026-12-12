//! Codec PlanarConfiguration tests for the RGB multi-frame loader (#1374).
//!
//! Each codestream is encoded once and written under PlanarConfiguration 0
//! and 1; the header must not change the decoded samples. PlanarConfiguration
//! is not meaningful for these codecs (PS3.3 C.7.6.3.1.3), so the planar=1
//! cases test tolerant decode only, not the conformance of such headers.

use super::tests::{multiframe_dataset, write_multiframe_object};
use super::*;
use crate::format::dicom::color_codec_fixture::{
    j2k_lossless_rgb, j2k_rgb_samples, jpeg_baseline_rgb, jpeg_rgb_samples, J2K_DIMENSIONS,
    JPEG_2000_LOSSLESS, JPEG_BASELINE, JPEG_DIMENSIONS, JPEG_TOLERANCE,
};
use ritk_dicom::dataset::{DataElement, PixelFragments, PrimitiveValue, SmallVec, VR};

/// Build one fragment per frame; retain the tempdir during path/byte checks.
fn write_codec(
    transfer_syntax: &str,
    dimensions: [u16; 2],
    fragments: &[Vec<u8>; 2],
    planar: u16,
    bits_stored: u16,
) -> (tempfile::TempDir, std::path::PathBuf) {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join(format!("codec_planar_{planar}.dcm"));
    let mut obj = multiframe_dataset(3, "RGB", Some(planar), dimensions);
    let bits_allocated = if bits_stored > 8 { 16 } else { 8 };
    for (element, value) in [
        (0x0100, bits_allocated),
        (0x0101, bits_stored),
        (0x0102, bits_stored - 1),
    ] {
        obj.put(DataElement::new(
            DicomTag::new(0x0028, element),
            VR::US,
            PrimitiveValue::from(value),
        ));
    }
    let fragments: SmallVec<[Vec<u8>; 2]> = SmallVec::from_vec(fragments.to_vec());
    obj.put(DataElement::new(
        DicomTag::new(0x7FE0, 0x0010),
        VR::OB,
        PixelFragments::from_fragments(fragments),
    ));
    write_multiframe_object(obj, &path, transfer_syntax);
    (dir, path)
}

fn load_codec(
    transfer_syntax: &str,
    dimensions: [u16; 2],
    fragments: &[Vec<u8>; 2],
    planar: u16,
) -> Vec<f32> {
    let (_dir, path) = write_codec(transfer_syntax, dimensions, fragments, planar, 8);
    let volume = load_color_multiframe_flat(&path).unwrap_or_else(|error| {
        panic!("{transfer_syntax} PlanarConfiguration={planar}: {error:#}")
    });
    let [rows, cols] = dimensions.map(usize::from);
    assert_eq!(volume.shape, [2, rows, cols, RGB_CHANNELS]);
    let bytes = std::fs::read(&path).expect("read existing Part 10 fixture");
    let borrowed = load_color_multiframe_flat_from_bytes("rgb.dcm", &bytes)
        .expect("borrowed source decodes the same frames");
    assert_eq!(borrowed.shape, volume.shape);
    assert_eq!(borrowed.data, volume.data);
    volume.data
}

/// Explicit-RGB JPEG baseline frames decode to interleaved samples under
/// either header (tolerant decode); both loads equal the RGB input up to the
/// DCT rounding error.
#[test]
fn jpeg_baseline_multiframe_tolerates_planar_configuration_header() {
    let images = [jpeg_rgb_samples(0), jpeg_rgb_samples(1)];
    let fragments = images.each_ref().map(|image| jpeg_baseline_rgb(image));

    let interleaved = load_codec(JPEG_BASELINE, JPEG_DIMENSIONS, &fragments, 0);
    let planar = load_codec(JPEG_BASELINE, JPEG_DIMENSIONS, &fragments, 1);

    assert_eq!(planar, interleaved);
    let expected: Vec<f32> = images.concat().into_iter().map(f32::from).collect();
    assert_eq!(interleaved.len(), expected.len());
    for (index, (&actual, &original)) in interleaved.iter().zip(&expected).enumerate() {
        assert!(
            (actual - original).abs() <= JPEG_TOLERANCE,
            "sample {index}: decoded {actual}, encoded {original}"
        );
    }
}

/// Reversible JPEG 2000 frames decode to the exact interleaved samples
/// under either header (tolerant decode).
#[test]
fn jpeg_2000_lossless_multiframe_tolerates_planar_configuration_header() {
    let fragment = j2k_lossless_rgb();
    let fragments = [fragment.clone(), fragment];

    let interleaved = load_codec(JPEG_2000_LOSSLESS, J2K_DIMENSIONS, &fragments, 0);
    let planar = load_codec(JPEG_2000_LOSSLESS, J2K_DIMENSIONS, &fragments, 1);

    let frame: Vec<f32> = j2k_rgb_samples().into_iter().map(f32::from).collect();
    assert_eq!(&interleaved[..6], &[0.0, 57.0, 114.0, 12.0, 70.0, 128.0]);
    assert_eq!(interleaved, [frame.as_slice(), frame.as_slice()].concat());
    assert_eq!(planar, interleaved);
}

#[test]
fn jpeg_ls_lossless_multiframe_preserves_channels() {
    use crate::format::dicom::color_codec_fixture::{
        jls_lossless_rgb_frames, jls_rgb_samples, JLS_DIMENSIONS, JPEG_LS_LOSSLESS,
    };
    let expected = [jls_rgb_samples(0), jls_rgb_samples(23)].concat();
    let fragments = jls_lossless_rgb_frames();
    assert_eq!(
        load_codec(JPEG_LS_LOSSLESS, JLS_DIMENSIONS, &fragments, 0),
        expected
    );
}

#[test]
fn jpeg_ls_near_lossless_multiframe_preserves_reference_and_admits_near_zero() {
    use crate::format::dicom::color_codec_fixture::{
        jls_lossless_rgb_frames, jls_near_lossless_rgb, jls_rgb_samples, JLS_DIMENSIONS,
    };
    let (near, reference) = jls_near_lossless_rgb();
    let [lossless, _] = jls_lossless_rgb_frames();
    assert_eq!(
        load_codec(
            "1.2.840.10008.1.2.4.81",
            JLS_DIMENSIONS,
            &[near, lossless],
            0
        ),
        [reference, jls_rgb_samples(0)].concat()
    );
}

#[test]
fn jpeg_ls_12bit_part10_requires_near_lossless_syntax() {
    use crate::format::dicom::color_codec_fixture::{JLS_DIMENSIONS, JPEG_LS_LOSSLESS};
    let mut frame =
        include_bytes!("../../../tests/fixtures/jpeg_ls/rgb12-near2-mode2.jls").to_vec();
    if frame.len() % 2 == 1 {
        frame.push(0);
    }
    let expected: Vec<f32> =
        include_bytes!("../../../tests/fixtures/jpeg_ls/rgb12-near2-mode2.rgb16le")
            .chunks_exact(2)
            .map(|p| f32::from(u16::from_le_bytes([p[0], p[1]])))
            .collect();
    assert!(expected.iter().any(|&sample| sample > 255.0));
    let fragments = [frame.clone(), frame];
    // This fixture isolates the Part 10 transfer-syntax and pixel module boundary;
    // it is not a conformance test for the enclosing Secondary Capture IOD.
    let (_valid_dir, valid) =
        write_codec("1.2.840.10008.1.2.4.81", JLS_DIMENSIONS, &fragments, 0, 12);
    let expected = [expected.as_slice(), expected.as_slice()].concat();
    let image = load_color_multiframe_flat(&valid).expect("12-bit RGB .81 accepted");
    assert_eq!(image.data, expected);
    let bytes = std::fs::read(&valid).expect("read valid Part 10 file");
    let borrowed =
        load_color_multiframe_flat_from_bytes("valid.dcm", &bytes).expect("borrowed .81 accepted");
    assert_eq!(borrowed.shape, image.shape);
    assert_eq!(borrowed.data, expected);

    let (_invalid_dir, invalid) = write_codec(JPEG_LS_LOSSLESS, JLS_DIMENSIONS, &fragments, 0, 12);
    let bytes = std::fs::read(&invalid).expect("read mislabeled Part 10 file");
    for result in [
        load_color_multiframe_flat(&invalid),
        load_color_multiframe_flat_from_bytes("mislabeled.dcm", &bytes),
    ] {
        let Err(error) = result else {
            panic!("12-bit RGB NEAR=2 cannot use .80");
        };
        assert!(
            format!("{error:#}").contains("requires NEAR=0"),
            "{error:#}"
        );
    }
}
