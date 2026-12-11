//! Codec PlanarConfiguration tests for the RGB multi-frame loader (#1374).
//!
//! Each codestream is encoded once and written under PlanarConfiguration 0
//! and 1; the header must not change the decoded samples.

use super::tests::{multiframe_dataset, write_multiframe_object};
use super::*;
use crate::format::dicom::color_codec_fixture::{
    j2k_lossless_rgb, j2k_rgb_samples, jpeg_baseline_rgb, jpeg_rgb_samples, J2K_DIMENSIONS,
    JPEG_2000_LOSSLESS, JPEG_BASELINE, JPEG_DIMENSIONS, JPEG_TOLERANCE,
};
use ritk_dicom::dataset::{DataElement, PixelFragments, SmallVec, VR};

/// Write a two-frame object, one fragment per frame, declaring `planar`,
/// then load it.
fn load_codec(
    transfer_syntax: &str,
    dimensions: [u16; 2],
    fragments: &[Vec<u8>; 2],
    planar: u16,
) -> Vec<f32> {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join(format!("codec_planar_{planar}.dcm"));
    let mut obj = multiframe_dataset(3, "RGB", Some(planar), dimensions);
    let fragments: SmallVec<[Vec<u8>; 2]> = SmallVec::from_vec(fragments.to_vec());
    obj.put(DataElement::new(
        DicomTag::new(0x7FE0, 0x0010),
        VR::OB,
        PixelFragments::from_fragments(fragments),
    ));
    write_multiframe_object(obj, &path, transfer_syntax);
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

/// JPEG baseline frames decode to interleaved samples whatever the header
/// declares; both loads equal the encoded frames up to the DCT error.
#[test]
fn jpeg_baseline_multiframe_ignores_planar_configuration() {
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
/// whatever the header declares.
#[test]
fn jpeg_2000_lossless_multiframe_ignores_planar_configuration() {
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
