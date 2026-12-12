//! Codec PlanarConfiguration tests for the RGB series loader (#1374).
//!
//! Each codestream is encoded once and written under PlanarConfiguration 0
//! and 1; the header must not change the decoded samples. PlanarConfiguration
//! is not meaningful for these codecs (PS3.3 C.7.6.3.1.3), so the planar=1
//! cases test tolerant decode only, not the conformance of such headers.

use super::tests::{rgb_slice_dataset, write_part10};
use super::*;
use crate::format::dicom::color_codec_fixture::{
    j2k_lossless_rgb, j2k_rgb_samples, jpeg_baseline_rgb, jpeg_rgb_samples, J2K_DIMENSIONS,
    JPEG_2000_LOSSLESS, JPEG_BASELINE, JPEG_DIMENSIONS, JPEG_TOLERANCE,
};
use ritk_dicom::dataset::{DataElement, PixelFragments, SmallVec, VR};

/// One encoded RGB series: a fragment per slice under one transfer syntax.
struct CodecSeries<'a> {
    transfer_syntax: &'a str,
    dimensions: [u16; 2],
    fragments: &'a [Vec<u8>],
}

impl CodecSeries<'_> {
    /// Write every slice declaring `planar`, then load the series.
    fn load(&self, planar: u16) -> Vec<f32> {
        let dir = tempfile::tempdir().expect("tempdir");
        for (slice, fragment) in (0_u16..).zip(self.fragments) {
            let uid = format!("2.25.95{planar}0{slice}");
            let mut obj = rgb_slice_dataset(
                &uid,
                slice + 1,
                f64::from(slice) * 2.0,
                self.dimensions,
                Some(planar),
            );
            let fragments: SmallVec<[Vec<u8>; 2]> = SmallVec::from_vec(vec![fragment.clone()]);
            obj.put(DataElement::new(
                DicomTag::new(0x7FE0, 0x0010),
                VR::OB,
                PixelFragments::from_fragments(fragments),
            ));
            let path = dir.path().join(format!("{slice}.dcm"));
            write_part10(obj, &path, &uid, self.transfer_syntax);
        }
        let (samples, shape, _) =
            load_color_volume_flat_from_path(dir.path()).unwrap_or_else(|error| {
                panic!(
                    "{} PlanarConfiguration={planar} load: {error:#}",
                    self.transfer_syntax
                )
            });
        let [rows, cols] = self.dimensions.map(usize::from);
        assert_eq!(shape, [self.fragments.len(), rows, cols, RGB_CHANNELS]);
        samples
    }
}

/// Explicit-RGB JPEG baseline decodes to interleaved samples under either
/// header (tolerant decode); both loads equal the RGB input up to the DCT
/// rounding error.
#[test]
fn jpeg_baseline_series_tolerates_planar_configuration_header() {
    let images = [jpeg_rgb_samples(0), jpeg_rgb_samples(1)];
    let fragments = images.each_ref().map(|image| jpeg_baseline_rgb(image));
    let series = CodecSeries {
        transfer_syntax: JPEG_BASELINE,
        dimensions: JPEG_DIMENSIONS,
        fragments: &fragments,
    };

    let interleaved = series.load(0);
    let planar = series.load(1);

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

/// Reversible JPEG 2000 decodes to the exact interleaved samples under
/// either header (tolerant decode).
#[test]
fn jpeg_2000_lossless_series_tolerates_planar_configuration_header() {
    let fragment = j2k_lossless_rgb();
    let fragments = [fragment.clone(), fragment];
    let series = CodecSeries {
        transfer_syntax: JPEG_2000_LOSSLESS,
        dimensions: J2K_DIMENSIONS,
        fragments: &fragments,
    };

    let interleaved = series.load(0);
    let planar = series.load(1);

    let slice: Vec<f32> = j2k_rgb_samples().into_iter().map(f32::from).collect();
    assert_eq!(&interleaved[..6], &[0.0, 57.0, 114.0, 12.0, 70.0, 128.0]);
    assert_eq!(interleaved, [slice.as_slice(), slice.as_slice()].concat());
    assert_eq!(planar, interleaved);
}

#[test]
fn jpeg_ls_lossless_series_preserves_channel_and_slice_order() {
    use crate::format::dicom::color_codec_fixture::{
        jls_lossless_rgb_frames, jls_rgb_samples, JLS_DIMENSIONS, JPEG_LS_LOSSLESS,
    };
    let fragments = jls_lossless_rgb_frames();
    let series = CodecSeries {
        transfer_syntax: JPEG_LS_LOSSLESS,
        dimensions: JLS_DIMENSIONS,
        fragments: &fragments,
    };
    let expected = [jls_rgb_samples(0), jls_rgb_samples(23)].concat();
    assert_eq!(series.load(0), expected);
}
