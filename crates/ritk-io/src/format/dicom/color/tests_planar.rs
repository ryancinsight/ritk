//! PlanarConfiguration tests for the RGB series loader (#1310).

use super::tests::{rgb_slice_dataset, write_part10};
use super::*;
use crate::format::dicom::rle_fixture::build_rle_fragment_from_planes;
use ritk_dicom::dataset::{DataElement, PixelFragments, PrimitiveValue, SmallVec, VR};

const EXPLICIT_LE: &str = "1.2.840.10008.1.2.1";
const RLE_LOSSLESS: &str = "1.2.840.10008.1.2.5";
/// Rows x columns of every test slice: six pixels, so a wrong plane stride
/// cannot coincide with the right one.
const DIMENSIONS: [u16; 2] = [2, 3];
const PIXELS: usize = 6;

/// Interleaved 8-bit RGB for slice `slice`: pixel `p` is
/// `[base + 10p + 1, base + 10p + 2, base + 10p + 3]` with `base = 100 * slice`.
fn interleaved(slice: u8) -> Vec<u8> {
    (0..PIXELS as u8)
        .flat_map(|p| (1..=3).map(move |c| 100 * slice + 10 * p + c))
        .collect()
}

/// The R, G and B planes of interleaved samples.
fn planes(samples: &[u8]) -> [Vec<u8>; 3] {
    [0, 1, 2].map(|c| samples.iter().skip(c).step_by(3).copied().collect())
}

fn expected_volume() -> Vec<f32> {
    (0..2).flat_map(interleaved).map(f32::from).collect()
}

/// Write a two-slice native series whose Pixel Data follows `planar`.
fn write_native_series(dir: &Path, planar: u16) {
    for slice in 0..2_u8 {
        let samples = interleaved(slice);
        let pixel_data = if planar == 1 {
            planes(&samples).concat()
        } else {
            samples
        };
        let uid = format!("2.25.8{planar}0{slice}");
        let mut obj = rgb_slice_dataset(
            &uid,
            u16::from(slice) + 1,
            f64::from(slice) * 2.0,
            DIMENSIONS,
            Some(planar),
        );
        obj.put(DataElement::new(
            DicomTag::new(0x7FE0, 0x0010),
            VR::OB,
            PrimitiveValue::from(pixel_data),
        ));
        write_part10(obj, &dir.join(format!("{slice}.dcm")), &uid, EXPLICIT_LE);
    }
}

/// Write a two-slice RLE Lossless series: one R, G, B segment per slice.
/// The payload is identical whatever `planar` declares.
fn write_rle_series(dir: &Path, planar: u16) {
    for slice in 0..2_u8 {
        let [red, green, blue] = planes(&interleaved(slice));
        let fragment =
            build_rle_fragment_from_planes(&[&red, &green, &blue], usize::from(DIMENSIONS[1]));
        let fragments: SmallVec<[Vec<u8>; 2]> = SmallVec::from_vec(vec![fragment]);
        let uid = format!("2.25.9{planar}0{slice}");
        let mut obj = rgb_slice_dataset(
            &uid,
            u16::from(slice) + 1,
            f64::from(slice) * 2.0,
            DIMENSIONS,
            Some(planar),
        );
        obj.put(DataElement::new(
            DicomTag::new(0x7FE0, 0x0010),
            VR::OB,
            PixelFragments::from_fragments(fragments),
        ));
        write_part10(obj, &dir.join(format!("{slice}.dcm")), &uid, RLE_LOSSLESS);
    }
}

fn load_series(write: fn(&Path, u16), planar: u16) -> (Vec<f32>, [usize; 4]) {
    let dir = tempfile::tempdir().expect("tempdir");
    write(dir.path(), planar);
    let (samples, shape, _) = load_color_volume_flat_from_path(dir.path())
        .unwrap_or_else(|error| panic!("PlanarConfiguration={planar} load: {error:#}"));
    (samples, shape)
}

/// Native color-by-plane slices load to exactly the interleaved samples of
/// the PlanarConfiguration=0 encoding of the same image.
#[test]
fn native_color_by_plane_series_matches_interleaved_series() {
    let (interleaved_samples, interleaved_shape) = load_series(write_native_series, 0);
    let (planar_samples, planar_shape) = load_series(write_native_series, 1);

    assert_eq!(interleaved_shape, [2, 2, 3, RGB_CHANNELS]);
    assert_eq!(planar_shape, interleaved_shape);
    assert_eq!(interleaved_samples, expected_volume());
    assert_eq!(planar_samples, interleaved_samples);
}

/// RLE segments decode to interleaved samples, so the header value does not
/// change the result (PS3.5 Table 8.2.2-1 permits either value).
#[test]
fn rle_series_ignores_planar_configuration() {
    let (planar_samples, planar_shape) = load_series(write_rle_series, 1);
    let (interleaved_samples, interleaved_shape) = load_series(write_rle_series, 0);

    assert_eq!(planar_shape, [2, 2, 3, RGB_CHANNELS]);
    assert_eq!(interleaved_shape, planar_shape);
    assert_eq!(planar_samples, expected_volume());
    assert_eq!(interleaved_samples, planar_samples);
}

/// PlanarConfiguration enumerates 0 and 1 only.
#[test]
fn native_series_rejects_planar_configuration_two() {
    let dir = tempfile::tempdir().expect("tempdir");
    let uid = "2.25.8201";
    let mut obj = rgb_slice_dataset(uid, 1, 0.0, DIMENSIONS, Some(2));
    obj.put(DataElement::new(
        DicomTag::new(0x7FE0, 0x0010),
        VR::OB,
        PrimitiveValue::from(interleaved(0)),
    ));
    write_part10(obj, &dir.path().join("0.dcm"), uid, EXPLICIT_LE);

    let error = load_color_volume_flat_from_path(dir.path())
        .expect_err("PlanarConfiguration=2 must be rejected");
    let message = format!("{error:#}");
    assert!(
        message.contains("must be 0 (interleaved) or 1 (color-by-plane); declares 2"),
        "expected PlanarConfiguration rejection, got {message}"
    );
}

const ENCAPSULATED_UNCOMPRESSED: &str = "1.2.840.10008.1.2.1.98";

/// Write a two-slice Encapsulated Uncompressed (.1.98) series: each slice's
/// native bytes, laid out as `planar` declares, in one fragment.
fn write_encapsulated_series(dir: &Path, planar: u16) {
    for slice in 0..2_u8 {
        let samples = interleaved(slice);
        let frame = if planar == 1 {
            planes(&samples).concat()
        } else {
            samples
        };
        let uid = format!("2.25.84{planar}0{slice}");
        let mut obj = rgb_slice_dataset(
            &uid,
            u16::from(slice) + 1,
            f64::from(slice) * 2.0,
            DIMENSIONS,
            Some(planar),
        );
        let fragments: SmallVec<[Vec<u8>; 2]> = SmallVec::from_vec(vec![frame]);
        obj.put(DataElement::new(
            DicomTag::new(0x7FE0, 0x0010),
            VR::OB,
            PixelFragments::from_fragments(fragments),
        ));
        let path = dir.join(format!("{slice}.dcm"));
        write_part10(obj, &path, &uid, ENCAPSULATED_UNCOMPRESSED);
    }
}

/// .1.98 fragments hold native frames, so PlanarConfiguration=1 describes
/// their layout exactly as it does for native Pixel Data.
#[test]
fn encapsulated_uncompressed_color_by_plane_series_matches_interleaved_series() {
    let (interleaved_samples, shape) = load_series(write_encapsulated_series, 0);
    let (planar_samples, planar_shape) = load_series(write_encapsulated_series, 1);

    assert_eq!(shape, [2, 2, 3, RGB_CHANNELS]);
    assert_eq!(planar_shape, shape);
    assert_eq!(interleaved_samples, expected_volume());
    assert_eq!(planar_samples, interleaved_samples);
}

/// A present PlanarConfiguration that is not one US value (wrong VR, empty,
/// or multivalued) is refused instead of defaulting to interleaved.
#[test]
fn native_series_rejects_malformed_planar_configuration() {
    let malformed = [
        (VR::LO, PrimitiveValue::from("1")),
        (VR::US, PrimitiveValue::Empty),
        (VR::US, PrimitiveValue::U16([1_u16, 0][..].into())),
    ];
    for (vr, value) in malformed {
        let dir = tempfile::tempdir().expect("tempdir");
        let uid = "2.25.8301";
        let mut obj = rgb_slice_dataset(uid, 1, 0.0, DIMENSIONS, None);
        let tag = DicomTag::new(0x0028, 0x0006);
        obj.put(DataElement::new(tag, vr, value.clone()));
        obj.put(DataElement::new(
            DicomTag::new(0x7FE0, 0x0010),
            VR::OB,
            PrimitiveValue::from(planes(&interleaved(0)).concat()),
        ));
        write_part10(obj, &dir.path().join("0.dcm"), uid, EXPLICIT_LE);

        let error = load_color_volume_flat_from_path(dir.path())
            .expect_err("malformed PlanarConfiguration must be rejected");
        let message = format!("{error:#}");
        assert!(
            message.contains("PlanarConfiguration (0028,0006) must hold one US value"),
            "{vr} {value:?}: {message}"
        );
    }
}
