//! 16-bit native PlanarConfiguration tests for the RGB series loader (#1373).

use super::tests::{rgb_slice_dataset, write_part10};
use super::*;
use ritk_dicom::dataset::{DataElement, PrimitiveValue, VR};

const EXPLICIT_LE: &str = "1.2.840.10008.1.2.1";
/// Rows x columns of every test slice: six pixels, so a wrong plane stride
/// cannot coincide with the right one.
const DIMENSIONS: [u16; 2] = [2, 3];
const PIXELS: usize = 6;
const SLICES: u16 = 2;

/// Sample `c` of pixel `p` in slice `s` for `bits_stored` stored bits:
/// `(3s + c + 10) << (bits_stored - 4) | (17p + c)`.
///
/// The high byte and the low byte differ, every sample differs, and the top
/// stored bit is set, so a wrong plane index, a byte swap, a truncation to
/// 8 bits or a signed reading all change the value.
fn sample(slice: u16, pixel: u16, channel: u16, bits_stored: u16) -> u16 {
    ((3 * slice + channel + 10) << (bits_stored - 4)) | (17 * pixel + channel)
}

/// Interleaved RGB for slice `slice`: `R1 G1 B1 R2 G2 B2 …`.
fn interleaved(slice: u16, bits_stored: u16) -> Vec<u16> {
    (0..PIXELS as u16)
        .flat_map(|p| (0..3).map(move |c| sample(slice, p, c, bits_stored)))
        .collect()
}

/// Color-by-plane RGB for slice `slice`: every R, then every G, then every B.
fn color_by_plane(slice: u16, bits_stored: u16) -> Vec<u16> {
    (0..3)
        .flat_map(|c| (0..PIXELS as u16).map(move |p| sample(slice, p, c, bits_stored)))
        .collect()
}

fn expected_volume(bits_stored: u16) -> Vec<f32> {
    (0..SLICES)
        .flat_map(|slice| interleaved(slice, bits_stored))
        .map(f32::from)
        .collect()
}

/// Write a two-slice 16-bit native series whose Pixel Data follows `planar`.
fn write_wide_series(dir: &Path, planar: u16, bits_stored: u16) {
    for slice in 0..SLICES {
        let samples = if planar == 1 {
            color_by_plane(slice, bits_stored)
        } else {
            interleaved(slice, bits_stored)
        };
        let bytes: Vec<u8> = samples.into_iter().flat_map(u16::to_le_bytes).collect();
        let uid = format!("2.25.85{planar}{bits_stored}0{slice}");
        let mut obj = rgb_slice_dataset(
            &uid,
            slice + 1,
            f64::from(slice) * 2.0,
            DIMENSIONS,
            Some(planar),
        );
        for (element, value) in [
            (0x0100, 16),
            (0x0101, bits_stored),
            (0x0102, bits_stored - 1),
        ] {
            obj.put(DataElement::new(
                DicomTag::new(0x0028, element),
                VR::US,
                PrimitiveValue::from(value),
            ));
        }
        obj.put(DataElement::new(
            DicomTag::new(0x7FE0, 0x0010),
            VR::OW,
            PrimitiveValue::from(bytes),
        ));
        write_part10(obj, &dir.join(format!("{slice}.dcm")), &uid, EXPLICIT_LE);
    }
}

fn load_wide_series(planar: u16, bits_stored: u16) -> (Vec<f32>, [usize; 4]) {
    let dir = tempfile::tempdir().expect("tempdir");
    write_wide_series(dir.path(), planar, bits_stored);
    let (samples, shape, _) =
        load_color_volume_flat_from_path(dir.path()).unwrap_or_else(|error| {
            panic!("BitsStored={bits_stored} PlanarConfiguration={planar} load: {error:#}")
        });
    (samples, shape)
}

/// Native 16-bit color-by-plane slices (BitsStored 16 and 12) load to the
/// exact interleaved samples of the PlanarConfiguration=0 encoding.
#[test]
fn native_wide_color_by_plane_series_matches_interleaved_series() {
    for bits_stored in [16, 12] {
        let (interleaved_samples, interleaved_shape) = load_wide_series(0, bits_stored);
        let (planar_samples, planar_shape) = load_wide_series(1, bits_stored);

        assert_eq!(interleaved_shape, [2, 2, 3, RGB_CHANNELS], "{bits_stored}");
        assert_eq!(planar_shape, interleaved_shape, "{bits_stored}");
        assert_eq!(
            interleaved_samples,
            expected_volume(bits_stored),
            "{bits_stored}"
        );
        assert_eq!(planar_samples, interleaved_samples, "{bits_stored}");
    }
}

/// Pin the formula to literal values: the first two pixels of slice 0 and
/// the last pixel of slice 1, for both stored precisions.
#[test]
fn native_wide_color_by_plane_series_yields_literal_samples() {
    let (sixteen, _) = load_wide_series(1, 16);
    assert_eq!(
        &sixteen[..6],
        &[40960.0, 45057.0, 49154.0, 40977.0, 45074.0, 49171.0]
    );
    assert_eq!(&sixteen[33..], &[53333.0, 57430.0, 61527.0]);

    let (twelve, _) = load_wide_series(1, 12);
    assert_eq!(
        &twelve[..6],
        &[2560.0, 2817.0, 3074.0, 2577.0, 2834.0, 3091.0]
    );
    assert_eq!(&twelve[33..], &[3413.0, 3670.0, 3927.0]);
}

fn write_precision_pair(dir: &Path, first: u16, second: u16) {
    for (plane, bits_stored) in [(0_u16, first), (1, second)] {
        let max = (1_u16 << bits_stored) - 1;
        let pixel = [max, max.div_ceil(2), 0];
        let uid = format!("2.25.8610{plane}");
        let mut obj = rgb_slice_dataset(&uid, plane + 1, f64::from(plane), [1, 2], Some(0));
        for (element, value) in [
            (0x0100, 16),
            (0x0101, bits_stored),
            (0x0102, bits_stored - 1),
        ] {
            obj.put(DataElement::new(
                DicomTag::new(0x0028, element),
                VR::US,
                PrimitiveValue::from(value),
            ));
        }
        let bytes: Vec<u8> = pixel
            .repeat(2)
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect();
        obj.put(DataElement::new(
            DicomTag::new(0x7FE0, 0x0010),
            VR::OW,
            PrimitiveValue::from(bytes),
        ));
        write_part10(obj, &dir.join(format!("{plane}.dcm")), &uid, EXPLICIT_LE);
    }
}

fn trace_precision() -> tracing::subscriber::DefaultGuard {
    tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .with_test_writer()
            .finish(),
    )
}

#[test]
fn classic_rgb_refuses_mixed_bits_stored_instead_of_darkening_later_slices() {
    let _trace = trace_precision();
    for (first, second) in [(12_u16, 8_u16), (8, 12), (12, 12), (8, 8)] {
        tracing::info_span!("stored_precision", first, second).in_scope(|| {
            let (dir, mut metadata) = tracing::info_span!("arrange").in_scope(|| {
                let dir = tempfile::tempdir().expect("tempdir");
                write_precision_pair(dir.path(), first, second);
                let mut metadata = reader::scan::scan_dicom_directory(dir.path())
                    .expect("inspect fixture")
                    .metadata;
                // Scanning may retain Part-10 bytes. Force the actual filesystem decode.
                for slice in &mut metadata.slices {
                    slice.part10_bytes = None;
                }
                (dir, metadata)
            });
            let disk = tracing::info_span!("act", dispatch = "filesystem")
                .in_scope(|| decode_color_series(&metadata));
            let bytes = tracing::info_span!("act", dispatch = "cached_part10").in_scope(|| {
                for slice in &mut metadata.slices {
                    slice.part10_bytes = Some(std::fs::read(&slice.path).expect("read fixture"));
                    // Leave no readable fallback for the cached-byte decode.
                    slice.path = dir.path().join("no-disk-fallback.dcm");
                }
                decode_color_series(&metadata)
            });
            tracing::info_span!("assert").in_scope(|| {
                if first == second {
                    let (full, half) = if first == 12 {
                        (4095.0, 2048.0)
                    } else {
                        (255.0, 128.0)
                    };
                    for result in [disk, bytes] {
                        let (samples, shape) = result.expect("homogeneous precision must decode");
                        assert_eq!(shape, [2, 1, 2, RGB_CHANNELS]);
                        assert_eq!(samples, [full, half, 0.0].repeat(4));
                    }
                } else {
                    let expected = format!(
                        "declares BitsStored={second}, the series declares BitsStored={first}"
                    );
                    for result in [disk, bytes] {
                        let error =
                            result.expect_err("mixed precision must not share a display scale");
                        let detail = format!("{error:#}");
                        assert!(detail.contains(&expected), "{detail}");
                    }
                }
            });
        });
    }
}

#[test]
fn precision_comes_from_the_decoded_instance_even_after_a_valid_scan() {
    let _trace = trace_precision();
    for repeated in [false, true] {
        let arrange = tracing::info_span!("arrange", repeated).entered();
        let dir = tempfile::tempdir().expect("tempdir");
        write_precision_pair(dir.path(), 12, 12);
        let mut metadata = reader::scan::scan_dicom_directory(dir.path())
            .expect("valid scan")
            .metadata;
        let path = metadata.slices[1].path.clone();
        let mut object = DicomFile::open(&path).expect("second instance");
        let tag = DicomTag::new(0x0028, 0x0101);
        object.remove_element(tag).expect("original precision");
        if repeated {
            object.put(DataElement::new(
                tag,
                VR::US,
                PrimitiveValue::U16([12_u16, 8][..].into()),
            ));
        }
        object.write_to_file(&path).expect("changed source");
        metadata.slices[1].part10_bytes = None;
        drop(arrange);
        let disk = tracing::info_span!("act", dispatch = "file")
            .in_scope(|| decode_color_series(&metadata));
        metadata.slices[1].part10_bytes = Some(std::fs::read(&path).expect("changed bytes"));
        std::fs::remove_file(path).expect("exclude disk fallback");
        let cached = tracing::info_span!("act", dispatch = "bytes")
            .in_scope(|| decode_color_series(&metadata));
        let _assert = tracing::info_span!("assert").entered();
        for result in [disk, cached] {
            let error = result.expect_err("scan metadata cannot conceal malformed precision");
            let detail = format!("{error:#}");
            let reason = if repeated {
                "cardinality=2"
            } else {
                "missing required BitsStored"
            };
            assert!(
                detail.contains(reason) && detail.contains("0028,0101"),
                "{detail}"
            );
        }
    }
}
