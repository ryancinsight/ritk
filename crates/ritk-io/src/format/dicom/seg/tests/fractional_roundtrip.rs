#![expect(clippy::unwrap_used, reason = "ratchet RITK-UNWRAP-1")]
//! FRACTIONAL coding follows PS3.3 C.8.20.2 in both directions (#1472).
//!
//! A stored value `v` means the fraction `v / MaximumFractionalValue`, with
//! Segmentation Fractional Type (0062,0010) and Maximum Fractional Value
//! (0062,000E) required for FRACTIONAL. Inside means fraction ≥ 0.5.
use super::super::{
    dicom_seg_to_label_map, label_map_to_dicom_seg, read_dicom_seg, write_dicom_seg,
    FractionalCoding, FractionalType, SegEncoding,
};
use super::fixtures::{build_seg_obj, make_per_frame_item, make_segment_item, write_seg_file};
use ritk_annotation::{LabelId, LabelImage, LabelTable, RgbaBytes};
use ritk_dicom::dataset::{Dataset, DicomFile, DicomTag, VR};

const IDENTITY: [f64; 9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];

/// Label map → FRACTIONAL file → label map, for both fractional types and for
/// the customary maximum 255 and a non-customary maximum 100.
#[test]
fn fractional_save_and_load_round_trips_coding_and_labels() {
    let mut table = LabelTable::new();
    for id in [1, 3] {
        table
            .add_label(
                LabelId(id),
                format!("L{id}"),
                RgbaBytes::new(0, 0, 255, 255),
            )
            .unwrap();
    }
    let original = LabelImage::from_data([2, 1, 3], vec![1, 0, 3, 3, 1, 0], table).unwrap();
    for kind in [FractionalType::Probability, FractionalType::Occupancy] {
        for maximum in [255u8, 100] {
            let coding = FractionalCoding::new(kind, maximum).unwrap();
            let seg = label_map_to_dicom_seg(
                &original,
                [0.0; 3],
                [1.0; 3],
                IDENTITY,
                SegEncoding::Fractional(coding),
            )
            .unwrap();
            let tmp = tempfile::tempdir().unwrap();
            let path = tmp.path().join("fractional.dcm");
            write_dicom_seg(&path, &seg).unwrap();

            let file = DicomFile::open(&path).unwrap();
            let kind_tag = file.element(DicomTag::new(0x0062, 0x0010)).unwrap();
            assert_eq!(kind_tag.to_str().unwrap().trim(), kind.as_dicom_str());
            let max_tag = file.element(DicomTag::new(0x0062, 0x000E)).unwrap();
            assert_eq!(max_tag.to_num::<u16>().unwrap(), u16::from(maximum));

            let read = read_dicom_seg(&path).unwrap();
            assert_eq!(read.fractional, Some(coding));
            // Inside pixels store the value for 1.0, not 1 (1/255 ≈ 0.004).
            let stored: Vec<u8> = read.pixel_data.iter().flatten().copied().collect();
            assert!(stored.iter().all(|&v| v == 0 || v == maximum));
            assert!(stored.contains(&maximum));
            let rebuilt = dicom_seg_to_label_map(&read).unwrap();
            assert_eq!(
                rebuilt.as_slice(),
                original.as_slice(),
                "{kind:?} {maximum}"
            );
        }
    }
}

fn fractional_file(path: &std::path::Path, coding: Option<(&str, u16)>, samples: Vec<u8>) {
    let mut obj = build_seg_obj(
        1,
        samples.len() as u16,
        1,
        8,
        "FRACTIONAL",
        vec![make_segment_item(1, "Soft")],
        vec![make_per_frame_item(1, Some("0\\0\\0"))],
        samples,
    );
    if let Some((kind, maximum)) = coding {
        put_coding(&mut obj, Some(kind), Some(maximum));
    }
    write_seg_file(obj, path);
}

fn put_coding(obj: &mut Dataset, kind: Option<&str>, maximum: Option<u16>) {
    if let Some(kind) = kind {
        obj.put_value(DicomTag::new(0x0062, 0x0010), VR::CS, kind);
    }
    if let Some(maximum) = maximum {
        obj.put_value(DicomTag::new(0x0062, 0x000E), VR::US, maximum);
    }
}

/// A soft map is thresholded at fraction 0.5, not at any nonzero value: with
/// maximum 255, values 1 and 127 are outside and 128 is inside; with maximum
/// 100, 49 is outside and 50 is inside.
#[test]
fn reader_thresholds_soft_maps_at_half_the_maximum_fractional_value() {
    let tmp = tempfile::tempdir().unwrap();
    for (maximum, samples, inside) in [
        (255u16, vec![0u8, 1, 127, 128, 255], vec![0u32, 0, 0, 1, 1]),
        (100, vec![0, 1, 49, 50, 100], vec![0, 0, 0, 1, 1]),
    ] {
        let path = tmp.path().join(format!("soft{maximum}.dcm"));
        fractional_file(&path, Some(("PROBABILITY", maximum)), samples);
        let seg = read_dicom_seg(&path).unwrap();
        let coding = seg.fractional.unwrap();
        assert_eq!(u16::from(coding.maximum()), maximum);
        assert_eq!(coding.kind(), FractionalType::Probability);
        assert_eq!(dicom_seg_to_label_map(&seg).unwrap().as_slice(), inside);
    }
}

/// FRACTIONAL files written before #1472 (value 1, no coding) keep their mask.
#[test]
fn reader_reads_legacy_uncoded_fractional_as_nonzero_inside() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("legacy.dcm");
    fractional_file(&path, None, vec![0, 1, 1]);
    let seg = read_dicom_seg(&path).unwrap();
    assert_eq!(seg.fractional, None);
    assert_eq!(dicom_seg_to_label_map(&seg).unwrap().as_slice(), [0, 1, 1]);
}

/// Incomplete or invalid Type 1C coding, and LABELMAP, are refused by name.
#[test]
fn reader_refuses_incomplete_or_invalid_coding_and_labelmap() {
    let tmp = tempfile::tempdir().unwrap();
    for (kind, maximum, message) in [
        (Some("PROBABILITY"), None, "lacks Maximum Fractional Value"),
        (None, Some(255), "lacks Segmentation Fractional Type"),
        (
            Some("LIKELIHOOD"),
            Some(255),
            "is not PROBABILITY or OCCUPANCY",
        ),
        (Some("OCCUPANCY"), Some(0), "outside 1..=255"),
        (Some("OCCUPANCY"), Some(256), "outside 1..=255"),
    ] {
        let mut obj = build_seg_obj(
            1,
            2,
            1,
            8,
            "FRACTIONAL",
            vec![make_segment_item(1, "Soft")],
            vec![make_per_frame_item(1, None)],
            vec![0, 1],
        );
        put_coding(&mut obj, kind, maximum);
        let path = tmp.path().join("bad.dcm");
        write_seg_file(obj, &path);
        let error = read_dicom_seg(&path).unwrap_err();
        assert!(format!("{error:#}").contains(message), "{error:#}");
    }

    let obj = build_seg_obj(
        1,
        2,
        1,
        8,
        "LABELMAP",
        vec![make_segment_item(1, "L")],
        vec![make_per_frame_item(1, None)],
        vec![0, 1],
    );
    let path = tmp.path().join("labelmap.dcm");
    write_seg_file(obj, &path);
    let error = read_dicom_seg(&path).unwrap_err();
    assert!(
        format!("{error:#}").contains("LABELMAP is not supported"),
        "{error:#}"
    );
}
