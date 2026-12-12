#![expect(clippy::unwrap_used, reason = "ratchet RITK-UNWRAP-1")]
//! Label IDs survive a DICOM-SEG save→load round trip (#1482).
//!
//! PS3.3 C.8.20.2 numbers segments 1, 2, … consecutively, so the writer keeps
//! that numbering and records each label ID in ritk's private block of the
//! Segment Sequence item; the reader restores it (PS3.5 7.8.1 private blocks).
use super::super::{
    dicom_seg_to_label_map, label_map_to_dicom_seg, read_dicom_seg, write_dicom_seg, SegEncoding,
};
use super::fixtures::{build_seg_obj, make_per_frame_item, make_segment_item, write_seg_file};
use ritk_annotation::{LabelId, LabelMap, LabelTable, RgbaBytes};
use ritk_dicom::dataset::{DicomTag, VR};

const IDENTITY: [f64; 9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];

fn labelled(ids: &[(u32, &str)], shape: [usize; 3], data: Vec<u32>) -> LabelMap {
    let mut table = LabelTable::new();
    for &(id, name) in ids {
        table
            .add_label(LabelId(id), name, RgbaBytes::new(255, 0, 0, 255))
            .unwrap();
    }
    LabelMap::from_data(shape, data, table).unwrap()
}

fn save_and_load(original: &LabelMap, encoding: SegEncoding) -> LabelMap {
    let seg = label_map_to_dicom_seg(original, [0.0; 3], [1.0; 3], IDENTITY, encoding).unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("labels.dcm");
    write_dicom_seg(&path, &seg).unwrap();
    dicom_seg_to_label_map(&read_dicom_seg(&path).unwrap()).unwrap()
}

/// Labels {1, 3, 7} (2 erased, 4–6 unused) come back as {1, 3, 7}, not {1, 2, 3},
/// while the file numbers its segments 1, 2, 3.
#[test]
fn non_contiguous_labels_survive_save_and_load() {
    let original = labelled(
        &[(1, "Liver"), (3, "Spleen"), (7, "Lesion")],
        [2, 2, 2],
        vec![1, 3, 0, 7, 7, 0, 3, 1],
    );
    let seg = label_map_to_dicom_seg(&original, [0.0; 3], [1.0; 3], IDENTITY, SegEncoding::Binary)
        .unwrap();
    let numbers: Vec<u16> = seg.segments.iter().map(|s| s.segment_number).collect();
    assert_eq!(numbers, [1, 2, 3], "segment numbers are consecutive from 1");

    let rebuilt = save_and_load(&original, SegEncoding::Binary);
    assert_eq!(rebuilt.as_slice(), original.as_slice(), "voxel label IDs");
    assert_eq!(
        rebuilt.present_labels(),
        [LabelId(0), LabelId(1), LabelId(3), LabelId(7)]
    );
    for (id, name) in [(1, "Liver"), (3, "Spleen"), (7, "Lesion")] {
        assert_eq!(
            rebuilt
                .table
                .get_label(LabelId(id))
                .map(|e| e.name.as_str()),
            Some(name)
        );
    }
}

/// IDs beyond the US range of Segment Number survive too: the record is UL.
#[test]
fn label_ids_beyond_segment_number_range_survive() {
    let big = u32::from(u16::MAX) + 7;
    let original = labelled(
        &[(42, "Lesion 42"), (big, "Big")],
        [1, 2, 2],
        vec![42, big, 0, 42],
    );
    let rebuilt = save_and_load(&original, SegEncoding::Binary);
    assert_eq!(rebuilt.as_slice(), original.as_slice());
    assert_eq!(
        rebuilt
            .table
            .get_label(LabelId(big))
            .map(|e| e.name.as_str()),
        Some("Big")
    );
}

/// A SEG from another producer has no ritk block: labels are segment numbers.
/// ritk's block is located by its Private Creator, whatever block it reserves.
#[test]
fn reader_restores_recorded_id_from_any_private_block_or_falls_back() {
    let mut recorded = make_segment_item(1, "Recorded");
    recorded.put_value(DicomTag::new(0x0077, 0x0042), VR::LO, "RITK SEG");
    recorded.put_value(DicomTag::new(0x0077, 0x4201), VR::UL, 9u32);
    let foreign = make_segment_item(2, "Foreign");
    let obj = build_seg_obj(
        1,
        8,
        2,
        1,
        "BINARY",
        vec![recorded, foreign],
        vec![
            make_per_frame_item(1, Some("0\\0\\0")),
            make_per_frame_item(2, Some("0\\0\\0")),
        ],
        vec![0x0F, 0xF0],
    );
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("foreign.dcm");
    write_seg_file(obj, &path);

    let seg = read_dicom_seg(&path).unwrap();
    assert_eq!(seg.segments[0].label_id, Some(LabelId(9)));
    assert_eq!(seg.segments[1].label_id, None);
    let map = dicom_seg_to_label_map(&seg).unwrap();
    assert_eq!(map.as_slice(), [9, 9, 9, 9, 2, 2, 2, 2]);
}

/// segment_color must produce identical output for the same LabelId,
/// ensuring that the color lookup table is deterministic across
/// encode/decode cycles.
#[test]
fn test_segment_color_deterministic_for_label_id() {
    use super::super::converters::segment_color;
    use ritk_annotation::LabelId;

    let a = segment_color(LabelId(1));
    let b = segment_color(LabelId(1));
    assert_eq!(a, b, "segment_color must be deterministic");

    let c = segment_color(LabelId(2));
    assert_ne!(
        a, c,
        "different LabelIds should usually map to different colors"
    );
}

/// segment_color must accept LabelId::BACKGROUND (0) without panicking.
#[test]
fn test_segment_color_accepts_background_label_id() {
    use super::super::converters::segment_color;
    use ritk_annotation::LabelId;

    let color = segment_color(LabelId::BACKGROUND);
    assert_eq!(color.a(), 180, "background alpha must be 180");
}
