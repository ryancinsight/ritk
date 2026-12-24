//! A sheared Enhanced CT stack is rectified like a classic one: out-of-field
//! voxels hold CT air and stored padding keeps its calibrated value unless a
//! fill is chosen (#1570).

use super::padding::{air_padding, enhanced_ct, write_enhanced_ct_dataset};
use super::*;
use ritk_dicom::dataset::{Length, Sequence};

fn sequence(dataset: &mut Dataset, tag: DicomTag, items: Vec<Dataset>) {
    dataset.put(DataElement::new(
        tag,
        VR::SQ,
        Sequence::new(items, Length::Undefined),
    ));
}

/// Two 2 × 2 axial frames with 1 mm pixels, 2 mm apart in z. Frame 1 sits
/// 1 mm (one row) further along the IOP column axis, so the stack is sheared.
/// Stored 100 is padding; the rest calibrate to stored − 1024.
fn write_sheared(path: &std::path::Path) {
    let values = [100, 1124, 1224, 1324, 1424, 1524, 1624, 1724];
    let mut obj = enhanced_ct(false, None, &values);
    obj.put_value(DicomTag::new(0x0028, 0x0011), VR::US, 2_u16);
    let mut measures = Dataset::new();
    measures.put_value(DicomTag::new(0x0028, 0x0030), VR::DS, r"1\1");
    let mut orientation = Dataset::new();
    orientation.put_value(DicomTag::new(0x0020, 0x0037), VR::DS, r"1\0\0\0\1\0");
    let mut shared = Dataset::new();
    sequence(&mut shared, DicomTag::new(0x0028, 0x9110), vec![measures]);
    sequence(
        &mut shared,
        DicomTag::new(0x0020, 0x9116),
        vec![orientation],
    );
    sequence(&mut obj, DicomTag::new(0x5200, 0x9229), vec![shared]);
    let frames = [r"0\0\0", r"0\1\2"]
        .into_iter()
        .map(|position| {
            let mut plane = Dataset::new();
            plane.put_value(DicomTag::new(0x0020, 0x0032), VR::DS, position);
            let mut frame = Dataset::new();
            sequence(&mut frame, DicomTag::new(0x0020, 0x9113), vec![plane]);
            frame
        })
        .collect();
    sequence(&mut obj, DicomTag::new(0x5200, 0x9230), frames);
    write_enhanced_ct_dataset(path, obj);
}

/// Frame 0 covers output rows 0–1 and frame 1 rows 1–2 of a 3-row grid, so
/// in the `(z·3 + y)·2 + x` layout frame 0's row 2 (indices 4, 5) and frame
/// 1's row 0 (6, 7) are out of field. Index 0 is frame 0's padded pixel,
/// stored 100: −924 calibrated, or −1000 once padding is filled with air.
#[test]
fn sheared_enhanced_ct_fills_out_of_field_with_air_and_keeps_padding() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("sheared-enhanced-ct.dcm");
    write_sheared(&path);
    let volume = load_dicom_multiframe_flat(&path).expect("load sheared Enhanced CT");
    assert_eq!(volume.shape, [2, 3, 2]);
    assert_eq!(volume.origin.to_array(), [0.0, 0.0, 0.0]);
    assert_eq!(volume.spacing.to_array(), [2.0, 1.0, 1.0]);
    assert_eq!(
        volume.rectified_sources.as_deref(),
        Some(
            [
                crate::SliceSource::Rectified(0),
                crate::SliceSource::Rectified(1)
            ]
            .as_slice()
        )
    );
    let air = -1000.0;
    let expected = |pad| {
        [
            pad, 100., 200., 300., air, air, air, air, 400., 500., 600., 700.,
        ]
    };
    assert_eq!(volume.data, expected(-924.));
    let filled = crate::load_dicom_multiframe_flat_with_policy(&path, &air_padding())
        .expect("load sheared Enhanced CT with air padding");
    assert_eq!(filled.data, expected(air));
    for index in 0..12 {
        let padded = matches!(index, 0 | 4..=7);
        assert_eq!(volume.padding.is_padding(index), Some(padded), "{index}");
        assert_eq!(filled.padding.is_padding(index), Some(padded), "{index}");
    }
    // Enhanced decodes measure no stack geometry yet, so a gate is refused.
    let gate = crate::CtStackPolicy::new(
        crate::CtTrajectoryPolicy::ResidualGate { tolerance: None },
        crate::OutOfFieldFill::ModalityAir,
    );
    let refused = crate::load_dicom_multiframe_flat_with_policy(&path, &gate);
    assert!(refused.is_err_and(|e| e.to_string().contains("ResidualGate")));
}
