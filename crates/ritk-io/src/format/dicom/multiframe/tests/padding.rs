//! Enhanced multiframe Pixel Padding is marked on stored values, as for classic slices (#1305).

use super::*;

const ENHANCED_CT_IMAGE_STORAGE: &str = "1.2.840.10008.5.1.4.1.1.2.1";

fn write_enhanced_ct(path: &std::path::Path, signed: bool, limit: Option<i32>, values: &[i32]) {
    let mut obj = Dataset::new();
    for (tag, vr, value) in [
        (
            DicomTag::new(0x0008, 0x0016),
            VR::UI,
            ENHANCED_CT_IMAGE_STORAGE,
        ),
        (DicomTag::new(0x0008, 0x0018), VR::UI, "2.25.1305.2"),
        (DicomTag::new(0x0008, 0x0060), VR::CS, "CT"),
        (DicomTag::new(0x0028, 0x0004), VR::CS, "MONOCHROME2"),
        (DicomTag::new(0x0028, 0x0008), VR::IS, "2"),
        (DicomTag::new(0x0028, 0x1052), VR::DS, "-1024"),
        (DicomTag::new(0x0028, 0x1053), VR::DS, "1"),
    ] {
        obj.put(DataElement::new(tag, vr, PrimitiveValue::from(value)));
    }
    for (element, value) in [
        (0x0002, 1_u16),
        (0x0010, 2),
        (0x0011, 4),
        (0x0100, 16),
        (0x0101, 12),
        (0x0102, 11),
        (0x0103, u16::from(signed)),
    ] {
        obj.put(DataElement::new(
            DicomTag::new(0x0028, element),
            VR::US,
            PrimitiveValue::from(value),
        ));
    }
    let padding_value = if signed { -2000 } else { 100 };
    for (element, value) in [(0x0120, Some(padding_value)), (0x0121, limit)] {
        let Some(value) = value else { continue };
        let tag = DicomTag::new(0x0028, element);
        if signed {
            obj.put_value(tag, VR::SS, i16::try_from(value).expect("SS endpoint"));
        } else {
            obj.put_value(tag, VR::US, u16::try_from(value).expect("US endpoint"));
        }
    }
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| i16::try_from(*value).expect("12-bit sample").to_le_bytes())
        .collect();
    obj.put(DataElement::new(
        DicomTag::new(0x7FE0, 0x0010),
        VR::OW,
        PrimitiveValue::from(bytes),
    ));
    obj.with_meta(
        FileMetaBuilder::new()
            .media_storage_sop_class_uid(ENHANCED_CT_IMAGE_STORAGE)
            .media_storage_sop_instance_uid("2.25.1305.2")
            .transfer_syntax("1.2.840.10008.1.2.1"),
    )
    .expect("file meta")
    .write_to_file(path)
    .expect("write Enhanced CT");
}

#[test]
fn enhanced_ct_marks_signed_and_unsigned_padding_with_and_without_a_range_limit() {
    for signed in [true, false] {
        for limited in [false, true] {
            // Two 2x4 frames. Signed padding is -2000 (to -1990 with a limit);
            // unsigned padding is 100 (to 110 with a limit). The other samples
            // are tissue, including values whose rescaled HU equals a padding code.
            let (values, range) = if signed {
                (
                    vec![
                        -2000, 0, -1995, 924, -1990, -1989, 5, -2001, //
                        7, -2000, 8, -1024, 9, -1991, 10, -976,
                    ],
                    if limited {
                        -2000..=-1990
                    } else {
                        -2000..=-2000
                    },
                )
            } else {
                (
                    vec![
                        100, 105, 110, 99, 200, 1124, 111, 50, //
                        0, 109, 1134, 98, 40, 101, 30, 100,
                    ],
                    if limited { 100..=110 } else { 100..=100 },
                )
            };
            let limit = limited.then(|| *range.end());
            let dir = tempfile::tempdir().expect("tempdir");
            let path = dir.path().join("enhanced-ct.dcm");
            write_enhanced_ct(&path, signed, limit, &values);

            let volume = load_dicom_multiframe_flat(&path).expect("load Enhanced CT");
            assert_eq!(volume.shape, [2, 2, 4]);
            for (index, (&sample, &stored)) in volume.data.iter().zip(&values).enumerate() {
                let case = format!("signed={signed} limited={limited} voxel {index}");
                assert_eq!(sample, stored as f32 - 1024.0, "calibrated {case}");
                assert_eq!(
                    volume.padding.is_padding(index),
                    Some(range.contains(&stored)),
                    "{case}"
                );
            }
            assert_eq!(volume.padding.is_padding(values.len()), None);
        }
    }
}

#[test]
fn enhanced_ct_without_padding_attributes_marks_nothing() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("enhanced-ct.dcm");
    let image = native_image(vec![100.0; 16], [2, 2, 4], [0.0; 3], [1.0; 3]);
    write_dicom_multiframe_native(&path, &image).expect("write");
    let volume = load_dicom_multiframe_flat(&path).expect("load");
    assert!(volume.padding.is_empty());
    assert_eq!(volume.padding.is_padding(15), Some(false));
}
