//! Stored graphic overlay (60xx) planes must reach the reader's per-slice
//! metadata during a series scan, one instance at a time.

use super::super::scan::scan_dicom_directory;
use ritk_dicom::dataset::{DataElement, Dataset, FileMetaBuilder, PrimitiveValue, SmallVec, VR};
use ritk_dicom::DicomTag;

fn elem(group: u16, element: u16, vr: VR, value: PrimitiveValue) -> DataElement {
    DataElement::new(DicomTag::new(group, element), vr, value)
}

fn us(group: u16, element: u16, values: &[u16]) -> DataElement {
    elem(
        group,
        element,
        VR::US,
        PrimitiveValue::U16(SmallVec::from_slice(values)),
    )
}

fn text(group: u16, element: u16, vr: VR, value: &str) -> DataElement {
    elem(group, element, vr, PrimitiveValue::from(value))
}

/// Write one 2x2 CT instance. `overlay_word` adds a 6000 overlay plane whose
/// packed bits are that word (2x2, origin defaulted to (1, 1)).
fn write_slice(
    dir: &std::path::Path,
    name: &str,
    instance: i32,
    z_mm: f64,
    overlay_word: Option<u16>,
    overlay_data: Option<&[u8]>,
) {
    let sop_instance_uid = format!("2.25.991{instance:03}");
    let mut obj = Dataset::new();
    obj.put(text(0x0020, 0x000E, VR::UI, "2.25.72001"));
    obj.put(text(0x0008, 0x0016, VR::UI, "1.2.840.10008.5.1.4.1.1.2"));
    obj.put(text(0x0008, 0x0018, VR::UI, &sop_instance_uid));
    obj.put(text(0x0008, 0x0060, VR::CS, "CT"));
    obj.put(text(0x0020, 0x0013, VR::IS, &format!("{instance}")));
    obj.put(us(0x0028, 0x0010, &[2]));
    obj.put(us(0x0028, 0x0011, &[2]));
    obj.put(us(0x0028, 0x0100, &[16]));
    obj.put(us(0x0028, 0x0101, &[16]));
    obj.put(us(0x0028, 0x0102, &[15]));
    obj.put(us(0x0028, 0x0103, &[0]));
    obj.put(us(0x0028, 0x0002, &[1]));
    obj.put(text(0x0028, 0x0004, VR::CS, "MONOCHROME2"));
    obj.put(text(
        0x0020,
        0x0037,
        VR::DS,
        "1.000000\\0.000000\\0.000000\\0.000000\\1.000000\\0.000000",
    ));
    obj.put(text(
        0x0020,
        0x0032,
        VR::DS,
        &format!("0.000000\\0.000000\\{z_mm:.6}"),
    ));
    obj.put(text(0x0028, 0x0030, VR::DS, "1.000000\\1.000000"));
    obj.put(text(0x0018, 0x0050, VR::DS, "1.000000"));
    if let Some(word) = overlay_word {
        obj.put(us(0x6000, 0x0010, &[2]));
        obj.put(us(0x6000, 0x0011, &[2]));
        obj.put(us(0x6000, 0x0100, &[1]));
        obj.put(us(0x6000, 0x0102, &[0]));
        let bytes: Vec<u8> = overlay_data
            .map(<[u8]>::to_vec)
            .unwrap_or_else(|| word.to_le_bytes().to_vec());
        obj.put(elem(
            0x6000,
            0x3000,
            VR::OW,
            PrimitiveValue::Bytes(bytes.into()),
        ));
    }
    obj.put(elem(
        0x7FE0,
        0x0010,
        VR::OW,
        PrimitiveValue::U16(SmallVec::from_slice(&[100, 200, 300, 400])),
    ));
    let file_obj = obj
        .with_meta(
            FileMetaBuilder::new()
                .media_storage_sop_class_uid("1.2.840.10008.5.1.4.1.1.2")
                .media_storage_sop_instance_uid(&sop_instance_uid)
                .transfer_syntax("1.2.840.10008.1.2.1"),
        )
        .expect("meta build failed");
    file_obj
        .write_to_file(dir.join(name))
        .expect("write slice failed");
}

#[test]
fn scanned_series_carries_decoded_overlay_planes_per_instance() {
    let temp = tempfile::tempdir().expect("fixture root");
    // 2x2 plane, bits row-major LSB-first: (0,0) and (1,1) set.
    write_slice(temp.path(), "slice_0000.dcm", 1, 0.0, Some(0b1001), None);
    write_slice(temp.path(), "slice_0001.dcm", 2, 1.0, None, None);

    let info = scan_dicom_directory(temp.path()).expect("scan must succeed");
    assert_eq!(info.metadata.slices.len(), 2);
    let with_overlay = info
        .metadata
        .slices
        .iter()
        .find(|slice| slice.instance_number == Some(1))
        .expect("first instance retained");
    assert_eq!(with_overlay.overlay_planes.len(), 1);
    let plane = &with_overlay.overlay_planes[0];
    assert_eq!(plane.group, 0x6000);
    assert_eq!(plane.bit(0, 0), Some(true));
    assert_eq!(plane.bit(0, 1), Some(false));
    assert_eq!(plane.bit(1, 0), Some(false));
    assert_eq!(plane.bit(1, 1), Some(true));
    let without_overlay = info
        .metadata
        .slices
        .iter()
        .find(|slice| slice.instance_number == Some(2))
        .expect("second instance retained");
    assert!(without_overlay.overlay_planes.is_empty());
}

#[test]
fn malformed_overlay_fails_the_scan_with_the_typed_error() {
    let temp = tempfile::tempdir().expect("fixture root");
    // Overlay declares a 2x2 plane but carries no data words at all.
    write_slice(temp.path(), "slice_0000.dcm", 1, 0.0, Some(0), Some(&[]));

    let error = scan_dicom_directory(temp.path()).expect_err("malformed overlay must fail");
    assert!(
        error.to_string().contains("overlay group 0x6000"),
        "scan surfaces the overlay decode error: {error}"
    );
}
