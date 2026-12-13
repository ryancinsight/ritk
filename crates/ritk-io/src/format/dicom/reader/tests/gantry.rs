use super::super::scan::scan_dicom_directory;
use ritk_dicom::dataset::DataElement;

#[test]
fn gantry_tilt_does_not_rotate_axial_images() {
    use ritk_dicom::dataset::PrimitiveValue;
    use ritk_dicom::dataset::SmallVec;
    use ritk_dicom::dataset::{Dataset, FileMetaBuilder};
    use ritk_dicom::dataset::{DicomTag, VR};

    let temp = tempfile::tempdir().expect("fixture root");
    let dir = temp.path().join("tilted_series");
    std::fs::create_dir_all(&dir).expect("fixture directory");

    let tilt_deg = 15.0_f64;
    let slice_path = dir.join("slice_0000.dcm");

    let mut obj = Dataset::new();
    // Successful image-scan fixtures carry the required acquisition identity.
    obj.put(DataElement::new(
        DicomTag::new(0x0020, 0x000E),
        VR::UI,
        PrimitiveValue::from("2.25.72001"),
    ));
    obj.put(ritk_dicom::dataset::DataElement::new(
        DicomTag::new(0x0008, 0x0016),
        VR::UI,
        PrimitiveValue::from("1.2.840.10008.5.1.4.1.1.2"),
    ));
    obj.put(ritk_dicom::dataset::DataElement::new(
        DicomTag::new(0x0008, 0x0018),
        VR::UI,
        PrimitiveValue::from("2.25.999001"),
    ));
    obj.put(ritk_dicom::dataset::DataElement::new(
        DicomTag::new(0x0008, 0x0060),
        VR::CS,
        PrimitiveValue::from("CT"),
    ));
    obj.put(ritk_dicom::dataset::DataElement::new(
        DicomTag::new(0x0028, 0x0010),
        VR::US,
        PrimitiveValue::U16(SmallVec::from_slice(&[2u16])),
    ));
    obj.put(ritk_dicom::dataset::DataElement::new(
        DicomTag::new(0x0028, 0x0011),
        VR::US,
        PrimitiveValue::U16(SmallVec::from_slice(&[2u16])),
    ));
    obj.put(ritk_dicom::dataset::DataElement::new(
        DicomTag::new(0x0028, 0x0100),
        VR::US,
        PrimitiveValue::U16(SmallVec::from_slice(&[16u16])),
    ));
    obj.put(ritk_dicom::dataset::DataElement::new(
        DicomTag::new(0x0028, 0x0101),
        VR::US,
        PrimitiveValue::U16(SmallVec::from_slice(&[16u16])),
    ));
    obj.put(ritk_dicom::dataset::DataElement::new(
        DicomTag::new(0x0028, 0x0102),
        VR::US,
        PrimitiveValue::U16(SmallVec::from_slice(&[15u16])),
    ));
    obj.put(ritk_dicom::dataset::DataElement::new(
        DicomTag::new(0x0028, 0x0103),
        VR::US,
        PrimitiveValue::U16(SmallVec::from_slice(&[0u16])),
    ));
    obj.put(ritk_dicom::dataset::DataElement::new(
        DicomTag::new(0x0028, 0x0002),
        VR::US,
        PrimitiveValue::U16(SmallVec::from_slice(&[1u16])),
    ));
    obj.put(ritk_dicom::dataset::DataElement::new(
        DicomTag::new(0x0028, 0x0004),
        VR::CS,
        PrimitiveValue::from("MONOCHROME2"),
    ));
    // Axial IOP [1,0,0,0,1,0]
    obj.put(ritk_dicom::dataset::DataElement::new(
        DicomTag::new(0x0020, 0x0037),
        VR::DS,
        PrimitiveValue::from("1.000000\\0.000000\\0.000000\\0.000000\\1.000000\\0.000000"),
    ));
    // IPP at origin
    obj.put(ritk_dicom::dataset::DataElement::new(
        DicomTag::new(0x0020, 0x0032),
        VR::DS,
        PrimitiveValue::from("0.000000\\0.000000\\0.000000"),
    ));
    // PixelSpacing
    obj.put(ritk_dicom::dataset::DataElement::new(
        DicomTag::new(0x0028, 0x0030),
        VR::DS,
        PrimitiveValue::from("1.000000\\1.000000"),
    ));
    // SliceThickness
    obj.put(ritk_dicom::dataset::DataElement::new(
        DicomTag::new(0x0018, 0x0050),
        VR::DS,
        PrimitiveValue::from("1.000000"),
    ));
    // GantryDetectorTilt = 15°
    obj.put(ritk_dicom::dataset::DataElement::new(
        DicomTag::new(0x0018, 0x1120),
        VR::DS,
        PrimitiveValue::from(format!("{:.6}", tilt_deg).as_str()),
    ));
    // Pixel data: 2×2 u16 = 8 bytes
    let pixel_u16: Vec<u16> = vec![100, 200, 300, 400];
    obj.put(ritk_dicom::dataset::DataElement::new(
        DicomTag::new(0x7FE0, 0x0010),
        VR::OW,
        PrimitiveValue::U16(SmallVec::from_vec(pixel_u16)),
    ));

    let file_obj = obj
        .with_meta(
            FileMetaBuilder::new()
                .media_storage_sop_class_uid("1.2.840.10008.5.1.4.1.1.2")
                .media_storage_sop_instance_uid("2.25.999001")
                .transfer_syntax("1.2.840.10008.1.2.1"),
        )
        .expect("meta build failed");
    file_obj
        .write_to_file(&slice_path)
        .expect("write slice failed");

    let info = scan_dicom_directory(&dir).expect("scan must succeed");
    assert_eq!(
        info.num_slices, 1,
        "must find 1 slice; got {}",
        info.num_slices
    );

    let slice = &info.metadata.slices[0];

    // gantry_tilt field must be populated
    let tilt_read = slice
        .gantry_tilt_degrees()
        .expect("gantry_tilt must be Some after reading tag");
    assert!(
        (tilt_read - tilt_deg).abs() < 1e-5,
        "gantry_tilt must be 15.0; got {}",
        tilt_read
    );

    assert_eq!(
        slice.image_orientation_patient,
        Some([1., 0., 0., 0., 1., 0.])
    );
    assert_eq!(&info.metadata.direction[..3], &[0., 0., 1.]);
}
