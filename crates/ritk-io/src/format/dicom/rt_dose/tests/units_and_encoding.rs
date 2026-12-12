//! Dose Units vs Dose Summation Type and declared sample encoding (#1248).

use super::{build_rt_dose_obj, write_rt_dose_file};
use crate::format::dicom::rt_dose::{
    read_rt_dose, write_rt_dose, RtDoseGrid, RtDoseSummationType, RtDoseType,
};
use ritk_dicom::dataset::{DataElement, Dataset, DicomTag, PrimitiveValue, VR};

fn put_cs(obj: &mut Dataset, element: u16, value: &str) {
    obj.put(DataElement::new(
        DicomTag::new(0x3004, element),
        VR::CS,
        PrimitiveValue::from(value),
    ));
}

fn put_us(obj: &mut Dataset, element: u16, value: u16) {
    obj.put(DataElement::new(
        DicomTag::new(0x0028, element),
        VR::US,
        PrimitiveValue::from(value),
    ));
}

/// One-voxel dose with stored 125 and scaling 0.01, units GY, summation PLAN.
fn one_voxel() -> Dataset {
    build_rt_dose_obj(1, 1, 1, 0.01, 125)
}

fn read(obj: Dataset) -> anyhow::Result<RtDoseGrid> {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("dose.dcm");
    write_rt_dose_file(obj, &path);
    read_rt_dose(&path)
}

fn read_err(obj: Dataset) -> String {
    format!("{:#}", read(obj).expect_err("reader must refuse this file"))
}

#[test]
fn summation_type_comes_from_3004_000a_and_gy_units_scale() {
    let grid = read(one_voxel()).expect("GY/PLAN dose reads");
    assert_eq!(grid.dose_summation_type, RtDoseSummationType::Plan);
    assert!((grid.dose_gy[0] - 1.25).abs() < 1e-12);
}

#[test]
fn relative_dose_units_are_refused() {
    let mut obj = one_voxel();
    put_cs(&mut obj, 0x0002, "RELATIVE");
    assert!(read_err(obj).contains("RELATIVE"));
}

#[test]
fn missing_dose_units_are_refused() {
    let mut obj = one_voxel();
    obj.remove_element(DicomTag::new(0x3004, 0x0002));
    assert!(read_err(obj).contains("missing Dose Units"));
}

#[test]
fn legacy_summation_keyword_in_dose_units_is_refused() {
    let mut obj = one_voxel();
    obj.remove_element(DicomTag::new(0x3004, 0x000A));
    put_cs(&mut obj, 0x0002, "PLAN");
    let msg = read_err(obj);
    assert!(msg.contains("PLAN") && msg.contains("legacy"), "{msg}");
}

#[test]
fn signed_32_bit_error_dose_decodes_twos_complement() {
    let mut obj = one_voxel();
    put_cs(&mut obj, 0x0004, "ERROR");
    put_us(&mut obj, 0x0103, 1);
    obj.put(DataElement::new(
        DicomTag::new(0x7FE0, 0x0010),
        VR::OW,
        PrimitiveValue::from((-125_i32).to_le_bytes().to_vec()),
    ));
    let grid = read(obj).expect("signed ERROR dose reads");
    assert_eq!(grid.dose_type, RtDoseType::Error);
    assert!(
        (grid.dose_gy[0] + 1.25).abs() < 1e-12,
        "{}",
        grid.dose_gy[0]
    );
}

#[test]
fn signed_samples_are_refused_for_physical_dose() {
    let mut obj = one_voxel();
    put_us(&mut obj, 0x0103, 1);
    assert!(read_err(obj).contains("only ERROR dose may be signed"));
}

#[test]
fn unsigned_16_bit_physical_dose_is_supported() {
    let mut obj = one_voxel();
    put_us(&mut obj, 0x0100, 16);
    put_us(&mut obj, 0x0101, 16);
    put_us(&mut obj, 0x0102, 15);
    put_us(&mut obj, 0x0103, 0);
    obj.put(DataElement::new(
        DicomTag::new(0x7FE0, 0x0010),
        VR::OW,
        PrimitiveValue::from(125_u16.to_le_bytes().to_vec()),
    ));
    let grid = read(obj).expect("16-bit dose reads");
    assert!((grid.dose_gy[0] - 1.25).abs() < 1e-12);
}

#[test]
fn inconsistent_bits_stored_is_refused() {
    let mut obj = one_voxel();
    put_us(&mut obj, 0x0101, 24);
    assert!(read_err(obj).contains("BitsStored"));
}

fn grid(dose_type: RtDoseType, dose_gy: f64) -> RtDoseGrid {
    RtDoseGrid {
        rows: 1,
        cols: 1,
        n_frames: 1,
        dose_type,
        dose_summation_type: RtDoseSummationType::Plan,
        dose_grid_scaling: 0.01,
        frame_offsets: vec![0.0],
        dose_gy: vec![dose_gy],
        image_position: None,
        image_orientation: None,
        pixel_spacing: None,
        referenced_rt_plan_sop_instance_uid: None,
    }
}

fn cs(object: &Dataset, group: u16, element: u16) -> String {
    object
        .element(DicomTag::new(group, element))
        .expect("tag present")
        .to_str()
        .expect("text value")
        .trim()
        .to_owned()
}

/// Inspect the written tags directly rather than through a RITK round trip.
#[test]
fn writer_emits_gy_units_and_summation_in_their_own_tags() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("dose.dcm");
    write_rt_dose(&path, &grid(RtDoseType::Physical, 1.25)).expect("write");
    let object = ritk_dicom::dataset::DicomFile::open(&path).expect("open");
    assert_eq!(cs(&object, 0x3004, 0x0002), "GY");
    assert_eq!(cs(&object, 0x3004, 0x000A), "PLAN");
    let representation = object
        .element(DicomTag::new(0x0028, 0x0103))
        .expect("PixelRepresentation")
        .to_num::<u16>()
        .expect("US");
    assert_eq!(representation, 0);
}

#[test]
fn writer_encodes_error_dose_as_signed_samples() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("dose_error.dcm");
    write_rt_dose(&path, &grid(RtDoseType::Error, -1.25)).expect("write ERROR dose");
    let object = ritk_dicom::dataset::DicomFile::open(&path).expect("open");
    let representation = object
        .element(DicomTag::new(0x0028, 0x0103))
        .expect("PixelRepresentation")
        .to_num::<u16>()
        .expect("US");
    assert_eq!(representation, 1);
    let payload = object
        .element(DicomTag::new(0x7FE0, 0x0010))
        .expect("PixelData")
        .to_bytes()
        .expect("bytes");
    assert_eq!(payload.as_ref(), (-125_i32).to_le_bytes().as_slice());
    let back = read_rt_dose(&path).expect("read back");
    assert!((back.dose_gy[0] + 1.25).abs() < 1e-12);
}

#[test]
fn writer_still_refuses_negative_physical_dose() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("dose_negative.dcm");
    assert!(write_rt_dose(&path, &grid(RtDoseType::Physical, -1.25)).is_err());
    assert!(!path.exists(), "refusal must not create the output file");
}
