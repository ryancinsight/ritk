//! Grid Frame Offset Vector option (a)/(b) normalization (#1278).

use super::{build_rt_dose_obj, write_rt_dose_file};
use crate::format::dicom::rt_dose::{read_rt_dose, RtDoseGrid};
use ritk_dicom::dataset::{DataElement, Dataset, DicomTag, PrimitiveValue, VR};

fn put_ds(obj: &mut Dataset, group: u16, element: u16, value: &str) {
    obj.put(DataElement::new(
        DicomTag::new(group, element),
        VR::DS,
        PrimitiveValue::from(value),
    ));
}

/// Three 2.5 mm planes with the given IPP z, IOP and offset vector.
fn dose(ipp_z: &str, iop: &str, offsets: Option<&str>) -> Dataset {
    let mut obj = build_rt_dose_obj(1, 1, 3, 0.01, 100);
    put_ds(&mut obj, 0x0020, 0x0032, &format!("-50\\-50\\{ipp_z}"));
    put_ds(&mut obj, 0x0020, 0x0037, iop);
    match offsets {
        Some(offsets) => put_ds(&mut obj, 0x3004, 0x000C, offsets),
        None => {
            obj.remove_element(DicomTag::new(0x3004, 0x000C));
        }
    }
    obj
}

fn read(obj: Dataset) -> anyhow::Result<RtDoseGrid> {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("dose.dcm");
    write_rt_dose_file(obj, &path);
    read_rt_dose(&path)
}

const AXIAL: &str = "1\\0\\0\\0\\1\\0";

#[test]
fn relative_option_a_offsets_are_kept() {
    let grid = read(dose("10", AXIAL, Some("0\\2.5\\5"))).expect("option a reads");
    assert_eq!(grid.frame_offsets, vec![0.0, 2.5, 5.0]);
}

#[test]
fn absolute_option_b_offsets_become_relative_to_ipp() {
    let grid = read(dose("10", AXIAL, Some("10\\12.5\\15"))).expect("option b reads");
    assert_eq!(grid.frame_offsets, vec![0.0, 2.5, 5.0]);

    let grid = read(dose("-100", AXIAL, Some("-100\\-97.5\\-95"))).expect("option b reads");
    assert_eq!(grid.frame_offsets, vec![0.0, 2.5, 5.0]);
}

#[test]
fn non_zero_first_offset_that_is_not_ipp_z_is_refused() {
    let msg = format!(
        "{:#}",
        read(dose("10", AXIAL, Some("5\\7.5\\10"))).expect_err("invalid vector")
    );
    assert!(msg.contains("GridFrameOffsetVector"), "{msg}");
}

#[test]
fn option_b_requires_axial_orientation() {
    let coronal = "1\\0\\0\\0\\0\\-1";
    assert!(read(dose("10", coronal, Some("10\\12.5\\15"))).is_err());
}

#[test]
fn multi_frame_dose_without_offset_vector_is_refused() {
    let msg = format!(
        "{:#}",
        read(dose("10", AXIAL, None)).expect_err("missing vector")
    );
    assert!(msg.contains("missing GridFrameOffsetVector"), "{msg}");
}

#[test]
fn single_frame_dose_without_offset_vector_lies_on_ipp() {
    let mut obj = build_rt_dose_obj(1, 1, 1, 0.01, 100);
    obj.remove_element(DicomTag::new(0x3004, 0x000C));
    let grid = read(obj).expect("single frame reads");
    assert_eq!(grid.frame_offsets, vec![0.0]);
}
