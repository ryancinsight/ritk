//! Export goes through both the DICOM serializer and the normal viewer loader.
use super::fixtures;
use crate::dicom::loader::load_volume_from_path;
use anyhow::Result;

#[test]
fn corrected_export_preserves_grid_padding_and_identity_without_replacing_source() -> Result<()> {
    let src = tempfile::tempdir()?;
    let dest = tempfile::tempdir()?;
    let original = fixtures::write_positioned_study(
        src.path(),
        "CT",
        fixtures::SERIES_UID,
        &fixtures::SAMPLES,
        (Some([1.5, 0.5]), true),
        [10, 12, 14],
        Some("2.25.918"),
    )?;
    let mut v = load_volume_from_path(src.path())?;
    v.padding.try_mark(1)?;
    let out = v.export_corrected_series(dest.path())?;
    let a = load_volume_from_path(&out)?;
    assert_eq!(a.shape, v.shape);
    assert_eq!(a.spacing, v.spacing);
    assert_eq!(a.direction, v.direction);
    assert_eq!(a.origin, v.origin);
    assert_eq!(a.padding, v.padding);
    for (i, (x, y)) in v.data.iter().zip(a.data.iter()).enumerate() {
        if i != 1 {
            assert_eq!(x, y);
        }
    }
    let m = a.metadata.as_deref().expect("derived");
    assert_eq!(
        m.common_spatial_reference(),
        Some(("2.25.20260905", "2.25.918"))
    );
    assert_ne!(m.series_instance_uid.as_deref(), Some(fixtures::SERIES_UID));
    assert!(m.slice_sources.is_none());
    assert_eq!(
        m.slices[0].sop_class_uid.as_deref(),
        Some("1.2.840.10008.5.1.4.1.1.2")
    );
    assert!(m
        .slices
        .iter()
        .all(|s| s.gantry_tilt.is_none() && s.image_position_patient.is_some()));
    assert_ne!(out, v.export_corrected_series(dest.path())?);
    v.metadata.as_mut().expect("metadata").slices[1].sop_class_uid =
        Some("1.2.840.10008.5.1.4.1.1.7".try_into().expect("uid"));
    assert_capture(&v, dest.path())?;
    for (name, data) in original {
        assert_eq!(std::fs::read(src.path().join(name))?, data);
    }
    Ok(())
}

#[test]
fn corrected_export_rejects_unplaced_mr_and_removes_partial_output() -> Result<()> {
    let src = tempfile::tempdir()?;
    let dest = tempfile::tempdir()?;
    fixtures::write_positioned_study(
        src.path(),
        "MR",
        fixtures::SERIES_UID,
        &fixtures::SAMPLES,
        (Some([1.5, 0.5]), true),
        [10, 12, 14],
        Some("2.25.918"),
    )?;
    let mut v = load_volume_from_path(src.path())?;
    v.acquired_planes = crate::AcquiredPlanes::Unqualified;
    assert!(v.export_corrected_series(dest.path()).is_err());
    v.acquired_planes = crate::AcquiredPlanes::SourceInstances;
    let samples = std::sync::Arc::make_mut(&mut v.data);
    *samples.last_mut().expect("last frame") = f32::NAN;
    assert!(v.export_corrected_series(dest.path()).is_err());
    assert_eq!(dest.path().read_dir()?.count(), 0);
    let mut v = load_volume_from_path(src.path())?;
    for s in &mut v.metadata.as_mut().expect("metadata").slices {
        s.image_position_patient = None;
    }
    assert!(v.export_corrected_series(dest.path()).is_err());
    assert_eq!(dest.path().read_dir()?.count(), 0);
    Ok(())
}

#[test]
fn corrected_pet_keeps_modality_units_and_shared_reference() -> Result<()> {
    use ritk_io::format::dicom::{DicomValueUnit, SuvNormalization};
    let src = tempfile::tempdir()?;
    let dest = tempfile::tempdir()?;
    fixtures::write_positioned_study(
        src.path(),
        "PT",
        fixtures::SERIES_UID,
        &fixtures::SAMPLES,
        (Some([1.5, 0.5]), true),
        [10, 12, 14],
        Some("2.25.918"),
    )?;
    let mut v = load_volume_from_path(src.path())?;
    for unit in [
        DicomValueUnit::ActivityConcentration,
        DicomValueUnit::StandardizedUptake(SuvNormalization::BodyWeight),
    ] {
        let m = v.metadata.as_mut().expect("metadata");
        m.pet_pixels_in_bq_per_ml = unit == DicomValueUnit::ActivityConcentration;
        for s in &mut m.slices {
            s.value_unit = unit.clone();
        }
        let a = load_volume_from_path(v.export_corrected_series(dest.path())?)?;
        assert_eq!(a.data, v.data);
        let meta = a.metadata.as_ref().expect("derived");
        assert!(meta.slices.iter().all(|s| s.value_unit == unit));
        assert_eq!(
            meta.common_spatial_reference(),
            Some(("2.25.20260905", "2.25.918"))
        );
    }
    Ok(())
}

#[test]
fn missing_mr_position_is_corrected_only_in_the_derived_copy() -> Result<()> {
    use ritk_dicom::{dataset::DicomFile, DicomTag};
    let src = tempfile::tempdir()?;
    let dest = tempfile::tempdir()?;
    let files = fixtures::write_positioned_study(
        src.path(),
        "MR",
        fixtures::SERIES_UID,
        &fixtures::SAMPLES,
        (Some([1.5, 0.5]), true),
        [10, 12, 14],
        Some("2.25.918"),
    )?;
    for (name, _) in &files {
        let path = src.path().join(name);
        let mut obj = DicomFile::open(&path)?;
        obj.put_value(
            DicomTag::new(0x28, 0x1052),
            ritk_dicom::dataset::VR::DS,
            "0",
        );
        obj.put_value(DicomTag::new(0x18, 0x20), ritk_dicom::dataset::VR::CS, "SE");
        obj.put_value(
            DicomTag::new(0x18, 0x21),
            ritk_dicom::dataset::VR::CS,
            "NONE",
        );
        obj.write_to_file(path)?;
    }
    let middle = src.path().join(&files[1].0);
    let mut obj = DicomFile::open(&middle)?;
    obj.remove_element(DicomTag::new(0x20, 0x32));
    obj.write_to_file(&middle)?;
    let v = load_volume_from_path(src.path())?;
    let out = v.export_corrected_series(dest.path())?;
    let a = load_volume_from_path(&out)?;
    assert_eq!(a.data, v.data);
    assert_eq!(
        a.metadata.as_ref().expect("copy").slices[1].image_position_mm(),
        Some([12., 20., 30.])
    );
    assert!(v.metadata.as_ref().expect("source").slices[1]
        .image_position_mm()
        .is_none());
    let derived = DicomFile::open(out.join("slice_00001.dcm"))?;
    assert_eq!(
        derived.element(DicomTag::new(8, 0x16))?.to_str()?,
        "1.2.840.10008.5.1.4.1.1.4"
    );
    assert!(derived.element(DicomTag::new(0x28, 0x1053)).is_err());
    let mut full = v.clone();
    std::sync::Arc::make_mut(&mut full.data)[0] = 65535.;
    let saturated = load_volume_from_path(full.export_corrected_series(dest.path())?)?;
    assert_eq!(saturated.data, full.data);
    assert_eq!(
        saturated.metadata.as_ref().expect("copy").slices[0]
            .sop_class_uid
            .as_deref(),
        Some("1.2.840.10008.5.1.4.1.1.4")
    );
    full.padding.try_mark(1)?;
    assert_capture(&full, dest.path())?;
    let mut fractional = v.clone();
    std::sync::Arc::make_mut(&mut fractional.data)[0] = 0.25;
    let fallback = load_volume_from_path(fractional.export_corrected_series(dest.path())?)?;
    assert_eq!(
        fallback.metadata.as_ref().expect("copy").slices[0]
            .sop_class_uid
            .as_deref(),
        Some("1.2.840.10008.5.1.4.1.1.7")
    );
    assert!(derived
        .element(DicomTag::new(8, 0x2111))?
        .to_str()?
        .contains("inferred"));
    assert!(derived.element(DicomTag::new(8, 0x2112)).is_ok());
    assert!(DicomFile::open(middle)?
        .element(DicomTag::new(0x20, 0x32))
        .is_err());
    Ok(())
}

#[test]
fn corrected_ct_preserves_concentration_and_rejects_mixed_units() -> Result<()> {
    use ritk_io::format::dicom::DicomValueUnit;
    let src = tempfile::tempdir()?;
    let dest = tempfile::tempdir()?;
    fixtures::write_positioned_study(
        src.path(),
        "CT",
        fixtures::SERIES_UID,
        &fixtures::SAMPLES,
        (Some([1.5, 0.5]), true),
        [10, 12, 14],
        Some("2.25.918"),
    )?;
    let mut v = load_volume_from_path(src.path())?;
    for unit in [
        DicomValueUnit::MassConcentration,
        DicomValueUnit::Declared("EDW".into()),
    ] {
        for s in &mut v.metadata.as_mut().expect("metadata").slices {
            s.value_unit = unit.clone();
        }
        let a = load_volume_from_path(v.export_corrected_series(dest.path())?)?;
        assert_eq!(a.data, v.data);
        assert!(a
            .metadata
            .as_ref()
            .expect("copy")
            .slices
            .iter()
            .all(|s| s.value_unit == unit));
    }
    v.metadata.as_mut().expect("metadata").slices[1].value_unit = DicomValueUnit::Hounsfield;
    assert!(v.export_corrected_series(dest.path()).is_err());
    assert_eq!(dest.path().read_dir()?.count(), 2);
    Ok(())
}

#[test]
fn static_pet_requires_consistent_timing_and_keeps_frame_references() -> Result<()> {
    use ritk_io::format::dicom::DicomValueUnit;
    use ritk_io::{DicomObjectNode, DicomTag};
    const PET: &str = "1.2.840.10008.5.1.4.1.1.128";
    let src = tempfile::tempdir()?;
    let dest = tempfile::tempdir()?;
    fixtures::write_positioned_study(
        src.path(),
        "PT",
        fixtures::SERIES_UID,
        &fixtures::SAMPLES,
        (Some([1.5, 0.5]), true),
        [10, 12, 14],
        Some("2.25.918"),
    )?;
    let mut v = load_volume_from_path(src.path())?;
    for x in std::sync::Arc::make_mut(&mut v.data) {
        *x += 30.;
    }
    let m = v.metadata.as_mut().expect("metadata");
    m.pet_pixels_in_bq_per_ml = true;
    for (i, s) in m.slices.iter_mut().enumerate() {
        s.sop_class_uid = Some(PET.try_into().expect("uid"));
        s.value_unit = DicomValueUnit::ActivityConcentration;
        for (g, e, vr, text) in [
            (8, 0x21, "DA", "20250101"),
            (8, 0x31, "TM", "130000"),
            (8, 0x22, "DA", "20250101"),
            (8, 0x32, "TM", "130000"),
            (0x18, 0x1242, "IS", "120000"),
            (0x54, 0x1000, "CS", r"STATIC\IMAGE"),
            (0x54, 0x1002, "CS", "EMISSION"),
            (0x54, 0x1102, "CS", "NONE"),
            (0x54, 0x1300, "DS", ["0", "100", "200"][i]),
        ] {
            s.preservation
                .object
                .insert(DicomObjectNode::text(DicomTag::new(g, e), vr, text));
        }
    }
    let mut copy = load_volume_from_path(v.export_corrected_series(dest.path())?)?;
    assert_eq!(copy.data, v.data);
    let mut conflict = copy.clone();
    conflict.metadata.as_mut().expect("metadata").slices[1]
        .preservation
        .object
        .insert(DicomObjectNode::text(
            DicomTag::new(0x54, 0x1321),
            "DS",
            "1.2",
        ));
    assert_capture(&conflict, dest.path())?;
    let meta = copy.metadata.as_mut().expect("copy");
    assert_eq!(meta.slices[0].sop_class_uid.as_deref(), Some(PET));
    assert_eq!(
        meta.slices[1]
            .preservation
            .object
            .get(DicomTag::new(0x54, 0x1300))
            .expect("frame time")
            .value
            .as_text(),
        Some("100")
    );
    meta.slices[1]
        .preservation
        .object
        .insert(DicomObjectNode::text(
            DicomTag::new(8, 0x31),
            "TM",
            "140000",
        ));
    let fallback = load_volume_from_path(copy.export_corrected_series(dest.path())?)?;
    assert_eq!(
        fallback.metadata.as_ref().expect("fallback").slices[0]
            .sop_class_uid
            .as_deref(),
        Some("1.2.840.10008.5.1.4.1.1.7")
    );
    Ok(())
}

fn assert_capture(v: &crate::LoadedVolume, dest: &std::path::Path) -> Result<()> {
    let a = load_volume_from_path(v.export_corrected_series(dest)?)?;
    assert!(a
        .metadata
        .as_ref()
        .expect("copy")
        .slices
        .iter()
        .all(|s| s.sop_class_uid.as_deref() == Some("1.2.840.10008.5.1.4.1.1.7")));
    Ok(())
}
