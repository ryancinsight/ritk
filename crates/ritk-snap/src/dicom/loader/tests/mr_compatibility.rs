//! Classic MR geometry regressions, including reversed instance numbering.
use super::super::{load_dicom_series_from_named_bytes, load_volume_from_path};
use super::fixtures::{write_study, SAMPLES, SERIES_UID};
use anyhow::Result;
use ritk_dicom::{dataset::DicomFile, DicomTag};

#[test]
fn missing_mr_position_keeps_source_identity_and_disables_depth() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let files = write_study(dir.path(), "MR", SERIES_UID, &SAMPLES)?;
    let path = dir.path().join(&files[1].0);
    let mut obj = DicomFile::open(&path)?;
    obj.remove_element(DicomTag::new(0x20, 0x32));
    obj.write_to_file(&path)?;
    let bytes = std::fs::read(path)?;
    let named = files
        .iter()
        .map(|(name, data)| {
            (
                name.clone(),
                if name == &files[1].0 {
                    bytes.as_slice()
                } else {
                    data.as_slice()
                },
            )
        })
        .collect::<Vec<_>>();
    for v in [
        load_volume_from_path(dir.path())?,
        load_dicom_series_from_named_bytes(&named)?,
    ] {
        assert_eq!(
            v.data.as_slice(),
            super::fixtures::displayed_samples(&SAMPLES)
        );
        assert_eq!(v.spacing[0], 2.);
        let meta = v.metadata.as_ref().expect("source");
        assert!(meta.slices[1].image_position_patient.is_none());
        assert!(v.measurement_slice_spacing().is_none());
        assert!(v.measurement_pixel_spacing().is_some());
        assert!(v.load_status(String::new()).contains("order inferred"));
    }
    Ok(())
}

#[test]
fn relative_location_calibrates_against_reversed_patient_positions() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let files = write_study(dir.path(), "MR", SERIES_UID, &SAMPLES)?;
    for (i, (name, _)) in files.iter().enumerate() {
        let path = dir.path().join(name);
        let mut obj = DicomFile::open(&path)?;
        obj.remove_element(DicomTag::new(0x20, 0x13));
        if i == 1 {
            obj.remove_element(DicomTag::new(0x20, 0x32));
        }
        obj.put_value(
            DicomTag::new(0x20, 0x1041),
            ritk_dicom::dataset::VR::DS,
            (100 + 2 * i).to_string(),
        );
        obj.write_to_file(&path)?;
    }
    let tree = super::super::scan_folder_for_series(dir.path())?;
    assert_eq!(tree.total_series(), 1);
    let volume = load_volume_from_path(dir.path())?;
    assert_eq!(
        volume.data.as_slice(),
        super::fixtures::displayed_samples(&SAMPLES)
    );
    assert_eq!(volume.origin, super::fixtures::ORIGIN);
    assert!(volume.measurement_slice_spacing().is_none());
    Ok(())
}

#[test]
fn ambiguous_partial_positions_remain_individually_selectable() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let files = write_study(dir.path(), "MR", SERIES_UID, &SAMPLES)?;
    let mut owned = Vec::new();
    for (i, (name, _)) in files.into_iter().enumerate() {
        let path = dir.path().join(&name);
        let mut obj = DicomFile::open(&path)?;
        obj.remove_element(DicomTag::new(0x20, 0x13));
        if i == 1 {
            obj.remove_element(DicomTag::new(0x20, 0x32));
        }
        obj.write_to_file(&path)?;
        owned.push((name, std::fs::read(path)?.into_boxed_slice()));
    }
    let tree = super::super::scan_folder_for_series(dir.path())?;
    let scans = ritk_io::scan_dicom_import_catalog_owned(owned)?;
    assert_eq!(tree.total_series(), 3);
    assert_eq!(scans.len(), 3);
    for entry in tree.iter_series() {
        let v = super::super::load_volume_from_series_info(&entry.acquisition)?;
        assert_eq!(v.shape[0], 1);
        assert!(v
            .load_status(String::new())
            .contains("uncertain MR position"));
    }
    for scan in scans {
        assert_eq!(scan.num_slices, 1);
    }
    Ok(())
}
