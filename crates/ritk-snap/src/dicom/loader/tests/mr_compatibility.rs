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
