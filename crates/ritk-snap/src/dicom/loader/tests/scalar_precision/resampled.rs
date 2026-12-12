//! Exact integer readout follows the acquired SOP through gap filling.
use super::*;
use crate::dicom::loader::load_dicom_series_from_named_bytes;
#[test]
fn reconstructed_grid_only_exposes_acquired_wide_samples() -> Result<()> {
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let base = 1_u64 << 60;
    let files = tracing::info_span!("arrange").in_scope(|| -> Result<_> {
        let mut files = Vec::new();
        for z in [6, 1, 5, 0, 2] {
            let mut file = object(
                64,
                Some((64, 0)),
                0x0010,
                VR::OW,
                (base + z).to_le_bytes().repeat(3),
            )?;
            file.remove_element(DicomTag::new(0x0028, 0x0008));
            file.put_value(DicomTag::new(0x0020, 0x0037), VR::DS, r"1\0\0\0\1\0");
            file.put_value(
                DicomTag::new(0x0020, 0x0032),
                VR::DS,
                format!(r"0\0\{}", z * 5),
            );
            let uid = format!("2.25.778800.{z}");
            file.put_value(DicomTag::new(0x0008, 0x0018), VR::UI, uid.clone());
            file.update_meta(|m| m.media_storage_sop_instance_uid = uid);
            let mut bytes = Vec::new();
            file.write_all(&mut bytes)?;
            files.push((format!("IM{z}"), bytes));
        }
        Ok(files)
    })?;
    let volume = tracing::info_span!("act").in_scope(|| {
        let views: Vec<_> = files
            .iter()
            .map(|(s, b)| (s.clone(), b.as_slice()))
            .collect();
        load_dicom_series_from_named_bytes(&views)
    })?;
    let _assert = tracing::info_span!("assert").entered();
    assert_eq!(volume.shape, [7, 1, 3]);
    for z in 0..7 {
        let expected =
            (![3, 4].contains(&z)).then_some(ritk_io::StoredScalar::Unsigned(base + z as u64));
        assert_eq!(volume.exact_stored_value([z, 0, 0]), expected);
        assert_eq!(
            volume.reconstructed_slice_label(0, z),
            [3, 4].contains(&z).then_some("Interpolated slice")
        );
    }
    Ok(())
}
