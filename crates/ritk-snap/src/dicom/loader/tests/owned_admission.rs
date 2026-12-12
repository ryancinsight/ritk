//! Additional format dispatch through the ownership-moving browser loader.

use super::super::dicom_load::load_volume_from_borrowed_series;
use super::fixtures;
use anyhow::{Context, Result};
use tracing_subscriber::fmt::format::FmtSpan;

fn trace_scope() -> tracing::subscriber::DefaultGuard {
    tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_span_events(FmtSpan::FULL)
            .with_test_writer()
            .finish(),
    )
}

#[test]
fn owned_admission_dispatches_direct_rgb_without_consuming_catalog_bytes() -> Result<()> {
    let _trace = trace_scope();
    let (scan, original) = tracing::info_span!("arrange").in_scope(|| -> Result<_> {
        let directory = tempfile::tempdir()?;
        let (name, bytes) = fixtures::write_color_frames(directory.path(), 1)?;
        let scan =
            ritk_io::scan_dicom_part10_catalog_owned([(name, bytes.clone().into_boxed_slice())])?
                .pop()
                .context("RGB catalog entry")?;
        Ok((scan, bytes))
    })?;
    let loaded = tracing::info_span!("act").in_scope(|| load_volume_from_borrowed_series(&scan))?;
    tracing::info_span!("assert").in_scope(|| {
        assert_eq!(loaded.channels, 3);
        assert_eq!(loaded.shape, [1, 2, 2]);
        assert_eq!(
            loaded.data.as_slice(),
            &[255., 0., 0., 0., 255., 0., 0., 0., 255., 255., 255., 255.]
        );
        assert_eq!(loaded.origin, [1.0, 2.0, 3.0]);
        assert!(loaded.metadata.as_ref().expect("metadata").slices[0]
            .part10_bytes
            .is_none());
        assert_eq!(
            scan.metadata.slices[0].part10_bytes.as_deref(),
            Some(original.as_slice())
        );
    });
    Ok(())
}

#[test]
fn owned_admission_dispatches_enhanced_pet_concatenation_and_keeps_all_gates() -> Result<()> {
    let _trace = trace_scope();
    let scan = tracing::info_span!("arrange").in_scope(|| -> Result<_> {
        let directory = tempfile::tempdir()?;
        let [first, last] = ritk_io::write_dynamic_gated_pet_concatenation(directory.path());
        let first = std::fs::read(first)?.into_boxed_slice();
        let last = std::fs::read(last)?.into_boxed_slice();
        ritk_io::scan_dicom_part10_catalog_owned([
            ("second.dcm".into(), last),
            ("first.dcm".into(), first),
        ])?
        .pop()
        .context("PET catalog entry")
    })?;
    let mut volume =
        tracing::info_span!("act").in_scope(|| load_volume_from_borrowed_series(&scan))?;
    tracing::info_span!("assert").in_scope(|| -> Result<()> {
        assert_eq!(volume.shape, [2, 1, 1]);
        let metadata = volume.metadata.as_ref().context("PET metadata retained")?;
        let gate = metadata
            .enhanced_pet_selection
            .as_ref()
            .context("PET gate selection")?;
        assert_eq!(gate.volumes().len(), 4);
        assert!(metadata
            .slices
            .iter()
            .all(|slice| slice.part10_bytes.is_none()));
        assert_eq!(scan.metadata.slices.len(), 2);
        assert!(scan
            .metadata
            .slices
            .iter()
            .all(|slice| slice.part10_bytes.is_some()));
        volume
            .select_enhanced_pet_volume(3)
            .context("last gate selectable")?;
        assert_eq!(volume.data.as_slice(), &[2., 3.]);
        Ok(())
    })?;
    Ok(())
}
