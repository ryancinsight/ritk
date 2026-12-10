//! Classic MR series with repeated positions must establish one stack before reconstruction.
use super::fixtures::{image_instance, SERIES};
use crate::{
    decode_dicom_series, scan_dicom_part10_bytes, scan_dicom_path, DicomReadBudget, DicomTag,
    SliceSpacingError,
};
use anyhow::Result;

#[test]
fn selected_mr_echo_or_phase_preserves_spacing_pixels_and_source_identity() -> Result<()> {
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    for (tag, count, pitch, planes) in [
        (DicomTag::new(0x0018, 0x0086), 2, 5, 20),
        (DicomTag::new(0x0020, 0x0100), 5, 3, 40),
    ] {
        let root = tempfile::tempdir()?;
        let files = tracing::info_span!("arrange").in_scope(|| -> Result<_> {
            let mut files = Vec::new();
            for z in (0..planes).rev() {
                for phase in 1..=count {
                    let id = z * count + phase;
                    let bytes = image_instance(
                        Some(SERIES),
                        id,
                        id,
                        "1.2.840.10008.5.1.4.1.1.4",
                        "MR",
                        [10, 20, z * pitch],
                        Some((tag, phase)),
                    );
                    let name = format!("IM{id}");
                    std::fs::write(root.path().join(&name), &bytes)?;
                    files.push((name, bytes));
                }
            }
            Ok(files)
        })?;
        let (mixed, selected) = tracing::info_span!("act").in_scope(|| -> Result<_> {
            let bytes: Vec<_> = files
                .iter()
                .map(|(n, b)| (n.as_str(), b.as_slice()))
                .collect();
            let mixed = scan_dicom_part10_bytes(&bytes).expect_err("mixed stacks");
            let selected = scan_dicom_path(root.path().join(format!("IM{count}")))?;
            Ok((
                mixed,
                decode_dicom_series(selected, &DicomReadBudget::DEFAULT)?,
            ))
        })?;
        let _assert = tracing::info_span!("assert").entered();
        assert!(matches!(
            mixed.downcast_ref::<SliceSpacingError>(),
            Some(SliceSpacingError::Coincident { .. })
        ));
        assert_eq!(selected.shape, [usize::from(planes), 2, 2]);
        assert_eq!(selected.spacing.to_array(), [f64::from(pitch), 0.5, 0.5]);
        for (z, (pixels, slice)) in selected
            .volume
            .chunks_exact(4)
            .zip(&selected.metadata.slices)
            .enumerate()
        {
            let id = (u16::try_from(z)? + 1) * count;
            assert_eq!(pixels, [f32::from(id); 4]);
            assert_eq!(
                slice.sop_instance_uid.as_deref(),
                Some(format!("2.25.74001.{id}").as_str())
            );
        }
    }
    Ok(())
}
