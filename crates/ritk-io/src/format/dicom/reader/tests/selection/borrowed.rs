//! Owned and reusable scans share the same scalar reconstruction and geometry.

use super::fixtures::{instance, SERIES};
use crate::{
    decode_dicom_series, decode_dicom_series_borrowed, scan_dicom_part10_bytes, DicomReadBudget,
};
use anyhow::Result;

#[test]
fn borrowed_reconstruction_matches_owned_uniform_and_interpolated_samples() -> Result<()> {
    let _guard = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    for (last, spacing, expected, resampled) in [
        (3, 2.0, [11.0, 13.0, 15.0], false),
        (4, 3.0, [11.0, 14.0, 17.0], true),
    ] {
        let (scan, last_bytes) =
            tracing::info_span!("arrange", last).in_scope(|| -> Result<_> {
                let first = instance(Some(SERIES), 1, 11);
                let middle = instance(Some(SERIES), 2, 13);
                let last_bytes = instance(Some(SERIES), last, 9 + 2 * last);
                let scan =
                    scan_dicom_part10_bytes(&[("c", &last_bytes), ("a", &first), ("b", &middle)])?;
                Ok((scan, last_bytes))
            })?;
        let (borrowing, owning) = tracing::info_span!("act", last).in_scope(|| -> Result<_> {
            let budget = &DicomReadBudget::DEFAULT;
            Ok((
                decode_dicom_series_borrowed(&scan, budget)?,
                decode_dicom_series(scan.clone(), budget)?,
            ))
        })?;
        tracing::info_span!("assert", last).in_scope(|| {
            assert_eq!(borrowing.volume, expected.map(|value| [value; 4]).concat());
            assert_eq!(borrowing.volume, owning.volume);
            assert_eq!(borrowing.shape, [3, 2, 2]);
            assert_eq!(borrowing.spacing.to_array(), [spacing, 0.5, 0.5]);
            assert_eq!(borrowing.origin.to_array(), [10.0, 20.0, 2.0]);
            assert_eq!(borrowing.resampled_slice_grid, resampled);
            assert_eq!(borrowing.direction, owning.direction);
            assert_eq!(borrowing.metadata, owning.metadata);
            assert!(borrowing
                .metadata
                .slices
                .iter()
                .all(|s| s.part10_bytes.is_none()));
            assert_eq!(
                scan.metadata.slices[2].part10_bytes.as_deref(),
                Some(last_bytes.as_slice())
            );
        });
    }
    Ok(())
}
