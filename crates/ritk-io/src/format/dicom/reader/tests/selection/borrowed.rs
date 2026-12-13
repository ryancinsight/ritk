//! Owned and reusable scans share the same scalar reconstruction and geometry.

use super::fixtures::{instance, OTHER, SERIES};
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
            use crate::SliceSource::{Acquired, Interpolated};
            let expected = resampled.then_some(vec![
                Acquired(0),
                Interpolated { lower: 1, upper: 2 },
                Acquired(2),
            ]);
            assert_eq!(borrowing.metadata.slice_sources, expected);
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

#[test]
fn owned_catalog_moves_exact_size_buffers_without_retaining_spare_capacity() -> Result<()> {
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let (offered, pointers) = tracing::info_span!("arrange").in_scope(|| {
        let first = instance(Some(SERIES), 1, 11);
        let mut workspace = Vec::with_capacity(first.len() + 4096);
        workspace.extend_from_slice(&first);
        assert!(workspace.capacity() > workspace.len());
        let first = workspace.into_boxed_slice();
        let other = instance(Some(OTHER), 2, 17).into_boxed_slice();
        let pointers = [(SERIES, first.as_ptr()), (OTHER, other.as_ptr())];
        (
            [
                (String::from("other"), other),
                (String::from("first"), first),
            ],
            pointers,
        )
    });
    let catalog =
        tracing::info_span!("act").in_scope(|| crate::scan_dicom_part10_catalog_owned(offered))?;
    tracing::info_span!("assert").in_scope(|| {
        assert_eq!(catalog.len(), pointers.len());
        for (uid, pointer) in pointers {
            let scan = catalog
                .iter()
                .find(|s| s.metadata.series_instance_uid.as_deref() == Some(uid))
                .expect("series");
            let [slice] = scan.metadata.slices.as_slice() else {
                panic!("one instance per series")
            };
            let retained = slice.part10_bytes.as_ref().expect("retained bytes");
            assert_eq!(retained.as_ptr(), pointer);
            assert_eq!(retained.capacity(), retained.len());
        }
    });
    Ok(())
}

#[test]
fn position_drift_without_tilt_tag_aligns_before_gap_interpolation() -> Result<()> {
    use super::fixtures::image_instance;
    use crate::SliceSource::{Interpolated, Rectified};
    let make = |n, value, y, z| {
        image_instance(
            Some(SERIES),
            n,
            value,
            "1.2.840.10008.5.1.4.1.1.2",
            "CT",
            [10, y, z],
            None,
        )
    };
    let (a, b, c) = (make(1, 10, 21, 0), make(2, 20, 20, 2), make(3, 40, 20, 6));
    let scan = scan_dicom_part10_bytes(&[("b", &b), ("c", &c), ("a", &a)])?;
    let aligned = decode_dicom_series_borrowed(&scan, &DicomReadBudget::DEFAULT)?;
    assert_eq!(aligned.shape, [3, 4, 2]);
    assert_eq!(aligned.origin.to_array(), [10., 20., 0.]);
    assert_eq!(aligned.spacing.to_array(), [3., 0.5, 0.5]);
    assert_eq!(aligned.volume[4], 10.);
    assert_eq!(aligned.volume[8], 25.);
    assert_eq!(aligned.padding.is_padding(0), Some(true));
    assert_eq!(aligned.padding.is_padding(4), Some(false));
    assert_eq!(aligned.padding.is_padding(12), Some(true));
    assert_eq!(
        aligned.metadata.slice_sources,
        Some(vec![
            Rectified(0),
            Interpolated { lower: 1, upper: 2 },
            Rectified(2)
        ])
    );
    assert_eq!(
        aligned.metadata.slices[0].image_position_mm(),
        Some([10., 21., 0.])
    );
    let owned = decode_dicom_series(scan, &DicomReadBudget::DEFAULT)?;
    assert_eq!(aligned.volume, owned.volume);
    assert_eq!(aligned.padding, owned.padding);
    Ok(())
}
