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
        assert!(selected.metadata.slice_sources.is_none());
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

#[test]
fn missing_planes_keep_sorted_sop_references_after_resampling() -> Result<()> {
    use crate::SliceSource::{Acquired, Interpolated};
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let files = tracing::info_span!("arrange").in_scope(|| {
        [6, 1, 5, 0, 2].map(|z| {
            image_instance(
                Some(SERIES),
                z + 1,
                3 * z,
                "1.2.840.10008.5.1.4.1.1.4",
                "MR",
                [10, 20, 5 * z],
                None,
            )
        })
    });
    let decoded = tracing::info_span!("act").in_scope(|| -> Result<_> {
        let named: Vec<_> = files.iter().map(|b| ("slice", b.as_slice())).collect();
        decode_dicom_series(scan_dicom_part10_bytes(&named)?, &DicomReadBudget::DEFAULT)
    })?;
    let _assert = tracing::info_span!("assert").entered();
    assert_eq!(decoded.shape, [7, 2, 2]);
    assert_eq!(decoded.metadata.spacing_mm(), [5.0, 0.5, 0.5]);
    assert_eq!(
        decoded.metadata.slice_sources.as_deref(),
        Some(
            [
                Acquired(0),
                Acquired(1),
                Acquired(2),
                Interpolated { lower: 2, upper: 3 },
                Interpolated { lower: 2, upper: 3 },
                Acquired(3),
                Acquired(4)
            ]
            .as_slice()
        )
    );
    for (z, frame) in decoded.volume.chunks_exact(4).enumerate() {
        assert_eq!(frame, [3.0 * z as f32; 4]);
    }
    assert_eq!(
        decoded.metadata.slices[3].sop_instance_uid.as_deref(),
        Some("2.25.74001.6")
    );
    Ok(())
}

#[test]
fn submicrometre_repeat_in_otherwise_regular_stack_is_ambiguous() {
    let positions = [0., 5., 10., 10.00005, 15.];
    let err = super::super::super::geometry::analyze_slice_spacing(&positions)
        .expect_err("near-coincident plane");
    assert_eq!(
        err,
        SliceSpacingError::Coincident {
            first: 2,
            second: 3
        }
    );
}

#[test]
fn decimal_grid_roundoff_preserves_the_acquired_source() {
    let mut sources = Vec::new();
    let pixels = super::super::super::geometry::resample_frames_with_provenance(
        &[0., 1., 3., 4.],
        1,
        &[0.0, 0.1, 0.3, 0.4],
        0.1,
        |source| sources.push(source),
    );
    assert_eq!(pixels, [0., 1., 2., 3., 4.]);
    assert_eq!(sources[3], crate::SliceSource::Acquired(2));
}
