//! Classic MR series with repeated positions must establish one stack before reconstruction.
use super::fixtures::{image_instance, SERIES};
use crate::{
    decode_dicom_series, scan_dicom_files, scan_dicom_part10_bytes, scan_dicom_path,
    DicomReadBudget, DicomStudyCatalog, DicomTag, SliceSpacingError,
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

fn write_repeated_positions(
    root: &std::path::Path,
    tag: DicomTag,
    stacks: u16,
    planes: u16,
    pitch: u16,
) -> Result<()> {
    for z in 0..planes {
        for stack in 1..=stacks {
            let id = z * stacks + stack;
            let bytes = image_instance(
                Some(SERIES),
                id,
                id,
                "1.2.840.10008.5.1.4.1.1.4",
                "MR",
                [10, 20, z * pitch],
                Some((tag, stack)),
            );
            std::fs::write(root.join(format!("IM{id}")), bytes)?;
        }
    }
    Ok(())
}

#[test]
fn catalog_splits_echo_phase_and_acquisition_stacks_before_spacing() -> Result<()> {
    for (tag, qualifier) in [
        (DicomTag::new(0x0018, 0x0086), "echo"),
        (DicomTag::new(0x0020, 0x0100), "phase"),
        (DicomTag::new(0x0020, 0x0012), "acquisition"),
    ] {
        let root = tempfile::tempdir()?;
        write_repeated_positions(root.path(), tag, 2, 3, 5)?;
        let catalog = DicomStudyCatalog::scan(root.path())?;
        assert_eq!(catalog.series().len(), 2, "{qualifier}");
        let ambiguous = catalog
            .select(SERIES)
            .expect_err("two stacks share one Series Instance UID");
        assert!(
            ambiguous.to_string().contains("more than one"),
            "{ambiguous}"
        );
        let mut labels = Vec::new();
        for series in catalog.series() {
            let label = series.stack_qualifier().expect("split stack").to_owned();
            let decoded = decode_dicom_series(
                scan_dicom_files(&series.file_paths)?,
                &DicomReadBudget::DEFAULT,
            )?;
            assert_eq!(decoded.shape, [3, 2, 2], "{label}");
            assert_eq!(decoded.spacing.to_array()[0], 5.0, "{label}");
            let stack_index: u16 = label
                .rsplit(' ')
                .next()
                .expect("qualifier ends with the stack number")
                .parse()?;
            assert_eq!(decoded.volume[..4], [f32::from(stack_index); 4], "{label}");
            labels.push(label);
        }
        labels.sort();
        assert_eq!(labels, [format!("{qualifier} 1"), format!("{qualifier} 2")]);
    }
    Ok(())
}

#[test]
fn distinct_acquisition_numbers_at_distinct_positions_stay_one_series() -> Result<()> {
    let root = tempfile::tempdir()?;
    for plane in 0..6_u16 {
        let bytes = image_instance(
            Some(SERIES),
            plane + 1,
            plane + 1,
            "1.2.840.10008.5.1.4.1.1.2",
            "CT",
            [0, 0, plane * 5],
            Some((DicomTag::new(0x0020, 0x0012), 1 + plane)),
        );
        std::fs::write(root.path().join(format!("IM{plane}")), bytes)?;
    }
    let catalog = DicomStudyCatalog::scan(root.path())?;
    assert_eq!(catalog.series().len(), 1);
    assert!(catalog.select(SERIES).is_ok());
    Ok(())
}

#[test]
fn catalog_splits_diffusion_b_value_and_direction_before_spacing() -> Result<()> {
    use super::fixtures::{image_instance_with_diffusion, DiffusionStack};
    let root = tempfile::tempdir()?;
    for (index, (b_value, direction)) in [
        (0.0, [1.0, 0.0, 0.0]),
        (1000.0, [1.0, 0.0, 0.0]),
        (1000.0, [0.0, 1.0, 0.0]),
    ]
    .into_iter()
    .enumerate()
    {
        for plane in 1..=3_u16 {
            let id = u16::try_from(index).expect("stack index") * 3 + plane;
            let bytes = image_instance_with_diffusion(
                Some(SERIES),
                id,
                u16::try_from(index).expect("pixel") + 1,
                "1.2.840.10008.5.1.4.1.1.4",
                "MR",
                [10, 20, plane * 5],
                None,
                Some(DiffusionStack { b_value, direction }),
            );
            std::fs::write(root.path().join(format!("IM{id}")), bytes)?;
        }
    }
    let catalog = DicomStudyCatalog::scan(root.path())?;
    assert_eq!(catalog.series().len(), 3);
    let mut labels = catalog
        .series()
        .iter()
        .map(|series| {
            series
                .stack_qualifier()
                .expect("diffusion stack")
                .to_owned()
        })
        .collect::<Vec<_>>();
    labels.sort();
    assert_eq!(
        labels,
        [
            "b 0 · direction 1,0,0".to_owned(),
            "b 1000 · direction 0,1,0".to_owned(),
            "b 1000 · direction 1,0,0".to_owned(),
        ]
    );
    for series in catalog.series() {
        let decoded = decode_dicom_series(
            scan_dicom_files(&series.file_paths)?,
            &DicomReadBudget::DEFAULT,
        )?;
        assert_eq!(decoded.shape, [3, 2, 2]);
        assert_eq!(decoded.spacing.to_array()[0], 5.0);
    }
    Ok(())
}

#[test]
fn identical_stack_keys_still_reject_coincident_planes() -> Result<()> {
    let root = tempfile::tempdir()?;
    let tag = DicomTag::new(0x0018, 0x0086);
    for number in [1_u16, 2] {
        let bytes = image_instance(
            Some(SERIES),
            number,
            number,
            "1.2.840.10008.5.1.4.1.1.4",
            "MR",
            [10, 20, 0],
            Some((tag, 1)),
        );
        std::fs::write(root.path().join(format!("IM{number}")), bytes)?;
    }
    let catalog = DicomStudyCatalog::scan(root.path())?;
    assert_eq!(catalog.series().len(), 1);
    assert_eq!(catalog.series()[0].stack_qualifier(), None);
    let error = scan_dicom_files(&catalog.series()[0].file_paths).expect_err("duplicate plane");
    assert!(matches!(
        error.downcast_ref::<SliceSpacingError>(),
        Some(SliceSpacingError::Coincident { .. })
    ));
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
