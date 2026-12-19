//! The stored conversion admits exactly representable header values.
use super::*;

fn series_with_header(spacing: [f64; 3], origin: [f64; 3], slope: f64) -> StoredSeries {
    single_volume(volume(
        SHAPE,
        SampleBuffer::from_samples(i16_values()),
        ImageMetadata::new(
            Point::new(origin),
            Spacing::new(spacing),
            file_axes_direction(),
        ),
        IntensityCalibration::Linear(LinearCalibration::new(slope, 0.0).expect("finite slope")),
    ))
}

#[test]
fn stored_scale_rejects_rounding_before_writing_any_file() -> anyhow::Result<()> {
    // binary32 has 24 significant bits. This value lies halfway between 1
    // and its successor. Both adjacent binary64 values also round on write.
    let tie = 1.0 + 2_f64.powi(-24);
    let directory = tempdir()?;
    let header_path = directory.path().join("preserved.hdr");
    let original = i16_document(i16_values(), b"original".to_vec());
    write_analyze_stored(&header_path, &original)?;
    let read_all = || -> std::io::Result<Vec<Vec<u8>>> {
        ["hdr", "img", "mat"]
            .iter()
            .map(|extension| std::fs::read(header_path.with_extension(extension)))
            .collect()
    };
    let originals = read_all()?;

    for input in [tie.next_down(), tie, tie.next_up()] {
        let document = AnalyzeStoredSeries {
            series: series_with_header([1.0; 3], [0.0; 3], -input),
            description: b"replacement".to_vec(),
        };
        let error =
            write_analyze_stored(&header_path, &document).expect_err("the scale would change");
        let AnalyzeStoredSeriesError::Preparation(ConversionPrepareError::Target {
            source: AnalyzeStoredSeriesRejection::HeaderEncoding(cause),
            ..
        }) = error
        else {
            panic!("expected header encoding loss, got {error}");
        };
        assert!(cause.to_string().contains("scale"), "{cause}");
        assert_eq!(read_all()?, originals);
    }
    Ok(())
}

/// Spacing beyond binary32 and an origin between voxels round-trip exactly
/// through the SPM `.mat` sidecar, while the header keeps the nearest values
/// (issue #1670).
#[test]
fn the_sidecar_carries_what_the_header_rounds() -> anyhow::Result<()> {
    let tie = 1.0 + 2_f64.powi(-24);
    let directory = tempdir()?;
    let path = directory.path().join("off-grid.hdr");
    for (spacing, origin) in [
        ([1.0, tie, 2.0], [0.0; 3]),
        ([1.0; 3], [0.0, -tie, 2.0]),
        ([3.0, 2.0, 1.5], [-0.4, -10.3, 5.25]),
    ] {
        let document = AnalyzeStoredSeries::from_stored_series(
            "test",
            series_with_header(spacing, origin, 1.0),
            Vec::new(),
            [],
        )?;
        write_analyze_stored(&path, &document)?;
        let restored = read_analyze_stored(&path)?;
        let metadata = restored.series().volumes()[0].metadata();
        assert_eq!(metadata.spacing().to_array(), spacing);
        assert_eq!(metadata.origin().to_array(), origin);
        assert_eq!(metadata.direction(), &file_axes_direction());
    }

    // The last header rounds [-0.4, -10.3, 5.25] mm at [1.5, 2, 3] mm file
    // spacing to originator [1, 6, -1], voxel 0 at [0, -10, 6] mm.
    std::fs::remove_file(path.with_extension("mat"))?;
    let header_only = read_analyze_stored(&path)?;
    let metadata = header_only.series().volumes()[0].metadata();
    assert_eq!(metadata.origin().to_array(), [0.0, -10.0, 6.0]);
    Ok(())
}

#[test]
fn exact_header_lattice_preserves_scale_spacing_and_origin() -> anyhow::Result<()> {
    let directory = tempdir()?;
    let path = directory.path().join("exact.hdr");
    let step = f64::from(1.0_f32.next_up());
    let spacing = [0.5, 2.0, step];
    let origin = [step * f64::from(i16::MAX), -6.0, 1.0];
    let series = series_with_header(spacing, origin, -step);
    let expected = series.volumes()[0].calibration().clone();
    let document = AnalyzeStoredSeries::from_stored_series("test", series, Vec::new(), [])?;
    write_analyze_stored(&path, &document)?;
    let restored = read_analyze_stored(&path)?;
    let actual = &restored.series().volumes()[0];
    assert_eq!(actual.metadata().spacing().to_array(), spacing);
    assert_eq!(actual.metadata().origin().to_array(), origin);
    assert_eq!(actual.calibration(), &expected);
    Ok(())
}
