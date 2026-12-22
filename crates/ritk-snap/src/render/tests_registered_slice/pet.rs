//! Registered PET display and source admission regressions.

use super::*;

// Use a known reference-grid landmark to exercise source-qualified PET
// presentation without modifying any admitted workspace bytes.
#[test]
fn registered_secondary_suv_uses_qualified_units_and_preserves_geometry() -> Result<()> {
    use ritk_io::format::dicom::{DicomValueUnit, SuvNormalization};
    use ritk_io::{DicomReadMetadata, DicomSliceMetadata};

    let root = tempfile::tempdir()?;
    let path = root.path().join("workspace.json");
    save_to_file(&fixture(&path)?, &path)?;
    let mut viewer = RegisteredViewer::open(&path)?;
    let mut pet = viewer.volume(1).context("secondary")?.clone();
    pet.modality = Some(ritk_io::literal_arraystring::<16>("PT"));
    assert!(secondary_suv(&pet).is_none());
    assert_eq!(
        viewer.sample_suvbw(RegisteredImage::Secondary(0), [1, 2, 3])?,
        None
    );
    let mut metadata = DicomReadMetadata::default();
    metadata.slices.push(DicomSliceMetadata {
        value_unit: DicomValueUnit::StandardizedUptake(SuvNormalization::BodyWeight),
        ..DicomSliceMetadata::default()
    });
    pet.metadata = Some(Box::new(metadata));
    let suv = secondary_suv(&pet).context("qualified PET metadata")?;
    assert_eq!(suv.apply(&pet, [2, 1, 1], 2.5), Some(2.5));
    pet.modality = Some(ritk_io::literal_arraystring::<16>("CT"));
    assert!(secondary_suv(&pet).is_none());

    // Configure just the prepared display state for the existing synthetic
    // secondary acquisition. Its transform and raw samples remain unchanged.
    viewer.images[1].suv = Some(suv);
    viewer.images[1].window = suv_window();
    assert!(viewer.image_uses_suv(1));
    assert!(!viewer.image_uses_suv(0));
    assert_eq!(
        viewer.sample_suvbw(RegisteredImage::Secondary(0), [1, 2, 3])?,
        Some(172.)
    );
    assert_eq!(
        viewer.sample_suvbw(RegisteredImage::Secondary(0), [1, 0, 0])?,
        None
    );
    assert!(viewer.image_name(1).context("name")?.contains("SUVbw"));
    let primary = RegisteredViewport {
        labels_visible: false,
        ..RegisteredViewport::default()
    };
    viewer.set_viewport(0, primary)?;
    viewer.set_viewport(
        1,
        RegisteredViewport {
            base: RegisteredImage::Secondary(0),
            ..primary
        },
    )?;
    viewer.set_viewport(
        2,
        RegisteredViewport {
            overlay: Some(RegisteredImage::Secondary(0)),
            opacity: 1.0,
            ..primary
        },
    )?;
    let window = WindowLevel::new(-970., 60.);
    let map = NamedColorMap::Grayscale;
    let ct = viewer.render(0, 0, 1, window, map)?;
    let pt = viewer.render(1, 0, 1, window, map)?;
    let fused = viewer.render(2, 0, 1, window, map)?;
    assert_eq!(viewer.display_window(1, window)?, suv_window());
    assert_eq!(viewer.display_window(0, window)?, window);
    assert_eq!(pt.size(), ct.size());
    assert_eq!(fused.size(), ct.size());
    let target = (2 * 5 + 3) * 4;
    let expected = map_display_value(
        172.,
        GrayscalePresentation::default(),
        suv_window(),
        NamedColorMap::Hot,
    );
    assert_eq!(&pt.pixels()[target..target + 4], &expected);
    assert_eq!(&fused.pixels()[target..target + 4], &expected);
    assert_eq!(&fused.pixels()[..4], &ct.pixels()[..4]);
    assert_eq!(
        viewer.workspace().labels().label_at([1, 2, 3]),
        LabelId(16_777_217)
    );
    Ok(())
}

// Source-level regression: admit real synthetic Part 10 PET instances rather
// than injecting a prepared display transform into a NIfTI-backed viewer.
#[test]
fn registered_secondary_suv_admits_classic_pet_from_part10() -> Result<()> {
    let root = tempfile::tempdir()?;
    let path = root.path().join("workspace.json");
    let snapshot = crate::session::workspace::tests::pet::classic_pet(&path)?;
    save_to_file(&snapshot, &path)?;
    let mut viewer = RegisteredViewer::open(&path)?;
    assert!(viewer.image_uses_suv(1));
    assert_eq!(viewer.workspace().secondary()[0].pixel_at(1, 0, 2), 2.5);
    let pt = RegisteredImage::Secondary(0);
    let native: Vec<_> = viewer.native_suvbw_box(pt, [1, 0, 1], [2, 2, 3])?.collect();
    assert_eq!(
        native,
        vec![
            ([1, 0, 1], Some(2.25)),
            ([1, 0, 2], Some(2.5)),
            ([1, 1, 1], Some(3.25)),
            ([1, 1, 2], Some(3.5)),
        ]
    );
    assert_eq!(
        viewer
            .native_suvbw_box(pt, [0, 0, 0], [1, 1, 2])?
            .collect::<Vec<_>>(),
        vec![([0, 0, 0], None), ([0, 0, 1], Some(0.25))]
    );
    assert_eq!(viewer.native_suvbw_box(pt, [0; 3], [3, 2, 4])?.count(), 24);
    let summary = viewer.native_suvbw_box_summary(pt, [1, 0, 1], [2, 2, 3])?;
    assert_eq!(summary.count, 4);
    assert_eq!(summary.excluded, 0);
    assert_eq!(summary.mean, 2.875);
    assert_eq!(summary.min, 2.25);
    assert_eq!(summary.max, 3.5);
    assert!((summary.standard_deviation - 0.265625_f64.sqrt()).abs() < 1e-12);
    let partial = viewer.native_suvbw_box_summary(pt, [0; 3], [1, 1, 2])?;
    assert_eq!(partial.count, 1);
    assert_eq!(partial.excluded, 1);
    assert_eq!(partial.mean, 0.25);
    assert_eq!(partial.standard_deviation, 0.0);
    let excluded = viewer.native_suvbw_box_summary(pt, [0; 3], [1; 3])?;
    assert_eq!(excluded.count, 0);
    assert_eq!(excluded.excluded, 1);
    assert!(excluded.mean.is_nan());
    assert!(excluded.min.is_nan());
    assert!(viewer.native_suvbw_box_summary(pt, [0; 3], [0; 3]).is_err());
    assert!(viewer.native_suvbw_box(pt, [0; 3], [0, 1, 1]).is_err());
    assert!(viewer.native_suvbw_box(pt, [0; 3], [4, 2, 4]).is_err());
    assert!(viewer
        .native_suvbw_box(pt, [usize::MAX, 0, 0], [3, 2, 4])
        .is_err());
    assert!(viewer
        .native_suvbw_box(RegisteredImage::Primary, [0; 3], [1; 3])
        .is_err());
    assert_eq!(viewer.sample_suvbw(pt, [1, 0, 1])?, Some(2.25));
    assert_eq!(viewer.sample_suvbw(pt, [1, 0, 2])?, Some(2.5));
    assert_eq!(viewer.sample_suvbw(pt, [1, 0, 4])?, None);
    assert_eq!(
        viewer.sample_suvbw(RegisteredImage::Primary, [1, 0, 2])?,
        None
    );
    assert!(viewer.sample_suvbw(pt, [usize::MAX, 0, 0]).is_err());
    assert!(viewer
        .sample_suvbw(RegisteredImage::Secondary(usize::MAX), [1, 0, 2])
        .is_err());
    viewer.set_viewport(
        0,
        RegisteredViewport {
            base: RegisteredImage::Secondary(0),
            labels_visible: false,
            ..RegisteredViewport::default()
        },
    )?;
    let image = viewer.render(
        0,
        0,
        1,
        WindowLevel::new(-970., 60.),
        NamedColorMap::Grayscale,
    )?;
    assert_eq!(image.size(), [5, 4]);
    for (column, suv) in [(1, 2.25), (2, 2.5)] {
        let expected = map_display_value(
            suv,
            GrayscalePresentation::default(),
            suv_window(),
            NamedColorMap::Hot,
        );
        assert_eq!(&image.pixels()[column * 4..column * 4 + 4], &expected);
    }
    assert_ne!(&image.pixels()[4..8], &image.pixels()[8..12]);
    assert_eq!(viewer.sample_suvbw(pt, [1, 0, 2])?, Some(2.5));
    assert_eq!(&image.pixels()[4 * 4..5 * 4], &[0, 0, 0, 255]);
    assert_eq!(
        viewer.workspace().labels().label_at([1, 2, 3]),
        LabelId(16_777_217)
    );
    // Revision checks must still protect source-qualified PET admission.
    std::fs::write(root.path().join("pet-0.dcm"), b"modified")?;
    assert!(viewer.restore(&path).is_err());
    assert!(viewer.image_uses_suv(1));
    Ok(())
}

#[test]
fn registered_reference_suv_box_counts_native_centers_in_lps() -> Result<()> {
    let root = tempfile::tempdir()?;
    let path = root.path().join("workspace.json");
    let mut snapshot = crate::session::workspace::tests::pet::classic_pet(&path)?;
    save_to_file(&snapshot, &path)?;
    let viewer = RegisteredViewer::open(&path)?;
    let pt = RegisteredImage::Secondary(0);

    // Classic fixture: x = 10 + 0.5*x_index, y = 20 + 3*y_index,
    // z = 30 + 2*z_index; stored SUVbw is 0.25*(8*z + 4*y + x).
    let summary = viewer
        .reference_suvbw_box_summary(pt, [10.5, 20., 32.], [11.5, 24., 34.])?
        .context("four native centers")?;
    assert_eq!((summary.count, summary.excluded), (4, 0));
    assert_eq!((summary.min, summary.max, summary.mean), (2.25, 3.5, 2.875));
    assert!((summary.standard_deviation - 0.265625_f64.sqrt()).abs() < 1e-12);

    let padding = viewer
        .reference_suvbw_box_summary(pt, [10., 20., 30.], [10.5, 21., 31.])?
        .context("one padding center")?;
    assert_eq!((padding.count, padding.excluded), (0, 1));
    assert!(padding.mean.is_nan());
    assert!(viewer
        .reference_suvbw_box_summary(pt, [0.; 3], [1.; 3])?
        .is_none());
    assert!(viewer
        .reference_suvbw_box_summary(pt, [0.; 3], [0.; 3])
        .is_err());
    assert!(viewer
        .reference_suvbw_box_summary(pt, [f64::NAN, 0., 0.], [1.; 3])
        .is_err());
    assert!(viewer
        .reference_suvbw_box_summary(RegisteredImage::Primary, [0.; 3], [1.; 3])
        .is_err());

    // A 90-degree physical rotation and translation map the same centers
    // to x' = 100-y, y' = x-5, z' = z+7. The reference box has different
    // physical axes; source voxel counts and values must not change.
    snapshot
        .registered_workspace
        .as_mut()
        .context("registered graph")?
        .transforms[0]
        .matrix = [
        0., -1., 0., 100., 1., 0., 0., -5., 0., 0., 1., 7., 0., 0., 0., 1.,
    ];
    save_to_file(&snapshot, &path)?;
    let rotated = RegisteredViewer::open(&path)?;
    let summary = rotated
        .reference_suvbw_box_summary(pt, [76.5, 5.5, 39.], [80.5, 6.5, 41.])?
        .context("four transformed centers")?;
    assert_eq!((summary.count, summary.excluded), (4, 0));
    assert_eq!((summary.min, summary.max, summary.mean), (2.25, 3.5, 2.875));
    assert!((summary.standard_deviation - 0.265625_f64.sqrt()).abs() < 1e-12);
    Ok(())
}
