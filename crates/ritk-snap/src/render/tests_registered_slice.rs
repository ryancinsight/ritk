use super::*;
use crate::session::{save_to_file, workspace::tests::fixture};

#[test]
fn registered_viewports_preserve_landmarks_and_independent_layers() -> Result<()> {
    let root = tempfile::tempdir()?;
    let path = root.path().join("workspace.json");
    save_to_file(&fixture(&path)?, &path)?;
    let mut viewer = RegisteredViewer::open(&path)?;
    let window = WindowLevel::new(-970.0, 60.0);
    let map = NamedColorMap::Grayscale;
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
    let ct = viewer.render(0, 0, 1, window, map)?;
    let mr = viewer.render(1, 0, 1, window, map)?;
    let fused = viewer.render(2, 0, 1, window, map)?;
    assert_eq!(ct.size(), [5, 4]);
    assert_eq!(mr.size(), ct.size());
    assert_eq!(fused.size(), ct.size());
    // Independent physical landmarks from the fixture: CT [1,2,3] and
    // rotated/translated MR [2,1,1], never a normalized pixel-coordinate blend.
    let target = (2 * 5 + 3) * 4;
    let expect_ct = map_scalar_value(-967., GrayscalePresentation::default(), window, map);
    let expect_mr = map_scalar_value(
        172.,
        GrayscalePresentation::default(),
        viewer.images[1].window,
        map,
    );
    assert_eq!(&ct.pixels()[target..target + 4], &expect_ct);
    assert_eq!(&mr.pixels()[target..target + 4], &expect_mr);
    assert_eq!(&fused.pixels()[target..target + 4], &expect_mr);
    // CT row 0 maps outside the MR acquisition; never stretch edge voxels.
    assert_eq!(&fused.pixels()[..4], &ct.pixels()[..4]);
    assert_eq!(&mr.pixels()[..4], &[0, 0, 0, 255]);
    viewer.set_viewport(
        2,
        RegisteredViewport {
            opacity: 0.5,
            ..*viewer.viewport(2).context("pane")?
        },
    )?;
    let midpoint = viewer.render(2, 0, 1, window, map)?;
    let expected = (u32::from(expect_ct[0]) * 127 + u32::from(expect_mr[0]) * 128 + 127) / 255;
    assert_eq!(u32::from(midpoint.pixels()[target]), expected);
    viewer.set_viewport(
        2,
        RegisteredViewport {
            opacity: 0.0,
            ..*viewer.viewport(2).context("pane")?
        },
    )?;
    assert_eq!(viewer.render(2, 0, 1, window, map)?, ct);
    // Same exact canonical label visible in all three axis planes, no float cast.
    viewer.set_viewport(
        1,
        RegisteredViewport {
            labels_visible: true,
            label_opacity: 1.0,
            ..*viewer.viewport(1).context("pane")?
        },
    )?;
    for (axis, slice, row, col) in [(0, 1, 2, 3), (1, 2, 1, 3), (2, 3, 1, 2)] {
        let image = viewer.render(1, axis, slice, window, map)?;
        let offset = (row * image.size()[0] + col) * 4;
        assert_eq!(&image.pixels()[offset..offset + 4], &[255, 0, 0, 255]);
    }
    let full_label_view = *viewer.viewport(1).context("pane")?;
    viewer.set_viewport(
        1,
        RegisteredViewport {
            label_opacity: 0.5,
            ..full_label_view
        },
    )?;
    let half_label = viewer.render(1, 0, 1, window, map)?;
    let expected_red = (u32::from(expect_mr[0]) * 127 + 255 * 128 + 127) / 255;
    assert_eq!(u32::from(half_label.pixels()[target]), expected_red);
    viewer.set_viewport(
        1,
        RegisteredViewport {
            label_opacity: 0.0,
            ..full_label_view
        },
    )?;
    assert_eq!(viewer.render(1, 0, 1, window, map)?, mr);
    viewer.set_viewport(1, full_label_view)?;
    let avoid = viewer.render(1, 0, 0, window, map)?;
    assert_eq!(&avoid.pixels()[16..20], &[10, 20, 255, 255]);
    let (frame, transform) =
        viewer.render_frame(1, 1, 2, window, map, crate::ui::ViewTransform::default())?;
    assert_eq!(frame.display_spacing().values(), [2., 0.5]);
    assert!(transform.flip_v);
    assert_eq!(
        viewer.workspace().labels().label_at([1, 2, 3]),
        LabelId(16_777_217)
    );
    let saved = *viewer.viewport(1).context("pane")?;
    assert!(viewer
        .set_viewport(
            1,
            RegisteredViewport {
                opacity: f32::NAN,
                ..saved
            }
        )
        .is_err());
    assert!(viewer
        .set_viewport(
            1,
            RegisteredViewport {
                base: RegisteredImage::Secondary(usize::MAX),
                ..saved
            }
        )
        .is_err());
    assert_eq!(viewer.viewport(1), Some(&saved));
    assert!(viewer.render(1, 3, 0, window, map).is_err());
    assert!(viewer.render(1, 0, 99, window, map).is_err());
    // Failed new-subject admission leaves every active asset and setting intact.
    std::fs::remove_file(root.path().join("mr.nii.gz"))?;
    assert!(viewer.restore(&path).is_err());
    assert_eq!(viewer.viewport(1), Some(&saved));
    assert_eq!(
        viewer.workspace().labels().label_at([1, 2, 3]),
        LabelId(16_777_217)
    );
    Ok(())
}

// Frozen predecessor: same acquisition, geometry and palette, but computes
// patient coordinates for every reference voxel even for primary-only panes.
impl RegisteredViewer {
    fn render_predecessor(
        &self,
        pane: usize,
        axis: usize,
        slice: usize,
        primary_window: WindowLevel,
        primary_colormap: NamedColorMap,
    ) -> Result<RgbaImage> {
        let view = self.viewport(pane).context("unknown registered pane")?;
        let shape = self.workspace.primary().shape;
        let (width, height) = axis_slice_dimensions(shape, axis).context("invalid slice axis")?;
        ensure!(slice < shape[axis], "slice outside reference grid");
        let count = width.checked_mul(height).context("slice size overflow")?;
        ensure!(
            count <= metis_platform::framebuffer::MAX_PIXELS,
            "slice too large"
        );
        ensure!(
            primary_window.center.is_finite()
                && primary_window.width.is_finite()
                && primary_window.width > 0.0,
            "invalid display window"
        );
        let base = self.image_index(view.base)?;
        let overlay = view
            .overlay
            .map(|image| self.image_index(image))
            .transpose()?;
        let mut rgba = Vec::new();
        rgba.try_reserve_exact(count.checked_mul(4).context("RGBA size overflow")?)?;
        for row in 0..height {
            for col in 0..width {
                let voxel = map_view_row_col_to_voxel(axis, slice, row, col);
                let reference = self.images[0]
                    .affine
                    .voxel_to_patient(voxel.map(|v| v as f64));
                let mut pixel = self
                    .pixel(base, voxel, reference, primary_window, primary_colormap)?
                    .unwrap_or([0, 0, 0, 255]);
                if let Some(index) = overlay.filter(|_| view.opacity > 0.0)
                    && let Some(mut color) =
                        self.pixel(index, voxel, reference, primary_window, primary_colormap)?
                {
                    color[3] = (view.opacity * 255.0).round() as u8;
                    crate::presentation::compose_label_pixel(&mut pixel, color);
                }
                if view.labels_visible && view.label_opacity > 0.0 {
                    let id = self.workspace.labels().label_at(voxel);
                    if let Some(&color) = self.palette.get(&id) {
                        let mut color = color;
                        color[3] = (f32::from(color[3]) * view.label_opacity).round() as u8;
                        crate::presentation::compose_label_pixel(&mut pixel, color);
                    }
                }
                rgba.extend_from_slice(&pixel);
            }
        }
        Ok(RgbaImage::new([width, height], rgba))
    }
}

#[test]
fn registered_primary_mapping_matches_predecessor() -> Result<()> {
    let root = tempfile::tempdir()?;
    let path = root.path().join("workspace.json");
    save_to_file(&fixture(&path)?, &path)?;
    let mut viewer = RegisteredViewer::open(&path)?;
    let window = WindowLevel::new(-970., 60.);
    let map = NamedColorMap::Grayscale;
    for base in [RegisteredImage::Primary, RegisteredImage::Secondary(0)] {
        for overlay in [
            None,
            Some(RegisteredImage::Primary),
            Some(RegisteredImage::Secondary(0)),
        ] {
            for opacity in [0., 0.5, 1.] {
                viewer.set_viewport(
                    0,
                    RegisteredViewport {
                        base,
                        overlay,
                        opacity,
                        ..RegisteredViewport::default()
                    },
                )?;
                for (axis, slice) in [(0, 1), (1, 2), (2, 3)] {
                    assert_eq!(
                        viewer.render(0, axis, slice, window, map)?,
                        viewer.render_predecessor(0, axis, slice, window, map)?
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "explicit same-runner release comparison"]
fn registered_primary_mapping_release_comparison() -> Result<()> {
    use crate::session::workspace::tests::fixture_with_shapes;
    use std::{fmt::Write as _, hint::black_box, time::Instant};

    let root = tempfile::tempdir()?;
    let path = root.path().join("workspace.json");
    // The rotated secondary covers the full reference extent, including slice 1.
    save_to_file(
        &fixture_with_shapes(&path, [16, 512, 512], [32, 129, 385], [40., -166., 25.])?,
        &path,
    )?;
    let mut viewer = RegisteredViewer::open(&path)?;
    let window = WindowLevel::new(2_000_000., 4_000_000.);
    let map = NamedColorMap::Grayscale;
    let primary = viewer.render(0, 0, 1, window, map)?;
    let mut report = String::from("case,baseline_ns,candidate_ns\n");
    for (name, overlay, opacity) in [
        ("primary", None, 0.5),
        ("hidden-secondary", Some(RegisteredImage::Secondary(0)), 0.),
        (
            "visible-secondary",
            Some(RegisteredImage::Secondary(0)),
            0.5,
        ),
    ] {
        viewer.set_viewport(
            0,
            RegisteredViewport {
                overlay,
                opacity,
                ..RegisteredViewport::default()
            },
        )?;
        let expected = viewer.render_predecessor(0, 0, 1, window, map)?;
        assert_eq!(viewer.render(0, 0, 1, window, map)?, expected);
        if opacity > 0.0 && overlay.is_some() {
            assert_ne!(expected, primary);
        } else {
            assert_eq!(expected, primary);
        }
        let mut baseline = [0; 9];
        let mut candidate = [0; 9];
        for i in 0..9 {
            for optimized in [i % 2 == 0, i % 2 != 0] {
                let start = Instant::now();
                let result = if optimized {
                    viewer.render(0, 0, 1, window, map)?
                } else {
                    viewer.render_predecessor(0, 0, 1, window, map)?
                };
                let elapsed = start.elapsed().as_nanos();
                assert_eq!(black_box(&result), &expected);
                if optimized {
                    candidate[i] = elapsed;
                } else {
                    baseline[i] = elapsed;
                }
            }
        }
        baseline.sort_unstable();
        candidate.sort_unstable();
        writeln!(report, "{name},{},{}", baseline[4], candidate[4])?;
    }
    std::fs::write(std::env::var("RITK_PRIMARY_MAPPING_COMPARISON")?, report)?;
    Ok(())
}

#[test]
#[ignore = "release process measurement with a synthetic registered workspace"]
fn registered_application_fixture() -> Result<()> {
    use crate::session::workspace::tests::fixture_with_shapes;
    use std::time::Instant;

    let root = std::path::PathBuf::from(std::env::var("RITK_APPLICATION_FIXTURE")?);
    let path = root.join("workspace.json");
    save_to_file(
        &fixture_with_shapes(&path, [16, 512, 512], [32, 129, 385], [40., -166., 25.])?,
        &path,
    )?;
    let mut viewer = RegisteredViewer::open(&path)?;
    let window = WindowLevel::new(2_000_000., 4_000_000.);
    let map = NamedColorMap::Grayscale;
    for (name, overlay) in [
        ("primary", None),
        ("fused", Some(RegisteredImage::Secondary(0))),
    ] {
        viewer.set_viewport(
            0,
            RegisteredViewport {
                overlay,
                ..RegisteredViewport::default()
            },
        )?;
        let expected = viewer.render(0, 0, 1, window, map)?;
        std::fs::write(root.join(format!("{name}.rgba")), expected.pixels())?;
        let mut samples = [0; 15];
        for elapsed in &mut samples {
            let start = Instant::now();
            let frame = viewer.render(0, 0, 1, window, map)?;
            *elapsed = start.elapsed().as_nanos();
            assert_eq!(frame, expected);
        }
        samples.sort_unstable();
        std::fs::write(root.join(format!("{name}.ns")), samples[7].to_string())?;
    }
    Ok(())
}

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
    use crate::session::{workspace::FileRevision, StudySource};
    use ritk_io::{DicomObjectModel, DicomObjectNode, DicomTag};

    let root = tempfile::tempdir()?;
    let path = root.path().join("workspace.json");
    let mut snapshot = fixture(&path)?;
    let series = "2.25.2026122201719";
    let mut files = Vec::new();
    let mut revisions = Vec::new();
    for depth in 0..3 {
        let mut model = DicomObjectModel::new();
        let sop = format!("{series}.{}", depth + 1);
        let position = format!("10\\20\\{}", 30 + depth * 2);
        for (group, element, vr, value) in [
            (0x0008, 0x0016, "UI", "1.2.840.10008.5.1.4.1.1.128"),
            (0x0008, 0x0018, "UI", sop.as_str()),
            (0x0008, 0x0060, "CS", "PT"),
            (0x0020, 0x000D, "UI", "2.25.2026122201"),
            (0x0020, 0x000E, "UI", series),
            (0x0020, 0x0052, "UI", "2.25.2026122202"),
            (0x0020, 0x0032, "DS", position.as_str()),
            (0x0020, 0x0037, "DS", "1\\0\\0\\0\\1\\0"),
            (0x0028, 0x0004, "CS", "MONOCHROME2"),
            (0x0028, 0x0030, "DS", "3\\0.5"),
            (0x0018, 0x0050, "DS", "2"),
            (0x0028, 0x1052, "DS", "0"),
            (0x0028, 0x1053, "DS", "0.25"),
            (0x0054, 0x1001, "CS", "GML"),
            (0x0054, 0x1006, "CS", "BW"),
        ] {
            model.insert(DicomObjectNode::text(
                DicomTag::new(group, element),
                vr,
                value,
            ));
        }
        for (element, value) in [
            (0x0002, 1_u16),
            (0x0010, 2),
            (0x0011, 4),
            (0x0100, 8),
            (0x0101, 8),
            (0x0102, 7),
            (0x0103, 0),
        ] {
            model.insert(DicomObjectNode::with_value(
                DicomTag::new(0x0028, element),
                "US",
                value,
            ));
        }
        model.insert(DicomObjectNode::bytes(
            DicomTag::new(0x7FE0, 0x0010),
            "OB",
            (depth * 8..depth * 8 + 8).map(|v| v as u8).collect(),
        ));
        let relative = std::path::PathBuf::from(format!("pet-{depth}.dcm"));
        ritk_io::write_dicom_object(&model, &root.path().join(&relative))?;
        revisions.push(FileRevision::capture(&path, relative.clone())?);
        files.push(relative);
    }
    let graph = snapshot.registered_workspace.as_mut().context("graph")?;
    graph.secondary[0].source = StudySource::Dicom {
        series_uid: series.to_owned(),
        files,
    };
    graph.secondary[0].revisions = revisions;
    graph.transforms[0].matrix = [
        1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
    ];
    save_to_file(&snapshot, &path)?;
    let mut viewer = RegisteredViewer::open(&path)?;
    assert!(viewer.image_uses_suv(1));
    assert_eq!(viewer.workspace().secondary()[0].pixel_at(1, 0, 2), 2.5);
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
