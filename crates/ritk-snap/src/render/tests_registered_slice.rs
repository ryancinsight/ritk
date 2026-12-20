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

// Frozen registered renderer at the qualified primary-mapping head, using the
// old two-rounding sampling implementation rather than the new shared helper.
impl RegisteredViewer {
    fn render_nearest_predecessor(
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
        // Primary samples and canonical labels are already indexed on the reference
        // lattice. Only a visible secondary acquisition needs patient coordinates.
        let overlay = overlay.filter(|_| view.opacity > 0.0);
        let needs_reference = base != 0 || overlay.is_some_and(|index| index != 0);
        let mut rgba = Vec::new();
        rgba.try_reserve_exact(count.checked_mul(4).context("RGBA size overflow")?)?;
        for row in 0..height {
            for col in 0..width {
                let voxel = map_view_row_col_to_voxel(axis, slice, row, col);
                let reference = if needs_reference {
                    self.images[0]
                        .affine
                        .voxel_to_patient(voxel.map(|v| v as f64))
                } else {
                    [0.0; 3] // Unused by primary-image sampling.
                };
                let mut pixel = self
                    .pixel_nearest_predecessor(
                        base,
                        voxel,
                        reference,
                        primary_window,
                        primary_colormap,
                    )?
                    .unwrap_or([0, 0, 0, 255]);
                if let Some(index) = overlay
                    && let Some(mut color) = self.pixel_nearest_predecessor(
                        index,
                        voxel,
                        reference,
                        primary_window,
                        primary_colormap,
                    )?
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

    fn pixel_nearest_predecessor(
        &self,
        index: usize,
        primary_voxel: [usize; 3],
        reference: [f64; 3],
        primary_window: WindowLevel,
        primary_colormap: NamedColorMap,
    ) -> Result<Option<[u8; 4]>> {
        let volume = self.volume(index).context("unknown registered image")?;
        let image = &self.images[index];
        let (voxel, value) = if index == 0 {
            let [z, y, x] = primary_voxel;
            (primary_voxel, volume.pixel_at(z, y, x))
        } else {
            let coordinate = image
                .affine
                .patient_to_voxel(image.pull.map_point(reference)?);
            ensure!(
                coordinate.iter().all(|value| value.is_finite()),
                "non-finite registered voxel"
            );
            match super::super::reslice::sampling::registered_nearest_qualification::predecessor(
                volume, coordinate,
            ) {
                Ok(sample) => sample,
                Err(ResliceError::OutOfVolume { .. }) => return Ok(None),
                Err(error) => return Err(error.into()),
            }
        };
        if !value.is_finite() || volume.is_padding_at(voxel) {
            return Ok(None);
        }
        let (window, colormap) = if index == 0 {
            (primary_window, primary_colormap)
        } else {
            (image.window, NamedColorMap::Grayscale)
        };
        Ok(Some(map_scalar_value(
            value,
            image.presentation,
            window,
            colormap,
        )))
    }
}

#[test]
#[ignore = "explicit same-runner release comparison"]
fn registered_secondary_render_release_comparison() -> Result<()> {
    use crate::session::workspace::tests::fixture_with_shapes;
    use std::{fmt::Write as _, hint::black_box, time::Instant};

    let root = tempfile::tempdir()?;
    let path = root.path().join("workspace.json");
    save_to_file(
        &fixture_with_shapes(&path, [16, 512, 512], [32, 129, 385], [40., -166., 25.])?,
        &path,
    )?;
    let mut viewer = RegisteredViewer::open(&path)?;
    let window = WindowLevel::new(2_000_000., 4_000_000.);
    let map = NamedColorMap::Grayscale;
    let mut report = String::from("case,axis,pixels,baseline_ns,candidate_ns\n");
    for (name, base, overlay) in [
        ("primary-control", RegisteredImage::Primary, None),
        ("secondary-base", RegisteredImage::Secondary(0), None),
        (
            "fusion",
            RegisteredImage::Primary,
            Some(RegisteredImage::Secondary(0)),
        ),
    ] {
        viewer.set_viewport(
            0,
            RegisteredViewport {
                base,
                overlay,
                ..RegisteredViewport::default()
            },
        )?;
        for (axis, slice) in [(0, 8), (1, 256), (2, 256)] {
            let expected = viewer.render_nearest_predecessor(0, axis, slice, window, map)?;
            assert_eq!(viewer.render(0, axis, slice, window, map)?, expected);
            let mut baseline = [0; 11];
            let mut candidate = [0; 11];
            for i in 0..11 {
                for optimized in [i % 2 == 0, i % 2 != 0] {
                    let start = Instant::now();
                    let result = if optimized {
                        viewer.render(0, axis, slice, window, map)?
                    } else {
                        viewer.render_nearest_predecessor(0, axis, slice, window, map)?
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
            writeln!(
                report,
                "{name},{axis},{},{},{}",
                expected.pixels().len() / 4,
                baseline[5],
                candidate[5]
            )?;
        }
    }
    std::fs::write(std::env::var("RITK_SECONDARY_RENDER_COMPARISON")?, report)?;
    Ok(())
}
