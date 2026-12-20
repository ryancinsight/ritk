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
