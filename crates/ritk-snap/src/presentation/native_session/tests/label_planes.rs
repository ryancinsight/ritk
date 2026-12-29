//! Sparse labels are sampled in the acquisition grid before any display transform.
use super::support::session_with_volume;
use super::*;
use crate::app::tests::test_volume;
use crate::tools::kind::ToolKind;
use metis_platform::native::MouseButton;
use ritk_annotation::Visibility;

const SHAPE: [usize; 3] = [3, 4, 8];
const AXIAL: [f32; 9] = [0., 0., 1., 0., 1., 0., 1., 0., 0.];

pub(super) fn imported() -> NativeViewerSession {
    let mut volume = test_volume(SHAPE);
    volume.direction = AXIAL.map(f64::from);
    let (mut viewer, root) = session_with_volume(volume);
    let path = root.path().join("sparse.nii.gz");
    let mut data = vec![0; 96];
    // Deliberately use different files under a non-involutive sort.
    data[2 * 32 + 8 + 3] = 7;
    data[2 * 32 + 2 * 8 + 4] = 2;
    data[8 + 3] = 2;
    ritk_io::write_nifti_labels(&path, &data, SHAPE, [0.; 3], [1.; 3], AXIAL).expect("write mask");
    viewer.app.load_segmentation_nifti_file(&path);
    let editor = viewer.app.label_editor.as_ref().expect("import sparse IDs");
    assert_eq!(editor.active_label_id(), 2);
    assert_eq!(editor.current_map().count_label(7), 1);
    assert_eq!(editor.current_map().count_label(2), 2);
    viewer.app.install_image_order(vec![2, 0, 1]);
    for (axis, slot) in [0, 1, 3].into_iter().enumerate() {
        viewer.app.set_slice_for_axis(axis, slot);
    }
    viewer
}

// Inverse of clockwise quarter turns followed by undoing the source flips.
fn orient(t: ViewTransform, [w, h]: [usize; 2], x: usize, y: usize) -> (usize, usize) {
    let (u, v) = match t.rotation {
        RotationSteps::Zero => (x, y),
        RotationSteps::Ninety => (y, h - 1 - x),
        RotationSteps::OneEighty => (w - 1 - x, h - 1 - y),
        RotationSteps::TwoSeventy => (w - 1 - y, x),
    };
    (
        if t.flip_h { w - 1 - u } else { u },
        if t.flip_v { h - 1 - v } else { v },
    )
}

fn expected(base: &[u8], voxel: [usize; 3], visible: bool) -> [u8; 4] {
    let color = match voxel {
        [2, 1, 3] if visible => [55, 124, 44],
        [2, 2, 4] | [0, 1, 3] => [154, 155, 150],
        _ => return base.try_into().expect("pixel"),
    };
    // The palette alpha is 180/255 = 12/17. Use the independent
    // normalized real-valued equation, rounded once at the end.
    let mut result = [255; 4];
    for c in 0..3 {
        let value = (12.0 * f64::from(color[c]) + 5.0 * f64::from(base[c])) / 17.0;
        result[c] =
            eunomia::convert::IntegerTarget::try_from_rounded(value.round()).expect("channel");
    }
    result
}

#[test]
fn sparse_import_matches_every_transformed_voxel_on_all_axes() {
    let _trace = crate::tests::trace();
    let mut viewer = tracing::info_span!("arrange").in_scope(imported);
    for rotation in [
        RotationSteps::Zero,
        RotationSteps::Ninety,
        RotationSteps::OneEighty,
        RotationSteps::TwoSeventy,
    ] {
        for (flip_h, flip_v) in [(false, false), (true, false), (false, true), (true, true)] {
            let transform = ViewTransform {
                flip_h,
                flip_v,
                rotation,
            };
            viewer.app.view_transform = transform;
            let mut editor = viewer.app.label_editor.take().expect("mask");
            viewer.refresh_frame().expect("underlay");
            let underlay = viewer.views.clone();
            for visible in [false, true] {
                editor
                    .set_label_visibility(
                        7,
                        if visible {
                            Visibility::Visible
                        } else {
                            Visibility::Hidden
                        },
                    )
                    .expect("visibility");
                viewer.app.label_editor = Some(editor);
                tracing::info_span!("act", ?transform, visible)
                    .in_scope(|| viewer.refresh_frame().expect("draw labels"));
                editor = viewer.app.label_editor.take().expect("retained editor");
                let _assert = tracing::info_span!("assert").entered();
                for (view, base) in viewer.views.iter().zip(&underlay) {
                    let size = [[8, 4], [8, 3], [4, 3]][view.axis];
                    let width = usize::try_from(view.frame.width()).expect("width");
                    for (i, (pixel, raw)) in view
                        .frame
                        .rgba()
                        .chunks_exact(4)
                        .zip(base.frame.rgba().chunks_exact(4))
                        .enumerate()
                    {
                        let (x, y) = orient(transform, size, i % width, i / width);
                        let voxel = match view.axis {
                            0 => [2, y, x],
                            1 => [y, 1, x],
                            _ => [y, x, 3],
                        };
                        assert_eq!(
                            pixel,
                            expected(raw, voxel, visible),
                            "{voxel:?} {transform:?}"
                        );
                    }
                }
            }
            viewer.app.label_editor = Some(editor);
        }
    }
}

#[test]
fn native_paint_and_erase_change_the_presented_pixel() {
    let _trace = crate::tests::trace();
    let (mut viewer, _root) =
        tracing::info_span!("arrange").in_scope(|| session_with_volume(test_volume(SHAPE)));
    viewer.app.label_brush_radius = crate::label::brush::BrushRadius::Voxels(0);
    let (x, y) = viewer.viewports[0].center();
    let original = viewer.framebuffer.get_pixel(x, y);
    let mut click = |tool| {
        viewer
            .apply_window_action(WindowAction::SelectTool(tool))
            .expect("select brush");
        let button = MouseButton::Left;
        viewer
            .handle_events(&[
                WindowEvent::PointerDown { x, y, button },
                WindowEvent::PointerUp { x, y, button },
            ])
            .expect("brush click");
        viewer.framebuffer.get_pixel(x, y)
    };
    let painted = tracing::info_span!("act").in_scope(|| click(ToolKind::LabelPaint));
    let erased = click(ToolKind::LabelErase);
    let _assert = tracing::info_span!("assert").entered();
    assert_ne!(painted, original);
    assert!(painted.r > painted.g && painted.g == painted.b);
    assert_eq!(erased, original);
}

#[test]
fn mismatched_label_grid_is_rejected_before_sampling() {
    let _trace = crate::tests::trace();
    let mut viewer = tracing::info_span!("arrange").in_scope(imported);
    // Equal voxel count, different grid. Indexing by volume alone is unsafe.
    viewer.app.label_editor = Some(crate::label::LabelEditor::new([4, 3, 8]));
    let error = tracing::info_span!("act")
        .in_scope(|| viewer.refresh_frame().expect_err("incompatible grid"));
    let _assert = tracing::info_span!("assert").entered();
    assert!(format!("{error:#}").contains("label grid does not match"));
}
