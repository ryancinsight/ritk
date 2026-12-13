//! Client-to-image coordinate mapping across the seam.

use super::super::test_volume;
use crate::app::browser_geometry::viewport_for_display;
use crate::app::viewer_viewport::ViewerViewport;
use crate::app::SnapApp;
use crate::label::LabelEditor;
use crate::presentation::browser_coordinates::content_fraction;
use crate::presentation::{PointerButton, PresentationEvent, ViewportPoint};
use crate::tools::interaction::{ImagePoint, ViewportOffset};
use crate::tools::kind::ToolKind;
use crate::ui::{LinkedCursor, ViewTransform};
use ritk_annotation::LabelId;
use std::sync::Arc;

use super::apply_app_event;

fn hu_point(display_size: [f64; 2], point: [f64; 2]) -> [f32; 2] {
    let mut app = SnapApp::default();
    app.loaded = Some(test_volume([1, 4, 8]));
    app.active_tool = ToolKind::PointHu;
    let point = content_fraction(point, display_size).expect("measured content point is valid");
    let viewport =
        viewport_for_display(0, [1.0; 2], [8, 4]).expect("browser display geometry is valid");
    for event in [
        PresentationEvent::PointerDown {
            x: point[0],
            y: point[1],
            button: PointerButton::Left,
            modifiers: crate::presentation::PresentationModifiers::NONE,
        },
        PresentationEvent::PointerUp {
            x: point[0],
            y: point[1],
            button: PointerButton::Left,
        },
    ] {
        apply_app_event(&mut app, &viewport, event);
    }
    match app.annotations.as_slice() {
        // HuPoint persists positions as [row, column]; expose [x, y] here to
        // compare the ViewerViewport mapping in ImagePoint coordinates.
        [crate::tools::interaction::Annotation::HuPoint { pos, .. }] => [pos[1], pos[0]],
        annotations => panic!("expected one HU point annotation, found {annotations:?}"),
    }
}

#[test]
fn browser_css_geometry_maps_corners_center_and_resize() {
    let cases = [
        ([5.0, 5.0], [0.5, 0.5]),
        ([75.0, 5.0], [7.5, 0.5]),
        ([5.0, 35.0], [0.5, 3.5]),
        ([75.0, 35.0], [7.5, 3.5]),
        ([40.0, 20.0], [4.0, 2.0]),
    ];
    for (point, expected) in cases {
        assert_eq!(hu_point([80.0, 40.0], point), expected);
        assert_eq!(
            hu_point([160.0, 80.0], point.map(|coordinate| coordinate * 2.0)),
            expected
        );
    }
    assert_eq!(hu_point([160.0, 80.0], [40.0, 20.0]), [2.0, 1.0]);
}

#[test]
fn fractional_content_pixels_preserve_voxel_positions() {
    // The browser provider removes borders, padding and ancestor transforms.
    // These are its content-local dimensions and positions, not visual bounds.
    // Binary fractions make the expected voxel positions exactly representable.
    for size in [[80.5, 40.25], [161.0, 120.75], [40.25, 80.5]] {
        for (fraction, voxel) in [
            ([0.0625, 0.125], [0.5, 0.5]),
            ([0.9375, 0.875], [7.5, 3.5]),
            ([0.5, 0.5], [4.0, 2.0]),
        ] {
            assert_eq!(
                hu_point(size, [size[0] * fraction[0], size[1] * fraction[1]]),
                voxel
            );
        }
    }
}

#[test]
fn content_local_click_selects_same_voxel_on_every_plane() {
    let shape = [3, 4, 8];
    for (axis, frame, image_point) in [
        (0, [8, 4], [6.5, 2.5]),
        (1, [8, 3], [6.5, 1.5]),
        (2, [4, 3], [2.5, 1.5]),
    ] {
        for texel_size in [[1.0, 1.0], [10.0625, 20.125], [20.125, 10.0625]] {
            let mut app = SnapApp::default();
            app.loaded = Some(test_volume(shape));
            app.viewer_state.slice_index = usize::from(axis == 0);
            app.coronal_slice = if axis == 1 { 2 } else { 0 };
            app.sagittal_slice = if axis == 2 { 6 } else { 0 };
            app.linked_cursor = Some(LinkedCursor::from_slices(shape, 0, 0, 0));
            let viewport = viewport_for_display(axis, [1.0; 2], frame)
                .expect("content-local viewport is finite");
            let [x, y] = content_fraction(
                [
                    image_point[0] * texel_size[0],
                    image_point[1] * texel_size[1],
                ],
                [
                    f64::from(frame[0]) * texel_size[0],
                    f64::from(frame[1]) * texel_size[1],
                ],
            )
            .expect("measured content point is valid");
            for event in [
                PresentationEvent::PointerDown {
                    x,
                    y,
                    button: PointerButton::Left,
                    modifiers: crate::presentation::PresentationModifiers::NONE,
                },
                PresentationEvent::PointerUp {
                    x,
                    y,
                    button: PointerButton::Left,
                },
            ] {
                apply_app_event(&mut app, &viewport, event);
            }
            assert_eq!(app.linked_cursor.expect("loaded cursor").voxel(), [1, 2, 6]);
            assert_eq!(
                [
                    app.viewer_state.slice_index,
                    app.coronal_slice,
                    app.sagittal_slice
                ],
                [1, 2, 6]
            );
        }
    }
}

#[test]
fn fractional_client_coordinates_reach_image_mapping_unchanged() {
    let mut app = SnapApp::default();
    app.loaded = Some(test_volume([8, 8, 1]));
    app.active_tool = ToolKind::PointHu;
    let viewport = ViewerViewport::new(
        0,
        [10.25, 20.5],
        [0.25, 0.5],
        [8, 8],
        ViewTransform::default(),
    )
    .expect("fractional viewport geometry is valid");

    apply_app_event(
        &mut app,
        &viewport,
        PresentationEvent::PointerDown {
            x: 10.625,
            y: 21.25,
            button: PointerButton::Left,
            modifiers: crate::presentation::PresentationModifiers::NONE,
        },
    );
    apply_app_event(
        &mut app,
        &viewport,
        PresentationEvent::PointerUp {
            x: 10.625,
            y: 21.25,
            button: PointerButton::Left,
        },
    );

    assert!(matches!(
        app.annotations.as_slice(),
        [crate::tools::interaction::Annotation::HuPoint { pos, .. }]
            if *pos == [1.5, 1.5]
    ));
}

#[test]
fn viewer_viewport_uses_half_open_image_edges() {
    let viewport = ViewerViewport::new(
        0,
        [10.0, 20.0],
        [2.0, 4.0],
        [4, 2],
        ViewTransform::default(),
    )
    .expect("finite image rectangle");

    assert_eq!(
        viewport.map(ViewportPoint::new(10.0, 20.0)),
        Some(ImagePoint::new(0.0, 0.0))
    );
    assert_eq!(
        viewport.map(ViewportPoint::new(12.0, 22.0)),
        Some(ImagePoint::new(1.0, 0.5))
    );
    assert_eq!(viewport.map(ViewportPoint::new(18.0, 24.0)), None);
    assert_eq!(viewport.map(ViewportPoint::new(16.0, 28.0)), None);
}

#[test]
fn viewer_viewport_rejects_narrowing_a_point_onto_the_exclusive_edge() {
    let viewport = ViewerViewport::new(0, [0.0, 0.0], [1.0, 1.0], [4, 2], ViewTransform::default())
        .expect("finite image rectangle");

    assert_eq!(viewport.map(ViewportPoint::new(3.999_999_99, 0.5)), None);
}

#[test]
fn viewer_viewport_bounds_dimensions_to_exact_image_point_indices() {
    let last_exact_index = 1_usize << f32::MANTISSA_DIGITS;
    let largest_dimension = last_exact_index + 1;
    let viewport = ViewerViewport::new(
        0,
        [0.0, 0.0],
        [1.0, 1.0],
        [largest_dimension, 4],
        ViewTransform::default(),
    )
    .expect("every integer pixel index fits the image-point precision");
    let exact_coordinate = f64::from(1_u32 << f32::MANTISSA_DIGITS);
    assert_eq!(
        viewport.map(ViewportPoint::new(exact_coordinate, 0.5)),
        Some(ImagePoint::new(16_777_216.0, 0.5))
    );
    assert_eq!(
        ViewerViewport::new(
            0,
            [0.0, 0.0],
            [1.0, 1.0],
            [largest_dimension + 1, 4],
            ViewTransform::default(),
        ),
        Err(crate::app::viewer_viewport::ViewerViewportError::InvalidScreenGeometry)
    );
}

#[cfg(target_pointer_width = "64")]
#[test]
fn viewer_viewport_rejects_dimensions_outside_the_exact_mapping_range() {
    let width = usize::try_from(u64::from(u32::MAX) + 1).expect("64-bit host dimension");
    assert_eq!(
        ViewerViewport::new(
            0,
            [0.0, 0.0],
            [1.0, 1.0],
            [width, 4],
            ViewTransform::default(),
        ),
        Err(crate::app::viewer_viewport::ViewerViewportError::InvalidScreenGeometry)
    );
}

#[test]
fn transformed_browser_viewport_maps_pointer_to_presented_pixel() {
    let mut app = SnapApp::default();
    app.loaded = Some(test_volume([1, 2, 4]));
    app.active_tool = ToolKind::PointHu;
    let viewport = ViewerViewport::new_with_zoom_pan(
        0,
        [0.0, 0.0],
        [1.0, 1.0],
        [4, 2],
        ViewTransform::default(),
        2.0,
        ViewportOffset::new(1.0, 0.0),
    )
    .expect("finite transformed viewport geometry");

    for event in [
        PresentationEvent::PointerDown {
            x: 1.5,
            y: 0.5,
            button: PointerButton::Left,
            modifiers: crate::presentation::PresentationModifiers::NONE,
        },
        PresentationEvent::PointerUp {
            x: 1.5,
            y: 0.5,
            button: PointerButton::Left,
        },
    ] {
        apply_app_event(&mut app, &viewport, event);
    }

    assert!(matches!(
        app.annotations.as_slice(),
        [crate::tools::interaction::Annotation::HuPoint { pos, .. }]
            if *pos == [0.75, 1.25]
    ));
}

#[test]
fn transformed_browser_viewport_rejects_pointer_over_panned_black_edge() {
    let mut app = SnapApp::default();
    app.loaded = Some(test_volume([1, 2, 4]));
    app.active_tool = ToolKind::PointHu;
    let viewport = ViewerViewport::new_with_zoom_pan(
        0,
        [0.0, 0.0],
        [1.0, 1.0],
        [4, 2],
        ViewTransform::default(),
        1.0,
        ViewportOffset::new(1.0, 0.0),
    )
    .expect("finite transformed viewport geometry");

    for event in [
        PresentationEvent::PointerDown {
            x: 0.25,
            y: 0.5,
            button: PointerButton::Left,
            modifiers: crate::presentation::PresentationModifiers::NONE,
        },
        PresentationEvent::PointerUp {
            x: 0.25,
            y: 0.5,
            button: PointerButton::Left,
        },
    ] {
        apply_app_event(&mut app, &viewport, event);
    }

    assert!(app.annotations.is_empty());
}

#[test]
fn large_client_coordinates_subtract_before_image_narrowing() {
    let mut app = SnapApp::default();
    app.loaded = Some(test_volume([4, 4, 1]));
    app.active_tool = ToolKind::PointHu;
    let viewport = ViewerViewport::new(
        0,
        [16_777_216.0, 0.0],
        [1.0, 1.0],
        [4, 4],
        ViewTransform::default(),
    )
    .expect("large viewport geometry is valid");

    apply_app_event(
        &mut app,
        &viewport,
        PresentationEvent::PointerDown {
            x: 16_777_217.0,
            y: 1.0,
            button: PointerButton::Left,
            modifiers: crate::presentation::PresentationModifiers::NONE,
        },
    );
    apply_app_event(
        &mut app,
        &viewport,
        PresentationEvent::PointerUp {
            x: 16_777_217.0,
            y: 1.0,
            button: PointerButton::Left,
        },
    );

    assert!(matches!(
        app.annotations.as_slice(),
        [crate::tools::interaction::Annotation::HuPoint { pos, .. }]
            if *pos == [1.0, 1.0]
    ));
}

#[test]
fn large_client_coordinates_feed_image_space_consumers() {
    let viewport = ViewerViewport::new(
        0,
        [16_777_216.0, 0.0],
        [1.0, 1.0],
        [5, 3],
        ViewTransform::default(),
    )
    .expect("large viewport geometry is valid");

    let mut intensity_app = SnapApp::default();
    let mut intensity_volume = test_volume([2, 3, 5]);
    intensity_volume.data = Arc::new((0..30).map(|value| value as f32).collect());
    intensity_app.loaded = Some(intensity_volume);
    apply_app_event(
        &mut intensity_app,
        &viewport,
        PresentationEvent::PointerMove {
            x: 16_777_217.0,
            y: 2.0,
        },
    );
    assert_eq!(intensity_app.pointer_intensity, 11.0);

    let mut cursor_app = SnapApp::default();
    cursor_app.loaded = Some(test_volume([2, 3, 5]));
    cursor_app.linked_cursor = Some(LinkedCursor::from_slices([2, 3, 5], 0, 0, 0));
    for event in [
        PresentationEvent::PointerDown {
            x: 16_777_217.0,
            y: 2.0,
            button: PointerButton::Left,
            modifiers: crate::presentation::PresentationModifiers::NONE,
        },
        PresentationEvent::PointerUp {
            x: 16_777_217.0,
            y: 2.0,
            button: PointerButton::Left,
        },
    ] {
        apply_app_event(&mut cursor_app, &viewport, event);
    }
    assert_eq!(
        cursor_app.linked_cursor.expect("linked cursor").voxel(),
        [0, 2, 1]
    );

    let mut label_app = SnapApp::default();
    label_app.loaded = Some(test_volume([2, 3, 5]));
    label_app.label_editor = Some(LabelEditor::new([2, 3, 5]));
    label_app.label_brush_radius = crate::label::brush::BrushRadius::Voxels(0);
    label_app.active_tool = ToolKind::LabelPaint;
    apply_app_event(
        &mut label_app,
        &viewport,
        PresentationEvent::PointerDown {
            x: 16_777_217.0,
            y: 2.0,
            button: PointerButton::Left,
            modifiers: crate::presentation::PresentationModifiers::NONE,
        },
    );
    let labels = label_app.label_editor.expect("label editor");
    assert_eq!(labels.current_map().label_at([0, 2, 1]), LabelId(1));
    assert_eq!(labels.current_map().label_at([0, 2, 0]), LabelId(0));
}

#[test]
fn release_without_an_intervening_move_uses_final_display_position() {
    let mut app = SnapApp::default();
    app.loaded = Some(test_volume([1, 4, 8]));
    app.active_tool = ToolKind::Pan;
    let viewport = ViewerViewport::new(0, [0., 0.], [20., 20.], [8, 4], ViewTransform::default())
        .expect("rectangular native image");
    for event in [
        PresentationEvent::PointerDown {
            x: 80.,
            y: 40.,
            button: PointerButton::Left,
            modifiers: crate::presentation::PresentationModifiers::NONE,
        },
        PresentationEvent::PointerUp {
            x: 104.,
            y: 28.,
            button: PointerButton::Left,
        },
    ] {
        apply_app_event(&mut app, &viewport, event);
    }
    assert_eq!(app.pan_offset, ViewportOffset::new(24., -12.));
    assert!(app.pointer.display_drag.is_none());
}
