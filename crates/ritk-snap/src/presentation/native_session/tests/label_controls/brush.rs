//! File menu commands on the actual acquisition grid.
use super::*;
use crate::app::tests::seg_reference::stack;
use crate::presentation::native_session::tests::support::session_with_volume;
use aequitas::systems::si::{quantities::Length, units::Millimeter};

fn dab(viewer: &mut NativeViewerSession, tool: ToolKind) {
    viewer
        .apply_window_action(WindowAction::SelectTool(tool))
        .expect("brush tool");
    viewer.refresh_frame().expect("layout");
    let (x, y) = viewer.viewports[0].center();
    click(viewer, x, y);
}

fn voxels(viewer: &NativeViewerSession) -> &[u32] {
    viewer
        .app
        .label_editor
        .as_ref()
        .expect("editor")
        .current_map()
        .as_slice()
}

#[test]
fn physical_brush_paints_and_erases_one_sorted_acquired_plane() -> anyhow::Result<()> {
    let _trace = crate::tests::trace();
    let (mut viewer, _root) = tracing::info_span!("arrange").in_scope(|| {
        let volume = stack([3, 7, 7], [-3., 5., 10.], [5., 0.5, 0.5], |_| {
            Some("2.25.1480")
        })?;
        Ok::<_, anyhow::Error>(session_with_volume(volume))
    })?;
    viewer.app.install_image_order(vec![2, 0, 1]);
    viewer.app.set_slice_for_axis(0, 2);
    viewer.refresh_frame()?;
    tracing::info_span!("act").in_scope(|| {
        file_command(&mut viewer, 13); // 1 mm
        assert!(viewer.app.label_editor.is_none());
        dab(&mut viewer, ToolKind::LabelPaint);
    });
    // In half-millimetres the through-plane step is ten, the radius two.
    let expected: Vec<_> = (0..147_i32)
        .map(|i| {
            let row = i / 7 % 7 - 3;
            let col = i % 7 - 3;
            u32::from(i / 49 == 1 && row * row + col * col <= 4)
        })
        .collect();
    tracing::info_span!("assert").in_scope(|| assert_eq!(voxels(&viewer), expected));
    dab(&mut viewer, ToolKind::LabelErase);
    assert_eq!(voxels(&viewer), [0; 147]);
    history(&mut viewer, 0x5a, ModifierState::CONTROL);
    assert_eq!(voxels(&viewer), expected);
    history(&mut viewer, 0x59, ModifierState::CONTROL);
    assert_eq!(voxels(&viewer), [0; 147]);
    Ok(())
}

#[test]
fn physical_brush_rejects_unqualified_grids_and_keeps_voxel_modes() -> anyhow::Result<()> {
    let _trace = crate::tests::trace();
    for case in 0..4 {
        let (mut viewer, _root) = tracing::info_span!("arrange", case).in_scope(|| {
            let mut volume = stack([3, 7, 7], [0.; 3], [2., 1., 0.5], |_| Some("2.25.1480"))?;
            let source = &mut volume.metadata.as_mut().expect("source").slices[1];
            match case {
                0 => source.pixel_spacing = None,
                1 => source.image_position_patient = None,
                2 => volume.direction[0] = 0.25,
                _ => {
                    for image in &mut volume.metadata.as_mut().expect("source").slices {
                        image.pixel_spacing.as_mut().expect("pitch")[0] =
                            Length::from_unit::<Millimeter>(f64::NAN);
                    }
                }
            }
            Ok::<_, anyhow::Error>(session_with_volume(volume))
        })?;
        viewer.refresh_frame()?;
        tracing::info_span!("act").in_scope(|| file_command(&mut viewer, 13));
        tracing::info_span!("assert").in_scope(|| {
            let message = &viewer.app.status_message;
            assert!(message.contains("spacing"), "{message}");
            assert!(viewer.app.label_editor.is_none());
        });
        // The failed command preserves the default 1-voxel ball.
        dab(&mut viewer, ToolKind::LabelPaint);
        assert_eq!(voxels(&viewer).iter().sum::<u32>(), 7);
        file_command(&mut viewer, 10); // single voxel
        dab(&mut viewer, ToolKind::LabelErase);
        assert_eq!(voxels(&viewer).iter().sum::<u32>(), 6);
        file_command(&mut viewer, 11);
        dab(&mut viewer, ToolKind::LabelErase);
        assert_eq!(voxels(&viewer), [0; 147]);
    }
    Ok(())
}

#[test]
fn physical_brush_distinguishes_axes_units_and_replacement() -> anyhow::Result<()> {
    let _trace = crate::tests::trace();
    let volume = tracing::info_span!("arrange")
        .in_scope(|| stack([5, 7, 7], [0.; 3], [2., 1., 0.5], |_| Some("2.25.1480")))?;
    let (mut viewer, _root) = session_with_volume(volume.clone());
    for (row, weights, bound) in [(12, [1, 1, 1], 4), (14, [16, 4, 1], 16), (11, [1, 1, 1], 1)] {
        viewer.app.load_volume(volume.clone(), String::new());
        viewer.refresh_frame()?;
        tracing::info_span!("act", row).in_scope(|| {
            if row != 11 {
                file_command(&mut viewer, row);
            }
            dab(&mut viewer, ToolKind::LabelPaint);
        });
        tracing::info_span!("assert", row).in_scope(|| {
            assert_eq!(voxels(&viewer).len(), 245);
            for (i, &id) in (0..245_i32).zip(voxels(&viewer)) {
                let [z, y, x] = [i / 49 - 2, i / 7 % 7 - 3, i % 7 - 3];
                let [a, b, c] = weights;
                let norm = a * z * z + b * y * y + c * x * x;
                assert_eq!(id, u32::from(norm <= bound), "{i}");
            }
        });
    }
    Ok(())
}

#[test]
fn physical_brush_includes_the_boundary_on_a_single_plane() -> anyhow::Result<()> {
    let _trace = crate::tests::trace();
    for dx in [1.0_f64.next_down(), 1.0, 1.0_f64.next_up()] {
        let mut volume = tracing::info_span!("arrange", dx)
            .in_scope(|| stack([1, 7, 7], [0.; 3], [2., 2., 1.], |_| Some("2.25.1480")))?;
        volume.metadata.as_mut().expect("source").slices[0]
            .pixel_spacing
            .as_mut()
            .expect("pitch")[1] = Length::from_unit::<Millimeter>(dx);
        let (mut viewer, _root) = session_with_volume(volume);
        viewer.refresh_frame()?;
        tracing::info_span!("act").in_scope(|| {
            file_command(&mut viewer, 13);
            dab(&mut viewer, ToolKind::LabelPaint);
        });
        let count = if dx <= 1.0 { 3 } else { 1 };
        tracing::info_span!("assert")
            .in_scope(|| assert_eq!(voxels(&viewer).iter().sum::<u32>(), count));
    }
    Ok(())
}
