use super::*;
use crate::presentation::{PresentationFrame, PresentationSpacing};
use crate::render::FrameRenderScratch;
use crate::session::{save_to_file, workspace::tests::fixture};
use crate::ui::{RotationSteps, ViewTransform};

#[test]
fn registered_orientation_scratch_matches_fresh_frames() -> Result<()> {
    let root = tempfile::tempdir()?;
    let path = root.path().join("workspace.json");
    save_to_file(&fixture(&path)?, &path)?;
    let viewer = RegisteredViewer::open(&path)?;
    let window = WindowLevel::new(-970., 60.);
    let map = NamedColorMap::Grayscale;
    let mut scratch = FrameRenderScratch::default();
    for (axis, slice) in [(0, 1), (1, 2), (2, 3)] {
        for rotation in [RotationSteps::Zero, RotationSteps::Ninety] {
            let transform = ViewTransform {
                rotation,
                ..ViewTransform::default()
            };
            let expected = viewer.render_frame(0, axis, slice, window, map, transform)?;
            let actual = viewer.render_frame_with_scratch(
                [0, axis, slice],
                window,
                map,
                transform,
                &mut scratch,
            )?;
            assert_eq!(actual, expected);
        }
    }
    // The fixture's coronal reading orientation is nonidentity.
    let transform = ViewTransform::default();
    let (first, orientation) =
        viewer.render_frame_with_scratch([0, 1, 2], window, map, transform, &mut scratch)?;
    assert!(!orientation.is_identity());
    let storage = scratch.rgba.as_ptr();
    let (next, next_orientation) =
        viewer.render_frame_with_scratch([0, 1, 2], window, map, transform, &mut scratch)?;
    assert_eq!(next, first);
    assert_eq!(next_orientation, orientation);
    assert_eq!(next.rgba().as_ptr(), storage);
    Ok(())
}

#[test]
#[ignore = "explicit same-runner orientation allocation comparison"]
fn registered_orientation_scratch_release_comparison() -> Result<()> {
    use std::{fmt::Write as _, hint::black_box, time::Instant};

    let transform = ViewTransform {
        rotation: RotationSteps::Ninety,
        flip_h: true,
        ..ViewTransform::default()
    };
    let spacing = PresentationSpacing::try_new(0.5, 2.)?;
    let mut report = String::from("side,baseline_ns,candidate_ns,retained_bytes,reuses\n");
    for side in [512_u32, 1024] {
        let size = side as usize * side as usize * 4;
        let pixels: Vec<u8> = (0..size).map(|i| (i % 251) as u8).collect();
        let source = PresentationFrame::from_rgba_storage(side, side, pixels)?;
        let mut scratch = FrameRenderScratch::default();
        let mut warm = source.clone();
        warm.apply_view_transform(transform, spacing, &mut scratch)?;
        let mut baseline = [0; 11];
        let mut candidate = [0; 11];
        for i in 0..11 {
            for reuse in [i % 2 == 0, i % 2 != 0] {
                let mut frame = source.clone();
                let storage = scratch.rgba.as_ptr();
                let mut fresh = FrameRenderScratch::default();
                let start = Instant::now();
                frame.apply_view_transform(
                    transform,
                    spacing,
                    if reuse { &mut scratch } else { &mut fresh },
                )?;
                let elapsed = start.elapsed().as_nanos();
                assert_eq!(black_box(&frame), &warm);
                if reuse {
                    assert_eq!(frame.rgba().as_ptr(), storage);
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
            "{side},{},{},{},11",
            baseline[5],
            candidate[5],
            scratch.rgba.capacity()
        )?;
    }
    std::fs::write(
        std::env::var("RITK_ORIENTATION_SCRATCH_COMPARISON")?,
        report,
    )?;
    Ok(())
}

#[test]
fn registered_frame_reuses_two_rgba_buffers_and_preserves_failed_frame() -> Result<()> {
    let root = tempfile::tempdir()?;
    let path = root.path().join("workspace.json");
    save_to_file(&fixture(&path)?, &path)?;
    let mut viewer = RegisteredViewer::open(&path)?;
    viewer.set_viewport(
        0,
        RegisteredViewport {
            overlay: Some(RegisteredImage::Secondary(0)),
            ..RegisteredViewport::default()
        },
    )?;
    let window = WindowLevel::new(-970., 60.);
    let map = NamedColorMap::Grayscale;
    let mut scratch = FrameRenderScratch::default();
    let mut frame = PresentationFrame::empty();
    for (axis, slice) in [(0, 1), (1, 2), (2, 3)] {
        for rotation in [RotationSteps::Zero, RotationSteps::Ninety] {
            let user = ViewTransform {
                rotation,
                ..ViewTransform::default()
            };
            let (expected, orientation) = viewer.render_frame(0, axis, slice, window, map, user)?;
            for _ in 0..2 {
                assert_eq!(
                    viewer.render_frame_into(
                        [0, axis, slice],
                        window,
                        map,
                        user,
                        &mut frame,
                        &mut scratch,
                    )?,
                    orientation
                );
                assert_eq!(frame, expected);
            }
            let raw = scratch.rgba.as_ptr();
            let published = frame.rgba().as_ptr();
            assert_ne!(raw, published);
            viewer.render_frame_into(
                [0, axis, slice],
                window,
                map,
                user,
                &mut frame,
                &mut scratch,
            )?;
            assert_eq!(frame, expected);
            if orientation.is_identity() {
                assert_eq!(frame.rgba().as_ptr(), raw);
                assert_eq!(scratch.rgba.as_ptr(), published);
            } else {
                assert_eq!(frame.rgba().as_ptr(), published);
                assert_eq!(scratch.rgba.as_ptr(), raw);
            }
        }
    }
    let before = frame.clone();
    assert!(viewer
        .render_frame_into(
            [0, 0, usize::MAX],
            window,
            map,
            ViewTransform::default(),
            &mut frame,
            &mut scratch,
        )
        .is_err());
    assert_eq!(frame, before);
    Ok(())
}

#[test]
#[ignore = "explicit same-runner registered frame storage comparison"]
fn registered_frame_storage_release_comparison() -> Result<()> {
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
    let mut report = String::from("view,rotation,baseline_ns,candidate_ns,raw_capacity\n");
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
        for (angle, rotation) in [(0, RotationSteps::Zero), (90, RotationSteps::Ninety)] {
            let user = ViewTransform {
                rotation,
                ..ViewTransform::default()
            };
            let mut old_scratch = FrameRenderScratch::default();
            let mut scratch = FrameRenderScratch::default();
            let (expected, orientation) = viewer.render_frame_with_scratch(
                [0, 0, 1],
                window,
                map,
                user,
                &mut old_scratch,
            )?;
            let mut frame = PresentationFrame::empty();
            for _ in 0..2 {
                viewer.render_frame_into([0, 0, 1], window, map, user, &mut frame, &mut scratch)?;
            }
            let mut baseline = [0; 9];
            let mut candidate = [0; 9];
            for i in 0..9 {
                for reuse in [i % 2 == 0, i % 2 != 0] {
                    let start = Instant::now();
                    if reuse {
                        let actual = viewer.render_frame_into(
                            [0, 0, 1],
                            window,
                            map,
                            user,
                            &mut frame,
                            &mut scratch,
                        )?;
                        black_box(&frame);
                        candidate[i] = start.elapsed().as_nanos();
                        assert_eq!((actual, &frame), (orientation, &expected));
                    } else {
                        let (fresh, actual) = viewer.render_frame_with_scratch(
                            [0, 0, 1],
                            window,
                            map,
                            user,
                            &mut old_scratch,
                        )?;
                        black_box(&fresh);
                        baseline[i] = start.elapsed().as_nanos();
                        assert_eq!((actual, &fresh), (orientation, &expected));
                    }
                }
            }
            baseline.sort_unstable();
            candidate.sort_unstable();
            writeln!(
                report,
                "{name},{angle},{},{},{}",
                baseline[4],
                candidate[4],
                scratch.rgba.capacity()
            )?;
        }
    }
    std::fs::write(std::env::var("RITK_FRAME_STORAGE_COMPARISON")?, report)?;
    Ok(())
}
