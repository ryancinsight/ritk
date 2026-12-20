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
fn registered_direct_rgba_matches_two_pass_frames() -> Result<()> {
    let root = tempfile::tempdir()?;
    let path = root.path().join("workspace.json");
    save_to_file(&fixture(&path)?, &path)?;
    let mut viewer = RegisteredViewer::open(&path)?;
    let window = WindowLevel::new(-970., 60.);
    let map = NamedColorMap::Grayscale;
    let mut scratch = FrameRenderScratch::default();
    let mut actual = PresentationFrame::empty();
    for base in [RegisteredImage::Primary, RegisteredImage::Secondary(0)] {
        for overlay in [None, Some(RegisteredImage::Secondary(0))] {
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
                    for rotation in [
                        RotationSteps::Zero,
                        RotationSteps::Ninety,
                        RotationSteps::OneEighty,
                        RotationSteps::TwoSeventy,
                    ] {
                        for flip_h in [false, true] {
                            for flip_v in [false, true] {
                                let user = ViewTransform {
                                    flip_h,
                                    flip_v,
                                    rotation,
                                };
                                let (expected, orientation) =
                                    viewer.render_frame(0, axis, slice, window, map, user)?;
                                let observed = viewer.render_frame_into(
                                    [0, axis, slice],
                                    window,
                                    map,
                                    user,
                                    &mut actual,
                                    &mut scratch,
                                )?;
                                assert_eq!(observed, orientation);
                                assert_eq!(actual, expected);
                            }
                        }
                    }
                }
            }
        }
    }
    let saved = actual.clone();
    let pointer = actual.rgba().as_ptr();
    assert!(viewer
        .render_frame_into(
            [0, 0, usize::MAX],
            window,
            map,
            ViewTransform::default(),
            &mut actual,
            &mut scratch,
        )
        .is_err());
    assert_eq!(actual, saved);
    assert_eq!(actual.rgba().as_ptr(), pointer);
    Ok(())
}

#[test]
#[ignore = "same-runner registered sampling and orientation comparison"]
fn registered_direct_rgba_release_comparison() -> Result<()> {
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
    let mut report = String::from("case,baseline_ns,candidate_ns,reuses,staging_bytes\n");
    for (name, rotation, overlay) in [
        ("primary", RotationSteps::Zero, None),
        ("rotated", RotationSteps::Ninety, None),
        (
            "fused",
            RotationSteps::Ninety,
            Some(RegisteredImage::Secondary(0)),
        ),
    ] {
        viewer.set_viewport(
            0,
            RegisteredViewport {
                overlay,
                ..RegisteredViewport::default()
            },
        )?;
        let user = ViewTransform {
            rotation,
            ..ViewTransform::default()
        };
        let mut actual = PresentationFrame::empty();
        let mut scratch = FrameRenderScratch::default();
        let mut baseline_scratch = FrameRenderScratch::default();
        for _ in 0..2 {
            viewer.render_frame_into([0, 0, 1], window, map, user, &mut actual, &mut scratch)?;
        }
        let mut baseline = [0; 11];
        let mut candidate = [0; 11];
        for i in 0..11 {
            let staging = scratch.rgba.as_ptr();
            let mut expected = None;
            for direct in [i % 2 == 0, i % 2 != 0] {
                let start = Instant::now();
                if direct {
                    let orientation = viewer.render_frame_into(
                        [0, 0, 1],
                        window,
                        map,
                        user,
                        &mut actual,
                        &mut scratch,
                    )?;
                    candidate[i] = start.elapsed().as_nanos();
                    black_box(orientation);
                    assert_eq!(actual.rgba().as_ptr(), staging);
                } else {
                    let frame = viewer.render_frame_with_scratch(
                        [0, 0, 1],
                        window,
                        map,
                        user,
                        &mut baseline_scratch,
                    )?;
                    baseline[i] = start.elapsed().as_nanos();
                    expected = Some(frame.0);
                }
            }
            assert_eq!(&actual, expected.as_ref().context("baseline frame")?);
        }
        baseline.sort_unstable();
        candidate.sort_unstable();
        writeln!(
            report,
            "{name},{},{},11,{}",
            baseline[5],
            candidate[5],
            scratch.rgba.capacity()
        )?;
    }
    std::fs::write(std::env::var("RITK_DIRECT_RGBA_COMPARISON")?, report)?;
    Ok(())
}

#[test]
#[ignore = "separate processes for peak RSS including identical fixture setup"]
fn registered_direct_rgba_process_memory() -> Result<()> {
    use crate::session::workspace::tests::fixture_with_shapes;
    use std::hint::black_box;

    let direct = match std::env::var("RITK_RGBA_MODE")?.as_str() {
        "baseline" => false,
        "direct" => true,
        _ => anyhow::bail!("unknown renderer"),
    };
    let root = tempfile::tempdir()?;
    let path = root.path().join("workspace.json");
    save_to_file(
        &fixture_with_shapes(&path, [3, 1024, 1024], [4, 8, 12], [42., 86.5, 25.])?,
        &path,
    )?;
    let viewer = RegisteredViewer::open(&path)?;
    let window = WindowLevel::new(2_000_000., 4_000_000.);
    let map = NamedColorMap::Grayscale;
    let user = ViewTransform {
        rotation: RotationSteps::Ninety,
        ..ViewTransform::default()
    };
    let mut frame = PresentationFrame::empty();
    let mut scratch = FrameRenderScratch::default();
    for i in 0..12 {
        let selection = [0, 0, i % 3];
        if direct {
            viewer.render_frame_into(selection, window, map, user, &mut frame, &mut scratch)?;
        } else {
            frame = viewer
                .render_frame_with_scratch(selection, window, map, user, &mut scratch)?
                .0;
        }
        assert_eq!(black_box(frame.rgba()).len(), 4 * 1024 * 1024);
    }
    Ok(())
}
