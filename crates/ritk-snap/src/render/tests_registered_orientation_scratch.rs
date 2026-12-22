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
