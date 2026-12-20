//! Native registered surface cache: exact frames, bounded ownership and revision lifecycle.

use super::super::{startup::create_session, NativeViewerObservation};
use super::*;
use crate::session::save_to_file;
use crate::session::workspace::{tests::fixture, FileRevision};
use anyhow::Context;
use std::{fmt::Write as _, path::PathBuf};

fn viewer(side: usize) -> Result<(tempfile::TempDir, PathBuf, NativeViewerSession)> {
    let directory = tempfile::tempdir()?;
    let path = directory.path().join("workspace.json");
    let mut snapshot = fixture(&path)?;
    if side > 1 {
        let mut mesh = String::new();
        for row in 0..side {
            for col in 0..side {
                let x = row as f64 / 8.;
                let y = col as f64 / 8.;
                let z = 0.25 * (x * 0.7).sin() * (y * 0.4).cos();
                writeln!(mesh, "v {} {} {}", 41. + x, 91.5 + y, 25. + z)?;
            }
        }
        for row in 0..side - 1 {
            for col in 0..side - 1 {
                let a = row * side + col + 1;
                let b = a + 1;
                let c = a + side;
                let d = c + 1;
                writeln!(mesh, "f {a} {b} {c}\nf {b} {d} {c}")?;
            }
        }
        std::fs::write(directory.path().join("surface.obj"), mesh)?;
        snapshot
            .registered_workspace
            .as_mut()
            .context("graph")?
            .meshes[0]
            .file = FileRevision::capture(&path, "surface.obj".into())?;
    }
    save_to_file(&snapshot, &path)?;
    let session = create_session(
        Some(&path),
        None,
        false,
        NativePresentationSelection::Fixed(NativePresentationMode::Orthogonal),
        true,
        None,
        Arc::new(NativeViewerObservation::default()),
    )?;
    Ok((directory, path, session))
}

fn frame(session: &NativeViewerSession) -> Result<&PresentationFrame> {
    Ok(&session
        .projection
        .as_ref()
        .context("surface projection")?
        .frame)
}

#[test]
fn registered_surface_cache_preserves_pixels_and_releases_on_restore() -> Result<()> {
    let (_directory, path, mut session) = viewer(1)?;
    let initial = frame(&session)?.clone();
    let initial_ptr = frame(&session)?.rgba().as_ptr();
    assert!(session.rotate_registered_surface(1, 0)?);
    let changed = frame(&session)?.clone();
    let changed_ptr = frame(&session)?.rgba().as_ptr();
    assert_ne!(initial, changed);
    assert!(session.rotate_registered_surface(-1, 0)?);
    assert_eq!(frame(&session)?, &initial);
    assert_eq!(frame(&session)?.rgba().as_ptr(), initial_ptr);
    assert!(session.rotate_registered_surface(1, 0)?);
    assert_eq!(frame(&session)?, &changed);
    assert_eq!(frame(&session)?.rgba().as_ptr(), changed_ptr);

    // Unchanged angle and clamped elevation must not allocate a new frame.
    assert!(!session.rotate_registered_surface(0, 0)?);
    assert_eq!(frame(&session)?.rgba().as_ptr(), changed_ptr);
    assert!(session.rotate_registered_surface(0, 127)?);
    let clamped_ptr = frame(&session)?.rgba().as_ptr();
    assert!(!session.rotate_registered_surface(0, 1)?);
    assert_eq!(frame(&session)?.rgba().as_ptr(), clamped_ptr);
    {
        let state = session.registered.as_ref().context("subject")?;
        assert_eq!(state.camera, [50., 85.]);
        let expected = render_surface(state.surface.as_ref().context("scene")?, state.camera)?;
        assert_eq!(frame(&session)?, &expected.frame);
        assert_eq!(
            state
                .previous_surface
                .as_ref()
                .context("cache")?
                .1
                .frame
                .rgba()
                .len(),
            512 * 512 * 4
        );
    }
    // Restoring a revision replaces the state; no old subject frame survives.
    session.open_registered_path(&path)?;
    assert!(session
        .registered
        .as_ref()
        .context("subject")?
        .previous_surface
        .is_none());
    assert_eq!(frame(&session)?, &initial);
    Ok(())
}

#[test]
#[ignore = "explicit same-runner release comparison"]
fn registered_surface_cache_release_comparison() -> Result<()> {
    use std::{hint::black_box, time::Instant};
    let (_directory, _, mut session) = viewer(96)?;
    let mut baseline = [0; 11];
    let mut candidate = [0; 11];
    // Warm both camera frames. The same immutable 18,050-triangle input
    // and 512×512 output are used for every timed comparison.
    assert!(session.rotate_registered_surface(1, 0)?);
    for i in 0..11 {
        let direction = if i % 2 == 0 { -1 } else { 1 };
        let angle = if direction == -1 { 35. } else { 50. };
        let expected = {
            let state = session.registered.as_ref().context("subject")?;
            let start = Instant::now();
            let expected = render_surface(state.surface.as_ref().context("scene")?, [angle, 25.])?;
            baseline[i] = start.elapsed().as_nanos();
            expected
        };
        let start = Instant::now();
        assert!(session.rotate_registered_surface(direction, 0)?);
        candidate[i] = start.elapsed().as_nanos();
        assert_eq!(black_box(frame(&session)?), &expected.frame);
    }
    baseline.sort_unstable();
    candidate.sort_unstable();
    let mut report = String::from(
        "case,triangles,width,height,baseline_ns,candidate_ns,additional_rgba_bytes,\
         samples,hits,baseline_total_ns,candidate_total_ns,baseline_max_ns,candidate_max_ns\n",
    );
    append_measurements(&mut report, "alternating", 11, &baseline, &candidate)?;
    // Start each workload from a newly restored subject. Otherwise the
    // preceding alternating sequence leaves its next angle cached and
    // the supposedly all-miss sweep starts with a cache hit.
    for (name, directions, expected_hits) in [
        ("miss", [1; 11], 0),
        ("mixed", [1, 1, -1, 1, 1, -1, 1, 1, -1, 1, 1], 6),
    ] {
        let (_directory, _, mut session) = viewer(96)?;
        let mut hits = 0;
        for (i, direction) in directions.into_iter().enumerate() {
            let state = session.registered.as_ref().context("subject")?;
            let angle = (state.camera[0] + f64::from(direction) * 15.).rem_euclid(360.);
            let cached = state
                .previous_surface
                .as_ref()
                .filter(|(camera, _)| *camera == [angle, 25.])
                .map(|(_, projection)| projection.frame.rgba().as_ptr());
            let expected = {
                let start = Instant::now();
                let expected =
                    render_surface(state.surface.as_ref().context("scene")?, [angle, 25.])?;
                baseline[i] = start.elapsed().as_nanos();
                expected
            };
            let start = Instant::now();
            assert!(session.rotate_registered_surface(direction, 0)?);
            candidate[i] = start.elapsed().as_nanos();
            assert_eq!(black_box(frame(&session)?), &expected.frame);
            if let Some(pointer) = cached {
                assert_eq!(frame(&session)?.rgba().as_ptr(), pointer);
                hits += 1;
            }
        }
        assert_eq!(hits, expected_hits);
        baseline.sort_unstable();
        candidate.sort_unstable();
        append_measurements(&mut report, name, hits, &baseline, &candidate)?;
    }
    std::fs::write(std::env::var("RITK_SURFACE_CACHE_COMPARISON")?, report)?;
    Ok(())
}

// Totals expose the cost of the whole interaction sequence: a median
// alone can hide every miss when a majority of operations are hits.
fn append_measurements(
    report: &mut String,
    name: &str,
    hits: usize,
    baseline: &[u128; 11],
    candidate: &[u128; 11],
) -> Result<()> {
    writeln!(
        report,
        "{name},18050,512,512,{},{},1048576,11,{hits},{},{},{},{}",
        baseline[5],
        candidate[5],
        baseline.iter().sum::<u128>(),
        candidate.iter().sum::<u128>(),
        baseline[10],
        candidate[10]
    )?;
    Ok(())
}

#[test]
fn registered_surface_cache_failed_restore_and_close() -> Result<()> {
    let (_directory, path, mut session) = viewer(1)?;
    assert!(session.rotate_registered_surface(1, 0)?);
    let current = frame(&session)?.rgba().as_ptr();
    let previous = session
        .registered
        .as_ref()
        .context("subject")?
        .previous_surface
        .as_ref()
        .context("cache")?
        .1
        .frame
        .rgba()
        .as_ptr();
    assert!(session
        .open_registered_path(&path.with_file_name("missing.json"))
        .is_err());
    assert_eq!(frame(&session)?.rgba().as_ptr(), current);
    assert!(session.rotate_registered_surface(-1, 0)?);
    assert_eq!(frame(&session)?.rgba().as_ptr(), previous);
    session.clear_registered();
    assert!(session.registered.is_none());
    assert!(session.projection.is_none());
    assert!(!session.rotate_registered_surface(1, 0)?);
    Ok(())
}
