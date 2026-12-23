//! Compare cached native slices with the unconditional native renderer.

use super::*;
use crate::render::registered_slice::RegisteredImage;
use crate::session::{save_to_file, workspace::tests::fixture_with_shapes};

fn fresh_views(
    state: &RegisteredState,
    app: &SnapApp,
    axes: [usize; 3],
    views: &mut [RenderedView; 3],
) -> Result<()> {
    for (pane, (axis, view)) in axes.into_iter().zip(views.iter_mut()).enumerate() {
        frame::render_registered_view_into(
            app,
            &state.model,
            pane,
            axis,
            view,
            &mut FrameRenderScratch::default(),
        )?;
    }
    Ok(())
}

fn assert_views(actual: &[RenderedView; 3], expected: &[RenderedView; 3]) {
    for (a, b) in actual.iter().zip(expected) {
        assert_eq!(a.frame, b.frame);
        assert_eq!(a.axis, b.axis);
        assert_eq!(a.slice_index, b.slice_index);
        assert_eq!(a.slice_count, b.slice_count);
        assert_eq!(a.physical_plane, b.physical_plane);
        assert_eq!(a.source_size, b.source_size);
        assert_eq!(a.transform, b.transform);
        assert_eq!(
            a.window_level.center.to_bits(),
            b.window_level.center.to_bits()
        );
        assert_eq!(
            a.window_level.width.to_bits(),
            b.window_level.width.to_bits()
        );
        assert_eq!(a.registered, b.registered);
    }
}

#[test]
fn registered_cache_invalidates_only_changed_slice_inputs() -> Result<()> {
    use crate::session::workspace::tests::fixture;
    let root = tempfile::tempdir()?;
    let path = root.path().join("workspace.json");
    save_to_file(&fixture(&path)?, &path)?;
    let (mut app, mut state, _, mut views) =
        prepare(&path, NativePresentationSelection::Responsive)?;
    let mut expected = frame::empty_orthogonal_views()?;
    let axes = [0, 1, 2];
    assert_eq!(state.refresh_views(&app, axes, &mut views)?, 0);
    fresh_views(&state, &app, axes, &mut expected)?;
    assert_views(&views, &expected);
    app.zoom = 1.25;
    app.show_crosshair = !app.show_crosshair;
    assert_eq!(state.refresh_views(&app, axes, &mut views)?, 0);
    let viewport = RegisteredViewport {
        overlay: Some(RegisteredImage::Secondary(0)),
        opacity: 0.7,
        ..RegisteredViewport::default()
    };
    state.model.set_viewport(1, viewport)?;
    assert_eq!(state.refresh_views(&app, axes, &mut views)?, 1);
    fresh_views(&state, &app, axes, &mut expected)?;
    assert_views(&views, &expected);
    app.colormap = if app.colormap == NamedColorMap::Hot {
        NamedColorMap::Grayscale
    } else {
        NamedColorMap::Hot
    };
    assert_eq!(state.refresh_views(&app, axes, &mut views)?, 3);
    fresh_views(&state, &app, axes, &mut expected)?;
    assert_views(&views, &expected);
    let old_slice = app.axis_slice_info(0).0;
    app.set_slice_for_axis(0, if old_slice == 0 { 1 } else { 0 });
    assert!(state.refresh_views(&app, axes, &mut views)? > 0);
    fresh_views(&state, &app, axes, &mut expected)?;
    assert_views(&views, &expected);
    app.view_transform = app.view_transform.rotate_cw();
    assert_eq!(state.refresh_views(&app, axes, &mut views)?, 3);
    let axes = [1, 0, 2];
    assert_eq!(state.refresh_views(&app, axes, &mut views)?, 2);
    fresh_views(&state, &app, axes, &mut expected)?;
    assert_views(&views, &expected);
    views[0].registered = false;
    assert_eq!(state.refresh_views(&app, axes, &mut views)?, 1);
    let (app, mut replacement, _, mut replacement_views) =
        prepare(&path, NativePresentationSelection::Responsive)?;
    assert_eq!(
        replacement.refresh_views(&app, [0, 1, 2], &mut replacement_views)?,
        0
    );
    assert_eq!(
        replacement.refresh_views(&app, axes, &mut replacement_views)?,
        2
    );
    fresh_views(&replacement, &app, axes, &mut expected)?;
    assert_views(&replacement_views, &expected);
    Ok(())
}

#[test]
fn registered_dirty_pane_reuses_subject_orientation() -> Result<()> {
    use super::super::{startup::create_session, NativeViewerObservation};
    use crate::session::workspace::tests::fixture;

    let root = tempfile::tempdir()?;
    let path = root.path().join("workspace.json");
    save_to_file(&fixture(&path)?, &path)?;
    let mut session = create_session(
        Some(&path),
        None,
        false,
        NativePresentationSelection::Fixed(NativePresentationMode::Orthogonal),
        true,
        None,
        Arc::new(NativeViewerObservation::default()),
    )?;
    let state = session.registered.as_mut().context("registered subject")?;
    let axes = [0, 1, 2];
    let app = &session.app;
    let views = &mut session.views;
    let mut expected = frame::empty_orthogonal_views()?;
    for opacity in [0.25, 0.75] {
        // This fixture has a nonidentity coronal reading orientation.
        // The source and presentation allocations stay in their own roles.
        assert!(!views[1].transform.is_identity());
        let source = state.orientation[1].rgba.as_ptr();
        let presented = views[1].frame.rgba().as_ptr();
        assert!(state.orientation[1].rgba.capacity() > 0);
        assert_ne!(source, presented);
        state.model.set_viewport(
            1,
            RegisteredViewport {
                overlay: Some(RegisteredImage::Secondary(0)),
                opacity,
                ..RegisteredViewport::default()
            },
        )?;
        assert_eq!(state.refresh_views(app, axes, views)?, 1);
        assert_eq!(state.orientation[1].rgba.as_ptr(), source);
        assert_eq!(views[1].frame.rgba().as_ptr(), presented);
        fresh_views(state, app, axes, &mut expected)?;
        assert_views(views, &expected);
        assert_eq!(state.refresh_views(app, axes, views)?, 0);
    }
    session.clear_registered();
    assert!(session.registered.is_none());
    Ok(())
}

#[test]
#[ignore = "explicit same-runner release comparison"]
fn registered_cache_release_comparison() -> Result<()> {
    use std::{fmt::Write as _, hint::black_box, time::Instant};
    let root = tempfile::tempdir()?;
    let path = root.path().join("workspace.json");
    save_to_file(
        &fixture_with_shapes(&path, [16, 512, 512], [32, 129, 385], [40., -166., 25.])?,
        &path,
    )?;
    let (app, mut state, _, mut views) = prepare(&path, NativePresentationSelection::Responsive)?;
    let axes = [0, 1, 2];
    let mut expected = frame::empty_orthogonal_views()?;
    let mut report = String::from("case,baseline_ns,candidate_ns,candidate_renders\n");
    for (name, changed_pane) in [
        ("unchanged", None),
        ("axial_mix", Some(0)),
        ("coronal_mix", Some(1)),
    ] {
        state.model.set_viewport(0, RegisteredViewport::default())?;
        state.model.set_viewport(1, RegisteredViewport::default())?;
        state.refresh_views(&app, axes, &mut views)?;
        let mut baseline = [0; 9];
        let mut candidate = [0; 9];
        for i in 0..9 {
            if let Some(pane) = changed_pane {
                state.model.set_viewport(
                    pane,
                    RegisteredViewport {
                        overlay: Some(RegisteredImage::Secondary(0)),
                        opacity: if i % 2 == 0 { 0.25 } else { 0.75 },
                        ..RegisteredViewport::default()
                    },
                )?;
            }
            for cached in [i % 2 == 0, i % 2 != 0] {
                let start = Instant::now();
                if cached {
                    let count = state.refresh_views(&app, axes, &mut views)?;
                    candidate[i] = start.elapsed().as_nanos();
                    assert_eq!(count, usize::from(changed_pane.is_some()));
                    black_box(&views);
                } else {
                    fresh_views(&state, &app, axes, &mut expected)?;
                    baseline[i] = start.elapsed().as_nanos();
                    black_box(&expected);
                }
            }
            assert_views(&views, &expected);
        }
        baseline.sort_unstable();
        candidate.sort_unstable();
        writeln!(
            report,
            "{name},{},{},{}",
            baseline[4],
            candidate[4],
            usize::from(changed_pane.is_some())
        )?;
    }
    // Reproduce the predecessor's discarded admission renders, then its
    // first native refresh. Both paths use the same already admitted model;
    // this measures the startup rendering stage, not asset decoding or I/O.
    for pane in 0..3 {
        state
            .model
            .set_viewport(pane, RegisteredViewport::default())?;
    }
    let mut baseline = [0; 9];
    let mut candidate = [0; 9];
    for i in 0..9 {
        let mut old_views = frame::empty_orthogonal_views()?;
        let mut new_views = frame::empty_orthogonal_views()?;
        for retained in [i % 2 == 0, i % 2 != 0] {
            state.pane_keys = [None; 3];
            let start = Instant::now();
            if retained {
                assert_eq!(state.refresh_views(&app, axes, &mut new_views)?, 3);
                assert_eq!(state.refresh_views(&app, axes, &mut new_views)?, 0);
                candidate[i] = start.elapsed().as_nanos();
                black_box(&new_views);
            } else {
                for axis in 0..3 {
                    black_box(state.model.render_frame(
                        axis,
                        axis,
                        app.displayed_plane(axis),
                        app.viewer_state.window_level(),
                        app.colormap,
                        app.view_transform,
                    )?);
                }
                assert_eq!(state.refresh_views(&app, axes, &mut old_views)?, 3);
                baseline[i] = start.elapsed().as_nanos();
                black_box(&old_views);
            }
        }
        assert_views(&new_views, &old_views);
    }
    baseline.sort_unstable();
    candidate.sort_unstable();
    writeln!(report, "startup_render,{},{},3", baseline[4], candidate[4])?;
    std::fs::write(std::env::var("RITK_PANE_CACHE_COMPARISON")?, report)?;
    Ok(())
}
