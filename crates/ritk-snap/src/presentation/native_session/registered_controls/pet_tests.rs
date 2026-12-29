//! Native PET readout regressions using a source-qualified Part 10 series.

use super::super::{startup::create_session, NativeViewerObservation};
use super::{painting::uptake_label, RegisteredImage};
use crate::launch::{NativePresentationMode, NativePresentationSelection};
use crate::render::registered_slice::RegisteredViewport;
use crate::session::{save_to_file, workspace::tests::pet::classic_pet};
use anyhow::{Context, Result};
use std::sync::Arc;

#[test]
fn registered_pet_cursor_uses_source_units_and_visible_layers() -> Result<()> {
    let root = tempfile::tempdir()?;
    let path = root.path().join("workspace.json");
    let mut snapshot = classic_pet(&path)?;
    snapshot.viewer_state.slice_index = 1;
    snapshot.coronal_slice = 0;
    snapshot.sagittal_slice = 2;
    snapshot.show_crosshair = true;
    save_to_file(&snapshot, &path)?;
    let mut viewer = create_session(
        Some(&path),
        None,
        false,
        NativePresentationSelection::Fixed(NativePresentationMode::OrthogonalWithMip),
        true,
        None,
        Arc::new(NativeViewerObservation::default()),
    )?;
    let state = viewer.registered.as_mut().context("registered PET")?;
    let pt = RegisteredImage::Secondary(0);
    let point = [1, 0, 2];
    let sample = state.model.sample_suvbw(pt, point)?;
    assert_eq!(uptake_label("Mix", 1, sample), "Mix 2 SUVbw 2.500");
    assert_eq!(uptake_label("Base", 1, None), "Base 2 SUVbw N/A");
    assert_eq!(uptake_label("Base", 1, Some(0.)), "Base 2 SUVbw 0.000");
    assert_eq!(uptake_label("Mix", 1, Some(0.0001)), "Mix 2 SUVbw 1.00e-4");

    let mut pane = RegisteredViewport {
        overlay: Some(pt),
        opacity: 0.,
        ..RegisteredViewport::default()
    };
    let mut draw = |settings, cursor| -> Result<_> {
        state.model.set_viewport(0, settings)?;
        let mut frame = viewer.framebuffer.clone();
        state.controls.render(
            &mut frame,
            &viewer.viewports,
            &state.model,
            [cursor, None, None],
            None,
            true,
        )?;
        Ok(frame)
    };
    let hidden = draw(pane, None)?;
    assert!(draw(pane, Some(point))?.pixels() == hidden.pixels());
    pane.opacity = 0.5;
    let fused = draw(pane, Some(point))?;
    assert!(fused.pixels() != draw(pane, None)?.pixels());
    let padding = draw(pane, Some([0; 3]))?;
    assert!(padding.pixels() != fused.pixels());
    assert!(padding.pixels() == draw(pane, Some([1, 0, 4]))?.pixels());
    assert!(draw(pane, Some([1, 0, 1]))?.pixels() != fused.pixels());
    pane.base = pt;
    pane.overlay = None;
    assert!(draw(pane, Some(point))?.pixels() != draw(pane, None)?.pixels());

    // Compose through the real session so the capture includes cursor routing,
    // primary-plane selection, image composition and window chrome together.
    state.model.set_viewport(1, pane)?;
    state.model.set_viewport(
        0,
        RegisteredViewport {
            overlay: Some(pt),
            ..RegisteredViewport::default()
        },
    )?;
    viewer.refresh_frame()?;
    let cursor = viewer.app.linked_cursor.context("linked cursor")?;
    assert_eq!(cursor.voxel(), point);
    if let Some(output) = std::env::var_os("RITK_REGISTERED_CAPTURE_DIR") {
        let output = std::path::PathBuf::from(output);
        std::fs::create_dir_all(&output)?;
        super::super::save_capture(&viewer.framebuffer, &output.join("registered-pet.png"))?;
    }
    let before = viewer.views.each_ref().map(|v| v.frame.clone());
    let state = viewer.registered.as_mut().context("registered PET")?;
    super::apply(&mut state.model, 0, super::Control::TogglePetPalette)?;
    assert_eq!(state.model.sample_suvbw(pt, point)?, sample);
    viewer.refresh_frame()?;
    assert_ne!(viewer.views[0].frame.rgba(), before[0].rgba());
    for (view, prior) in viewer.views.iter().zip(&before).skip(1) {
        assert_eq!(view.frame.rgba(), prior.rgba());
    }
    let state = viewer.registered.as_mut().context("registered PET")?;
    super::apply(&mut state.model, 0, super::Control::TogglePetPalette)?;
    viewer.refresh_frame()?;
    assert_eq!(viewer.views[0].frame.rgba(), before[0].rgba());
    Ok(())
}
