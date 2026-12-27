//! A real pending import belongs to the viewer. Only an explicit cancellation
//! of that import may discard it. scripts/native_picker_smoke.py also opens and
//! dismisses the OS picker while this same operation is pending.

use super::super::{
    startup, window_controls::WindowAction, NativePresentationMode, NativePresentationSelection,
    NativeViewerObservation, NativeViewerSession,
};
use crate::synthetic::fusion::{write, PRIMARY, SECONDARY};
use anyhow::{Context, Result};
use std::sync::Arc;

fn sources(viewer: &NativeViewerSession) -> [Arc<Vec<f32>>; 2] {
    [&viewer.app, &viewer.compare_panels[0].app]
        .map(|app| Arc::clone(&app.loaded.as_ref().expect("missing source volume").data))
}

#[test]
fn pending_import_cancellation_preserves_both_sources() -> Result<()> {
    let _trace = crate::tests::trace();
    let arrange = tracing::info_span!("arrange").entered();
    let dir = tempfile::tempdir()?;
    write(dir.path())?;
    let mut viewer = startup::create_session(
        Some(dir.path()),
        Some(PRIMARY),
        false,
        NativePresentationSelection::Fixed(NativePresentationMode::Orthogonal),
        false,
        Some(SECONDARY),
        Arc::new(NativeViewerObservation::default()),
    )?;
    viewer.active_panel = 1;
    viewer.begin_add_study_path(dir.path().to_owned())?;
    viewer.refresh_frame()?;
    let indices = (
        viewer.primary_series_index,
        viewer.compare_panels[0].series_index,
    );
    let selected = sources(&viewer);
    let assert_sources = |viewer: &NativeViewerSession| {
        assert_eq!(viewer.active_panel, 1);
        assert_eq!(
            indices,
            (
                viewer.primary_series_index,
                viewer.compare_panels[0].series_index
            )
        );
        for (original, current) in selected.iter().zip(sources(viewer)) {
            assert!(Arc::ptr_eq(original, &current));
        }
    };
    let pending = std::ptr::from_ref(viewer.import.as_deref().context("missing import")?);
    let progress = viewer.window_chrome.progress.context("missing progress")?;
    let status = viewer.active_app().status_message.clone();
    let before = viewer.framebuffer.pixels().to_vec();
    drop(arrange);

    let act = tracing::info_span!("act").entered();
    if let Some(mode) = std::env::var_os("RITK_PICKER_SMOKE") {
        let (action, expected_error): (WindowAction, Option<&str>) = match mode.to_str() {
            Some("folder") => (WindowAction::OpenStudy, None),
            Some("file") => (WindowAction::OpenRegisteredWorkspace, None),
            #[cfg(target_os = "linux")]
            Some("missing") => (WindowAction::OpenStudy, Some("Install Zenity")),
            #[cfg(target_os = "linux")]
            Some("display") => (
                WindowAction::OpenRegisteredWorkspace,
                Some("Zenity chooser failed"),
            ),
            _ => anyhow::bail!("unexpected picker smoke mode"),
        };
        let changed = viewer.apply_window_action(action)?;
        if let Some(reason) = expected_error {
            assert!(changed);
            assert!(
                viewer.active_app().status_message.contains(reason),
                "{}",
                viewer.active_app().status_message
            );
        } else {
            assert!(
                !changed,
                "cancelled dialog reported a change: {}",
                viewer.active_app().status_message
            );
            assert_eq!(viewer.active_app().status_message, status);
            viewer.refresh_frame()?;
            assert_eq!(viewer.framebuffer.pixels(), before);
        }
        assert_eq!(viewer.window_chrome.progress, Some(progress));
        assert_eq!(
            std::ptr::from_ref(
                viewer
                    .import
                    .as_deref()
                    .context("import was cancelled by dialog")?
            ),
            pending
        );
        assert_sources(&viewer);
    }
    let cancelled = viewer.apply_window_action(WindowAction::CancelInteraction)?;
    drop(act);

    let _assert = tracing::info_span!("assert").entered();
    assert!(cancelled);
    assert!(viewer.import.is_none() && viewer.window_chrome.progress.is_none());
    assert_sources(&viewer);
    Ok(())
}
