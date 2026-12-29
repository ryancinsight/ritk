//! Native window and offscreen capture entry points using one session lifecycle.
use super::*;

/// Run one loaded DICOM study through the Métis native session.
///
/// RITK opens and decodes `initial_path`, optionally selecting
/// `initial_series_uid` after discovery, applies its existing hanging protocol
/// and window/level rules, and renders the three orthogonal slices. The
/// Projection layouts add a display-only fourth panel using the selected RITK
/// scalar statistic (`maximum`, `minimum`, or `average`).
/// The Métis host owns the visible window, finite event wait, framebuffer
/// presentation and terminal cleanup. When `capture` is supplied, the window
/// is hidden and the session closes after its first idle event batch, then
/// writes the final composed RITK framebuffer. Non-Windows
/// captures use a bounded offscreen surface. Interactive sessions use
/// Win32, AppKit, Wayland or X11 through Métis.
///
/// # Errors
/// Returns a DICOM load, frame conversion, native-host, or capture error. A
/// missing path and a host destruction before a requested capture are errors.
/// A capture-only invocation without a capture destination also returns an error.
#[must_use = "the session outcome records host and viewer transitions"]
pub fn run_native_viewer(
    initial_path: impl AsRef<Path>,
    initial_series_uid: Option<&str>,
    capture: Option<&Path>,
    presentation_mode: NativePresentationMode,
    capture_application: bool,
) -> Result<NativeViewerOutcome> {
    run_native_session(
        Some(initial_path.as_ref()),
        initial_series_uid,
        capture,
        NativePresentationSelection::Fixed(presentation_mode),
        capture_application,
        None,
    )
}

/// Run two DICOM series in side-by-side comparison panels.
///
/// RITK discovers the startup study, loads `initial_series_uid` into panel 1,
/// and loads `comparison_series_uid` into panel 2. The two panels retain
/// independent slice, zoom, pan and cine state. Both identifiers must name
/// different series in the selected study directory. Hosts without an interactive adapter require
/// a capture destination.
///
/// # Errors
/// Returns an error if either series is absent, the identifiers are equal, a
/// series cannot be decoded, or the native host cannot present the window.
#[must_use = "the session outcome records host and viewer transitions"]
pub fn run_native_comparison_viewer(
    initial_path: impl AsRef<Path>,
    initial_series_uid: &str,
    comparison_series_uid: &str,
    capture: Option<&Path>,
    presentation_mode: NativePresentationMode,
    capture_application: bool,
) -> Result<NativeViewerOutcome> {
    run_native_session(
        Some(initial_path.as_ref()),
        Some(initial_series_uid),
        capture,
        NativePresentationSelection::Fixed(presentation_mode),
        capture_application,
        Some(comparison_series_uid),
    )
}

/// Run a loaded DICOM study with the responsive one-, two- or four-pane layout.
///
/// This additive entrypoint keeps [`NativePresentationMode`] exhaustive for
/// existing callers while exposing the new responsive host workflow without
/// changing that public enum's variants.
///
/// # Errors
/// Returns the same DICOM load, frame conversion, native-host, and capture
/// errors as [`run_native_viewer`]. Hosts without an interactive adapter require a capture destination.
#[must_use = "the session outcome records host and viewer transitions"]
pub fn run_native_responsive_viewer(
    initial_path: impl AsRef<Path>,
    initial_series_uid: Option<&str>,
    capture: Option<&Path>,
    capture_application: bool,
) -> Result<NativeViewerOutcome> {
    run_native_session(
        Some(initial_path.as_ref()),
        initial_series_uid,
        capture,
        NativePresentationSelection::Responsive,
        capture_application,
        None,
    )
}

pub(crate) fn run_native_session(
    initial_path: Option<&Path>,
    initial_series_uid: Option<&str>,
    capture: Option<&Path>,
    presentation_mode: NativePresentationSelection,
    capture_application: bool,
    comparison_series_uid: Option<&str>,
) -> Result<NativeViewerOutcome> {
    present(
        initial_path,
        initial_series_uid,
        capture,
        presentation_mode,
        capture_application,
        comparison_series_uid,
        None,
    )
}

pub(super) fn present(
    initial_path: Option<&Path>,
    initial_series_uid: Option<&str>,
    capture: Option<&Path>,
    presentation_mode: NativePresentationSelection,
    capture_application: bool,
    comparison_series_uid: Option<&str>,
    review: Option<super::review::Review>,
) -> Result<NativeViewerOutcome> {
    #[cfg(not(any(windows, target_os = "macos", target_os = "linux")))]
    anyhow::ensure!(
        capture.is_some(),
        "interactive Métis host requires Windows, macOS or Linux, supply a capture destination"
    );
    let observation = Arc::new(NativeViewerObservation::default());
    // Only ordinary interactive folders can select the first ready set.
    // Captures, review plans and explicit UIDs require the full catalog.
    let stream = initial_path.is_some_and(Path::is_dir)
        && initial_series_uid.is_none()
        && comparison_series_uid.is_none()
        && capture.is_none()
        && review.is_none();
    let mut session = startup::create_session(
        initial_path.filter(|_| !stream),
        initial_series_uid,
        capture.is_some(),
        presentation_mode,
        capture_application,
        comparison_series_uid,
        Arc::clone(&observation),
    )?;
    if let Some(path) = initial_path.filter(|_| stream) {
        session.begin_study_open_path(path.to_owned())?;
        session.refresh_frame()?;
    }
    if let Some(settings) = review {
        settings.apply(&mut session, initial_series_uid)?;
    }
    present_session(session, capture, &observation)
}

/// Start an OpenSDT Patient tab backed by a private local workspace catalog.
///
/// # Errors
/// Returns an error if the database or native host is unavailable.
pub fn run_native_patient_viewer(
    database: &Path,
    capture: Option<&Path>,
) -> Result<NativeViewerOutcome> {
    #[cfg(not(any(windows, target_os = "macos", target_os = "linux")))]
    anyhow::ensure!(
        capture.is_some(),
        "this host requires a capture destination"
    );
    let observation = Arc::new(NativeViewerObservation::default());
    let mut session = startup::create_session(
        None,
        None,
        capture.is_some(),
        NativePresentationSelection::Responsive,
        capture.is_some(),
        None,
        Arc::clone(&observation),
    )?;
    session.anonymize_overlay = capture.is_some();
    session.patient_tab = Some(super::patient::PatientTab::open(database)?);
    session.refresh_frame()?;
    present_session(session, capture, &observation)
}

pub(super) fn present_session(
    session: NativeViewerSession,
    capture: Option<&Path>,
    observation: &NativeViewerObservation,
) -> Result<NativeViewerOutcome> {
    #[cfg(windows)]
    let config = WindowConfig::with_visibility(
        PRODUCT_NAME,
        INITIAL_WIDTH,
        INITIAL_HEIGHT,
        if capture.is_some() {
            WindowVisibility::Hidden
        } else {
            WindowVisibility::Visible
        },
    )?;
    #[cfg(windows)]
    run_native_application(&config, session, EVENT_WAIT)
        .map_err(|error| anyhow!("Métis native viewer host failed: {error}"))?;

    #[cfg(not(windows))]
    if capture.is_some() {
        super::headless::run(session)?;
    } else {
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        {
            #[cfg(target_os = "linux")]
            anyhow::ensure!(
                ["DISPLAY", "WAYLAND_DISPLAY", "WAYLAND_SOCKET"]
                    .iter()
                    .any(|key| std::env::var_os(key).is_some_and(|value| !value.is_empty())),
                "AsterSlice needs a Wayland or X11 session. Start from a desktop terminal or use --capture."
            );
            let config = WindowConfig::new(PRODUCT_NAME, INITIAL_WIDTH, INITIAL_HEIGHT)?;
            run_native_application(&config, session, EVENT_WAIT)
                .map_err(|error| anyhow!("Métis native viewer host failed: {error}"))?;
        }
        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        anyhow::bail!("no interactive Métis host on this target, supply a capture destination");
    }

    let final_frame = observation
        .final_frame
        .lock()
        .map_err(|_| anyhow!("native viewer observation lock was poisoned"))?
        .take();
    if let Some(output) = capture {
        if observation.destroyed.load(Ordering::Relaxed) {
            return Err(anyhow!(
                "native viewer was destroyed before capture completed"
            ));
        }
        let frame = final_frame
            .as_ref()
            .ok_or_else(|| anyhow!("native viewer closed without a final frame"))?;
        save_capture(frame, output)?;
    }

    let snapshot = observation
        .snapshot
        .lock()
        .map_err(|_| anyhow!("native viewer snapshot lock was poisoned"))?
        .take()
        .ok_or_else(|| anyhow!("native viewer completed without a presentation snapshot"))?;
    let zoom = f32::from_bits(observation.zoom_bits.load(Ordering::Relaxed));
    Ok(NativeViewerOutcome {
        snapshot,
        surface_width: observation.surface_width.load(Ordering::Relaxed),
        surface_height: observation.surface_height.load(Ordering::Relaxed),
        initial_frame_width: observation.initial_frame_width.load(Ordering::Relaxed),
        initial_frame_height: observation.initial_frame_height.load(Ordering::Relaxed),
        view_count: 3,
        presented_frames: observation.presented_frames.load(Ordering::Relaxed),
        event_batches: observation.event_batches.load(Ordering::Relaxed),
        translated_events: observation.translated_events.load(Ordering::Relaxed),
        frame_generations: observation.frame_generations.load(Ordering::Relaxed),
        last_slice: observation.last_slice.load(Ordering::Relaxed),
        zoom,
        dpi: observation.dpi.load(Ordering::Relaxed),
        minimized: observation.minimized.load(Ordering::Relaxed),
        destroyed: observation.destroyed.load(Ordering::Relaxed),
    })
}
