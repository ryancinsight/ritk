//! Native projection dispatch and completed-frame checks.
use super::super::NativeViewerSession;
use super::*;
use crate::launch::{NativePresentationMode, NativePresentationSelection};
use crate::presentation::{PointerButton, PresentationEvent, PresentationModifiers};
use crate::render::gpu_volume::GpuVolumeRenderer;
use std::sync::Arc;
use std::time::{Duration, Instant};

#[test]
fn native_interactive_volume_gpu_matches_cpu() -> Result<()> {
    let Some(renderer) = GpuVolumeRenderer::try_create() else {
        anyhow::ensure!(
            std::env::var_os("RITK_REQUIRE_NVIDIA").is_none()
                && std::env::var_os("WGPU_BACKEND").is_none(),
            "requested projection adapter unavailable"
        );
        return Ok(());
    };
    let mut app = SnapApp::default();
    let mut volume = tests::scalar_volume();
    volume.shape = [16, 512, 512];
    volume.data = Arc::new((0..16 * 512 * 512).map(|i| (i % 401) as f32).collect());
    app.load_volume(volume.clone(), "synthetic GPU volume".to_owned());
    let mut viewer = NativeViewerSession::new_with_browser(
        app,
        Arc::default(),
        false,
        NativePresentationSelection::Fixed(NativePresentationMode::OrthogonalWithVr),
        false,
        None,
        None,
    )?;
    viewer.projection_scratch.gpu.enable(renderer);
    let window = window_level_for_app(&viewer.app);
    let map = viewer.app.colormap;
    let mut times = Vec::new();
    let right = viewer.viewports[1].panel_rect()?;
    let bottom = viewer.viewports[2].panel_rect()?;
    for step in 0..8 {
        let column = if step % 2 == 0 { 0 } else { 2 };
        let x = f64::from(right.x + right.width - 171 + 66 * column);
        let y = f64::from(bottom.y + 60);
        let button = PointerButton::Left;
        let events = vec![
            PresentationEvent::PointerDown {
                x,
                y,
                button,
                modifiers: PresentationModifiers::NONE,
            },
            PresentationEvent::PointerUp { x, y, button },
        ];
        let started = Instant::now();
        viewer.reduce_events(events.into_boxed_slice(), 0.)?;
        while viewer.projection_scratch.gpu.pending() {
            anyhow::ensure!(started.elapsed() < Duration::from_secs(15), "GPU timeout");
            viewer.reduce_events(Box::new([]), 0.)?;
            std::thread::yield_now();
        }
        let elapsed = started.elapsed().as_nanos();
        anyhow::ensure!(viewer.projection_scratch.gpu.completed(), "CPU fallback");
        let opacity = if column == 0 { 0.03 } else { 0.12 };
        assert_eq!(viewer.window_chrome.volume_opacity(), opacity);
        let expected = render_vr_axial_rgba(&volume, window, map, opacity);
        let frame = &viewer.projection.as_ref().context("VR frame")?.frame;
        assert_eq!(frame.rgba().len(), expected.pixels().len());
        let delta = frame
            .rgba()
            .iter()
            .zip(expected.pixels())
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .context("empty projection")?;
        assert!(delta <= 2, "GPU channel difference {delta}");
        times.push((step, elapsed, delta));
    }
    if let Some(path) = std::env::var_os("RITK_INTERACTIVE_REPORT") {
        std::fs::write(path, format!("{times:?}"))?;
    }
    Ok(())
}
