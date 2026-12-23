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
    let mut volume = tests::scalar_volume();
    let side = if cfg!(debug_assertions) { 64 } else { 512 };
    volume.shape = [16, side, side];
    volume.data = Arc::new((0..16 * side * side).map(|i| (i % 401) as f32).collect());
    let session = || {
        let mut app = SnapApp::default();
        app.load_volume(volume.clone(), "synthetic GPU volume".to_owned());
        NativeViewerSession::new_with_browser(
            app,
            Arc::default(),
            false,
            NativePresentationSelection::Fixed(NativePresentationMode::OrthogonalWithVr),
            false,
            None,
            None,
        )
    };
    let mut viewer = session()?;
    let mut cpu = session()?;
    viewer.projection_scratch.gpu.enable(renderer);
    let mut times = Vec::new();
    let right = viewer.viewports[1].panel_rect()?;
    let bottom = viewer.viewports[2].panel_rect()?;
    for step in 0..8 {
        let column = if step % 2 == 0 { 0 } else { 2 };
        let x = f64::from(right.x + right.width - 171 + 66 * column);
        let y = f64::from(bottom.y + 60);
        let button = PointerButton::Left;
        let measure = |host: &mut NativeViewerSession| -> Result<u128> {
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
            host.reduce_events(events.into_boxed_slice(), 0.)?;
            while host.projection_scratch.gpu.pending() {
                anyhow::ensure!(started.elapsed() < Duration::from_secs(15), "GPU timeout");
                host.reduce_events(Box::new([]), 0.)?;
                std::thread::yield_now();
            }
            Ok(started.elapsed().as_nanos())
        };
        let (gpu_ns, cpu_ns) = if step % 4 < 2 {
            (measure(&mut viewer)?, measure(&mut cpu)?)
        } else {
            let cpu_ns = measure(&mut cpu)?;
            (measure(&mut viewer)?, cpu_ns)
        };
        anyhow::ensure!(viewer.projection_scratch.gpu.completed(), "CPU fallback");
        let opacity = if column == 0 { 0.03 } else { 0.12 };
        assert_eq!(viewer.window_chrome.volume_opacity(), opacity);
        assert_eq!(cpu.window_chrome.volume_opacity(), opacity);
        let expected = &cpu.projection.as_ref().context("CPU frame")?.frame;
        let frame = &viewer.projection.as_ref().context("VR frame")?.frame;
        assert_eq!(frame.rgba().len(), expected.rgba().len());
        let delta = frame
            .rgba()
            .iter()
            .zip(expected.rgba())
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .context("empty projection")?;
        assert!(delta <= 2, "GPU channel difference {delta}");
        times.push((step, gpu_ns, cpu_ns, delta));
    }
    if let Some(path) = std::env::var_os("RITK_INTERACTIVE_REPORT") {
        std::fs::write(path, format!("{times:?}"))?;
    }
    Ok(())
}
