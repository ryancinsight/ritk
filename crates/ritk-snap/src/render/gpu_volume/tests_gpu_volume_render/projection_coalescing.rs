//! Same-volume request coalescing, independent of GPU completion speed.

use super::*;
use crate::render::gpu_volume::PendingReadback;

fn render(
    renderer: &mut GpuVolumeRenderer,
    volume: &LoadedVolume,
    vr: bool,
    window: WindowLevel,
) -> GpuRenderResult {
    let map = NamedColorMap::Grayscale;
    if vr {
        renderer.render_vr(volume, window, map, 0.06)
    } else {
        renderer.render_mip(volume, window, map)
    }
}

fn pending(renderer: &mut GpuVolumeRenderer, vr: bool) -> &mut Option<PendingReadback> {
    if vr {
        &mut renderer.vr_pending
    } else {
        &mut renderer.mip_pending
    }
}

#[test]
fn gpu_projection_coalescing_preserves_one_pending_request() {
    let Some(mut renderer) = GpuVolumeRenderer::try_create() else {
        assert_ne!(std::env::var("WGPU_BACKEND").as_deref(), Ok("vulkan"));
        return;
    };
    let volume = make_uniform_volume(4, 8, 8, 0.0);
    for vr in [false, true] {
        renderer.clear_volume();
        let white = WindowLevel::new(0.0, 1.0);
        let black = WindowLevel::new(100.0, 200.0);
        assert!(matches!(
            render(&mut renderer, &volume, vr, white),
            GpuRenderResult::Pending
        ));
        renderer.poll_blocking();

        // Hold the real successful map notification behind an independent
        // channel. The staging buffer is mapped, but the renderer has not
        // been notified. This makes the burst reproducible on any adapter.
        let initial = pending(&mut renderer, vr).as_mut().expect("in flight");
        assert!(matches!(initial.rx.try_recv(), Ok(Ok(()))));
        let first = initial.request;
        let (tx, rx) = std::sync::mpsc::channel();
        initial.rx = rx;
        for step in 1..=64 {
            let window = WindowLevel::new(f64::from(step), 1.0);
            assert!(matches!(
                render(&mut renderer, &volume, vr, window),
                GpuRenderResult::Pending
            ));
            assert_eq!(
                pending(&mut renderer, vr)
                    .as_ref()
                    .expect("in flight")
                    .request,
                first
            );
        }
        tx.send(Ok(())).expect("release completed mapping");
        assert!(matches!(
            render(&mut renderer, &volume, vr, black),
            GpuRenderResult::Pending
        ));
        renderer.poll_blocking();
        let GpuRenderResult::Ready(image) = render(&mut renderer, &volume, vr, black) else {
            panic!("latest frame must complete");
        };
        let expected = [0, 0, 0, if vr { 0 } else { 255 }];
        assert!(image
            .pixels()
            .chunks_exact(4)
            .all(|pixel| pixel == expected));
        assert!(pending(&mut renderer, vr).is_none());
    }
}

// Reproduce the old per-pass abandonment rule for this same-volume workload.
// Submission, shader, upload, and readback remain the identical code paths.
fn abandon_predecessor(renderer: &mut GpuVolumeRenderer, vr: bool) {
    if vr && renderer.vr_pending.is_some() {
        renderer.vr_pending = None;
        renderer.vr_last = None;
        renderer.vr_last_request = None;
        renderer.vr_cache = None;
    } else if !vr && renderer.mip_pending.is_some() {
        renderer.mip_pending = None;
        renderer.mip_last = None;
        renderer.mip_last_request = None;
        renderer.mip_cache = None;
    }
}

fn burst(
    renderer: &mut GpuVolumeRenderer,
    volume: &LoadedVolume,
    vr: bool,
    predecessor: bool,
) -> (RgbaImage, u128, usize) {
    renderer.clear_volume();
    assert!(renderer.ensure_volume_uploaded(volume));
    let latest = WindowLevel::new(50.0, 100.0);
    let mut submissions = 0;
    let start = std::time::Instant::now();
    for step in 0..32 {
        let window = if step == 31 {
            latest
        } else {
            WindowLevel::new(f64::from(step) * 4.0, 100.0)
        };
        let previous = pending(renderer, vr).as_ref().map(|p| p.request);
        if predecessor {
            abandon_predecessor(renderer, vr);
        }
        assert!(matches!(
            render(renderer, volume, vr, window),
            GpuRenderResult::Pending
        ));
        let current = pending(renderer, vr).as_ref().map(|p| p.request);
        submissions += usize::from(current.is_some() && current != previous);
    }
    for _ in 0..3 {
        renderer.poll_blocking();
        let previous = pending(renderer, vr).as_ref().map(|p| p.request);
        match render(renderer, volume, vr, latest) {
            GpuRenderResult::Ready(image) => {
                return (image, start.elapsed().as_nanos(), submissions);
            }
            GpuRenderResult::Pending => {
                let current = pending(renderer, vr).as_ref().map(|p| p.request);
                submissions += usize::from(current.is_some() && current != previous);
            }
            _ => panic!("burst failed"),
        }
    }
    panic!("latest request did not complete");
}

#[test]
#[ignore = "explicit same-runner Vulkan comparison"]
fn gpu_projection_coalescing_release_comparison() {
    use std::fmt::Write as _;

    let mut renderer = GpuVolumeRenderer::try_create().expect("Vulkan adapter required");
    let volume = make_uniform_volume(16, 128, 128, 50.0);
    let mut report = String::from(
        "mode,predecessor_ns,coalesced_ns,predecessor_submissions,coalesced_submissions\n",
    );
    for (mode, vr) in [("mip", false), ("vr", true)] {
        let mut times = [[0; 7]; 2];
        let mut counts = [[0; 7]; 2];
        let expected = burst(&mut renderer, &volume, vr, true).0;
        for i in 0..7 {
            for version in [i % 2, 1 - i % 2] {
                let (image, elapsed, submissions) = burst(&mut renderer, &volume, vr, version == 0);
                assert_eq!(image.pixels(), expected.pixels());
                times[version][i] = elapsed;
                counts[version][i] = submissions;
            }
        }
        for values in &mut times {
            values.sort_unstable();
        }
        for values in &mut counts {
            values.sort_unstable();
        }
        writeln!(
            report,
            "{mode},{},{},{},{}",
            times[0][3], times[1][3], counts[0][3], counts[1][3]
        )
        .expect("write comparison row");
    }
    std::fs::write(
        std::env::var("RITK_GPU_COALESCING_COMPARISON").expect("comparison output path"),
        report,
    )
    .expect("write comparison report");
}
