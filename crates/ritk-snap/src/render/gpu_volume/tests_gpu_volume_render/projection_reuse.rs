use super::*;

/// Completed requests remain pixel-identical without another GPU submission.
#[test]
fn gpu_projection_reuses_completed_mip_and_vr() {
    let Some(mut renderer) = GpuVolumeRenderer::try_create() else {
        assert_ne!(
            std::env::var("WGPU_BACKEND").as_deref(),
            Ok("vulkan"),
            "the explicitly requested Vulkan adapter must be available"
        );
        return;
    };
    let mut volume = make_uniform_volume(8, 16, 16, 50.0);
    let wl = WindowLevel::new(50.0, 100.0);
    let cm = NamedColorMap::Grayscale;
    let alpha = 0.06;
    assert!(matches!(
        renderer.render_mip(&volume, wl, cm),
        GpuRenderResult::Pending
    ));
    renderer.poll_blocking();
    let GpuRenderResult::Ready(mip) = renderer.render_mip(&volume, wl, cm) else {
        panic!("MIP readback must complete");
    };
    assert!(matches!(
        renderer.render_vr(&volume, wl, cm, alpha),
        GpuRenderResult::Pending
    ));
    renderer.poll_blocking();
    let GpuRenderResult::Ready(vr) = renderer.render_vr(&volume, wl, cm, alpha) else {
        panic!("VR readback must complete");
    };
    for _ in 0..8 {
        let GpuRenderResult::Ready(next_mip) = renderer.render_mip(&volume, wl, cm) else {
            panic!("unchanged MIP must be ready");
        };
        let GpuRenderResult::Ready(next_vr) = renderer.render_vr(&volume, wl, cm, alpha) else {
            panic!("unchanged VR must be ready");
        };
        assert_eq!(mip.pixels(), next_mip.pixels());
        assert_eq!(vr.pixels(), next_vr.pixels());
        assert!(renderer.mip_pending.is_none());
        assert!(renderer.vr_pending.is_none());
    }
    // Changing opacity only invalidates VR, not MIP.
    assert!(matches!(
        renderer.render_vr(&volume, wl, cm, 0.12),
        GpuRenderResult::Pending
    ));
    assert!(matches!(
        renderer.render_mip(&volume, wl, cm),
        GpuRenderResult::Ready(_)
    ));
    assert!(renderer.mip_pending.is_none());
    // Mutation must invalidate both passes even if the old VR is in flight.
    Arc::make_mut(&mut volume.data).fill(100.0);
    assert!(matches!(
        renderer.render_mip(&volume, wl, cm),
        GpuRenderResult::Pending
    ));
    assert!(matches!(
        renderer.render_vr(&volume, wl, cm, alpha),
        GpuRenderResult::Pending
    ));
}

/// Synchronized repeated-render cost; also run against the pinned predecessor.
#[test]
#[ignore = "release comparison requires a Vulkan adapter"]
fn gpu_projection_reuse_release_comparison() {
    let mut renderer = GpuVolumeRenderer::try_create().expect("GPU adapter required");
    let volume = make_test_volume(64, 128, 128);
    let wl = WindowLevel::new(524_288.0, 1_048_576.0);
    let cm = NamedColorMap::Grayscale;
    use std::fmt::Write as _;

    let mut report = String::new();
    for mode in ["mip", "vr"] {
        let render = |renderer: &mut GpuVolumeRenderer| match mode {
            "mip" => renderer.render_mip(&volume, wl, cm),
            _ => renderer.render_vr(&volume, wl, cm, 0.06),
        };
        let _ = render(&mut renderer);
        renderer.poll_blocking();
        let GpuRenderResult::Ready(expected) = render(&mut renderer) else {
            panic!("warm-up readback must complete");
        };
        renderer.poll_blocking();
        let mut samples = [0u128; 11];
        for elapsed in &mut samples {
            let start = std::time::Instant::now();
            let result = std::hint::black_box(render(&mut renderer));
            renderer.poll_blocking();
            *elapsed = start.elapsed().as_nanos();
            let GpuRenderResult::Ready(image) = result else {
                panic!("repeated request must be ready");
            };
            assert_eq!(expected.pixels(), image.pixels());
        }
        samples.sort_unstable();
        writeln!(
            report,
            "projection_reuse,{mode},{}",
            samples[samples.len() / 2]
        )
        .expect("write comparison row");
    }
    std::fs::write(
        std::env::var("RITK_GPU_PROJECTION_COMPARISON").expect("comparison output path"),
        report,
    )
    .expect("write comparison report");
}
