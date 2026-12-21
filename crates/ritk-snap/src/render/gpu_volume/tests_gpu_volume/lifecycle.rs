use super::*;

#[test]
fn gpu_projection_releases_subject_storage() {
    let Some(mut renderer) = GpuVolumeRenderer::try_create() else {
        assert_ne!(
            std::env::var("WGPU_BACKEND").as_deref(),
            Ok("vulkan"),
            "the explicitly requested Vulkan adapter must be available"
        );
        return;
    };
    let volume = make_uniform_volume(16, 512, 512, 25.0);
    let wl = WindowLevel::new(50.0, 100.0);
    let cm = NamedColorMap::Grayscale;
    let original = render_mip_sync(&mut renderer, &volume, wl, cm).expect("initial frame");
    assert_eq!(
        renderer
            .vol_buffer
            .as_ref()
            .expect("uploaded volume")
            .size(),
        16 * 512 * 512 * 4
    );
    let _ = renderer.render_vr(&volume, wl, cm, 0.06);
    renderer.clear_volume();
    assert!(renderer.vol_buffer.is_none());
    assert!(renderer.vol_size.is_none());
    assert!(renderer.vol_data.upgrade().is_none());
    assert!(renderer.mip_cache.is_none() && renderer.vr_cache.is_none());
    assert!(renderer.mip_pending.is_none() && renderer.vr_pending.is_none());
    assert!(renderer.mip_last.is_none() && renderer.vr_last.is_none());
    assert!(renderer.mip_last_request.is_none() && renderer.vr_last_request.is_none());
    renderer.poll_blocking();

    let restored = render_mip_sync(&mut renderer, &volume, wl, cm).expect("restored frame");
    assert_eq!(original.pixels(), restored.pixels());

    // A replacement rejected by the size guard must not retain the old upload.
    let mut oversized = make_uniform_volume(1, 1, 1, 0.0);
    oversized.shape = [usize::MAX, 2, 2];
    assert!(matches!(
        renderer.render_mip(&oversized, wl, cm),
        GpuRenderResult::Unsupported
    ));
    assert!(renderer.vol_buffer.is_none());
    assert!(renderer.mip_cache.is_none() && renderer.vr_cache.is_none());

    let mut multichannel = make_uniform_volume(1, 1, 1, 0.0);
    multichannel.channels = 3;
    for vr in [false, true] {
        let restored = render_mip_sync(&mut renderer, &volume, wl, cm).expect("reuploaded frame");
        assert_eq!(original.pixels(), restored.pixels());
        let _ = renderer.render_vr(&volume, wl, cm, 0.06);
        let result = if vr {
            renderer.render_vr(&multichannel, wl, cm, 0.06)
        } else {
            renderer.render_mip(&multichannel, wl, cm)
        };
        assert!(matches!(result, GpuRenderResult::Unsupported));
        assert!(renderer.vol_buffer.is_none());
        assert!(renderer.vol_size.is_none());
        assert!(renderer.vol_data.upgrade().is_none());
        assert!(renderer.mip_cache.is_none() && renderer.vr_cache.is_none());
        assert!(renderer.mip_pending.is_none() && renderer.vr_pending.is_none());
        assert!(renderer.mip_last.is_none() && renderer.vr_last.is_none());
    }
    let restored = render_mip_sync(&mut renderer, &volume, wl, cm).expect("final frame");
    assert_eq!(original.pixels(), restored.pixels());
}

#[test]
fn gpu_projection_eligibility_preserves_cached_volume() {
    let Some(mut renderer) = GpuVolumeRenderer::try_create() else {
        assert_ne!(
            std::env::var("WGPU_BACKEND").as_deref(),
            Ok("vulkan"),
            "the explicitly requested Vulkan adapter must be available"
        );
        return;
    };
    let volume = make_uniform_volume(2, 4, 4, 25.0);
    let wl = WindowLevel::new(50.0, 100.0);
    let cm = NamedColorMap::Grayscale;
    assert!(renderer.supports_volume(&volume));
    let expected = render_mip_sync(&mut renderer, &volume, wl, cm).expect("initial frame");
    let mut unsupported = volume.clone();
    unsupported.channels = 3;
    assert!(!renderer.supports_volume(&unsupported));
    unsupported.channels = 1;
    unsupported.padding = ritk_io::StoredPaddingMask::new(volume.data.len());
    unsupported
        .padding
        .try_mark(0)
        .expect("mark stored padding");
    assert!(!renderer.supports_volume(&unsupported));
    unsupported.padding = ritk_io::StoredPaddingMask::new(volume.data.len());
    unsupported.shape = [usize::MAX, 2, 2];
    assert!(!renderer.supports_volume(&unsupported));
    assert!(renderer.vol_buffer.is_some());
    assert_eq!(renderer.vol_size, Some(volume.shape));
    assert!(renderer.supports_volume(&volume));
    let super::super::GpuRenderResultRef::Ready(image) = renderer.render_mip_ref(&volume, wl, cm)
    else {
        panic!("eligibility queries must preserve the completed projection");
    };
    assert_eq!(expected.pixels(), image.pixels());
    renderer.clear_volume();
    assert!(renderer.vol_buffer.is_none());
}

/// Quantify the cost of sending a CPU-only pane to the shared GPU renderer.
/// Compare a caller that routes it away before submission with one that
/// triggers the existing conservative release policy. CPU rendering is
/// excluded from both timings; this is not an application frame benchmark.
#[test]
#[ignore = "release comparison requires a Vulkan adapter"]
fn gpu_projection_fallback_release_comparison() {
    use super::super::GpuRenderResultRef;
    use std::fmt::Write as _;

    let mut renderer = GpuVolumeRenderer::try_create().expect("GPU adapter required");
    let mut unsupported = make_uniform_volume(1, 1, 1, 0.0);
    unsupported.channels = 3;
    unsupported.data = Arc::new(vec![0.0; 3]);
    let wl = WindowLevel::new(50.0, 100.0);
    let cm = NamedColorMap::Grayscale;
    let mut report = String::new();

    for depth in [16, 64] {
        let volume = make_uniform_volume(depth, 512, 512, 25.0);
        let expected = render_mip_sync(&mut renderer, &volume, wl, cm).expect("initial frame");
        let volume_bytes = renderer
            .vol_buffer
            .as_ref()
            .expect("uploaded volume")
            .size();
        assert_eq!(volume_bytes, (depth * 512 * 512 * 4) as u64);
        let mut samples = [[0u128; 11]; 2];
        for index in 0..11 {
            for kind in [index % 2, 1 - index % 2] {
                let start = std::time::Instant::now();
                if kind == 1 {
                    assert!(matches!(
                        renderer.render_mip_ref(&unsupported, wl, cm),
                        GpuRenderResultRef::Unsupported
                    ));
                    assert!(renderer.vol_buffer.is_none());
                } else {
                    assert!(!renderer.supports_volume(&unsupported));
                }
                let pending = matches!(
                    renderer.render_mip_ref(&volume, wl, cm),
                    GpuRenderResultRef::Pending
                );
                assert_eq!(pending, kind == 1);
                if pending {
                    renderer.poll_blocking();
                }
                let GpuRenderResultRef::Ready(image) = renderer.render_mip_ref(&volume, wl, cm)
                else {
                    panic!("supported projection must complete");
                };
                samples[kind][index] = start.elapsed().as_nanos();
                assert_eq!(expected.pixels(), image.pixels());
            }
        }
        for (kind, timings) in ["route_away", "reject_and_restore"]
            .into_iter()
            .zip(&mut samples)
        {
            timings.sort_unstable();
            writeln!(
                report,
                "fallback_cost,{depth},{kind},{},{}",
                timings[timings.len() / 2],
                volume_bytes
            )
            .expect("write comparison row");
        }
        renderer.clear_volume();
    }
    std::fs::write(
        std::env::var("RITK_GPU_FALLBACK_COMPARISON").expect("comparison output path"),
        report,
    )
    .expect("write fallback comparison report");
}
