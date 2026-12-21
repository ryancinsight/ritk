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

/// Compare cache hits and changing requests at a representative 512-square
/// output. Run against both renderers with identical inputs and compare
/// their complete reference frame bytes outside the timed region.
#[test]
#[ignore = "release comparison requires a Vulkan adapter"]
fn gpu_projection_reuse_release_comparison() {
    use std::fmt::Write as _;
    use std::io::Write as _;

    let mut renderer = GpuVolumeRenderer::try_create().expect("GPU adapter required");
    let volume = make_test_volume(16, 512, 512);
    let windows = [
        WindowLevel::new(3_900_000.0, 1_000_000.0),
        WindowLevel::new(4_100_000.0, 800_000.0),
    ];
    let opacity = [0.06, 0.12];
    let cm = NamedColorMap::Grayscale;
    let path = std::path::PathBuf::from(
        std::env::var("RITK_GPU_PROJECTION_COMPARISON").expect("comparison output path"),
    );
    let mut frames =
        std::fs::File::create(path.with_extension("rgba")).expect("create reference frame report");
    let mut report = String::new();
    for mode in ["mip", "vr"] {
        let render = |renderer: &mut GpuVolumeRenderer, state: usize| match mode {
            "mip" => renderer.render_mip(&volume, windows[state], cm),
            _ => renderer.render_vr(&volume, windows[state], cm, opacity[state]),
        };
        let collect = |renderer: &mut GpuVolumeRenderer, state| {
            let _ = render(renderer, state);
            renderer.poll_blocking();
            let GpuRenderResult::Ready(image) = render(renderer, state) else {
                panic!("projection readback must complete");
            };
            renderer.poll_blocking();
            image
        };
        let expected = [collect(&mut renderer, 0), collect(&mut renderer, 1)];
        assert_ne!(expected[0].pixels(), expected[1].pixels());
        for frame in &expected {
            frames
                .write_all(frame.pixels())
                .expect("write reference frame");
        }
        for workload in ["cached", "alternating"] {
            let _ = collect(&mut renderer, 0);
            let mut samples = [0u128; 11];
            for (index, elapsed) in samples.iter_mut().enumerate() {
                let state = if workload == "cached" {
                    0
                } else {
                    (index + 1) % 2
                };
                let start = std::time::Instant::now();
                let image = if workload == "cached" {
                    let result = std::hint::black_box(render(&mut renderer, state));
                    renderer.poll_blocking();
                    let GpuRenderResult::Ready(image) = result else {
                        panic!("unchanged projection must be ready");
                    };
                    image
                } else {
                    std::hint::black_box(collect(&mut renderer, state))
                };
                *elapsed = start.elapsed().as_nanos();
                assert_eq!(expected[state].pixels(), image.pixels());
            }
            samples.sort_unstable();
            writeln!(
                report,
                "projection_reuse,{mode},{workload},{}",
                samples[samples.len() / 2]
            )
            .expect("write comparison row");
        }
    }
    std::fs::write(path, report).expect("write comparison report");
}

/// A borrowed hit aliases the existing cache; an owned hit remains independent.
#[test]
fn gpu_projection_borrowed_cache_identity() {
    use super::super::GpuRenderResultRef;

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
    assert!(matches!(
        renderer.render_mip_ref(&volume, wl, cm),
        GpuRenderResultRef::Pending
    ));
    renderer.poll_blocking();
    let GpuRenderResultRef::Ready(image) = renderer.render_mip_ref(&volume, wl, cm) else {
        panic!("borrowed MIP must complete");
    };
    let address = image.pixels().as_ptr();
    let GpuRenderResult::Ready(owned) = renderer.render_mip(&volume, wl, cm) else {
        panic!("owned MIP must be ready");
    };
    let GpuRenderResultRef::Ready(image) = renderer.render_mip_ref(&volume, wl, cm) else {
        panic!("borrowed MIP must be ready");
    };
    assert_eq!(image.pixels().as_ptr(), address);
    assert_ne!(owned.pixels().as_ptr(), address);
    assert_eq!(image.pixels(), owned.pixels());
    assert!(matches!(
        renderer.render_vr_ref(&volume, wl, cm, 0.06),
        GpuRenderResultRef::Pending
    ));
    renderer.poll_blocking();
    let GpuRenderResultRef::Ready(image) = renderer.render_vr_ref(&volume, wl, cm, 0.06) else {
        panic!("borrowed VR must complete");
    };
    let address = image.pixels().as_ptr();
    let GpuRenderResult::Ready(owned_vr) = renderer.render_vr(&volume, wl, cm, 0.06) else {
        panic!("owned VR must be ready");
    };
    let GpuRenderResultRef::Ready(image) = renderer.render_vr_ref(&volume, wl, cm, 0.06) else {
        panic!("borrowed VR must be ready");
    };
    assert_eq!(image.pixels().as_ptr(), address);
    assert_ne!(owned_vr.pixels().as_ptr(), address);
    assert_eq!(image.pixels(), owned_vr.pixels());
    assert!(matches!(
        renderer.render_vr_ref(&volume, wl, cm, 0.12),
        GpuRenderResultRef::Pending
    ));
    Arc::make_mut(&mut volume.data).fill(100.0);
    assert!(matches!(
        renderer.render_mip_ref(&volume, wl, cm),
        GpuRenderResultRef::Pending
    ));
    assert!(matches!(
        renderer.render_vr_ref(&volume, wl, cm, 0.06),
        GpuRenderResultRef::Pending
    ));
    renderer.poll_blocking();
    let GpuRenderResultRef::Ready(image) = renderer.render_mip_ref(&volume, wl, cm) else {
        panic!("mutated MIP must complete");
    };
    assert_ne!(image.pixels(), owned.pixels());
}

/// Compare the existing owned API and borrowed API in the same release build.
/// Alternate order to reduce systematic measurement bias.
#[test]
#[ignore = "release comparison requires a Vulkan adapter"]
fn gpu_projection_borrowed_release_comparison() {
    use super::super::GpuRenderResultRef;
    use std::fmt::Write as _;

    let mut renderer = GpuVolumeRenderer::try_create().expect("GPU adapter required");
    let volume = make_test_volume(16, 512, 512);
    let wl = WindowLevel::new(3_900_000.0, 1_000_000.0);
    let cm = NamedColorMap::Grayscale;
    let mut report = String::new();
    for mode in ["mip", "vr"] {
        let owned = |renderer: &mut GpuVolumeRenderer| match mode {
            "mip" => renderer.render_mip(&volume, wl, cm),
            _ => renderer.render_vr(&volume, wl, cm, 0.06),
        };
        let _ = owned(&mut renderer);
        renderer.poll_blocking();
        let GpuRenderResult::Ready(expected) = owned(&mut renderer) else {
            panic!("projection must complete");
        };
        let mut samples = [[0u128; 11]; 2];
        for index in 0..11 {
            for kind in [index % 2, 1 - index % 2] {
                let start = std::time::Instant::now();
                if kind == 0 {
                    let GpuRenderResult::Ready(image) =
                        std::hint::black_box(owned(&mut renderer))
                    else {
                        panic!("owned hit must be ready");
                    };
                    samples[kind][index] = start.elapsed().as_nanos();
                    assert_eq!(expected.pixels(), image.pixels());
                } else {
                    let result = match mode {
                        "mip" => renderer.render_mip_ref(&volume, wl, cm),
                        _ => renderer.render_vr_ref(&volume, wl, cm, 0.06),
                    };
                    let GpuRenderResultRef::Ready(image) = std::hint::black_box(result) else {
                        panic!("borrowed hit must be ready");
                    };
                    samples[kind][index] = start.elapsed().as_nanos();
                    assert_eq!(expected.pixels(), image.pixels());
                }
            }
        }
        for (kind, timings) in ["owned", "borrowed"].into_iter().zip(&mut samples) {
            timings.sort_unstable();
            writeln!(
                report,
                "projection_borrowed,{mode},{kind},{}",
                timings[timings.len() / 2]
            )
            .expect("write comparison row");
        }
    }
    std::fs::write(
        std::env::var("RITK_GPU_BORROWED_COMPARISON").expect("comparison output path"),
        report,
    )
    .expect("write comparison report");
}
