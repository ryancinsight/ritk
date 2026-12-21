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
        let restored =
            render_mip_sync(&mut renderer, &volume, wl, cm).expect("reuploaded frame");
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
