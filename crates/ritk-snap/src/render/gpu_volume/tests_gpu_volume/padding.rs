use super::*;
use crate::render::gpu_volume::GpuRenderResultRef;

#[test]
fn gpu_mip_and_vr_reject_masked_padding() {
    let Some(mut renderer) = GpuVolumeRenderer::try_create() else {
        assert_ne!(
            std::env::var("WGPU_BACKEND").as_deref(),
            Ok("vulkan"),
            "the explicitly requested Vulkan adapter must be available"
        );
        return;
    };
    let mut volume = make_uniform_volume(2, 1, 2, 10.0);
    Arc::make_mut(&mut volume.data)[0] = 100.0;
    let wl = WindowLevel::new(50.0, 100.0);
    let cm = NamedColorMap::Grayscale;
    let unmasked = render_mip_axial_rgba(&volume, wl, cm);
    assert!(render_mip_sync(&mut renderer, &volume, wl, cm).is_some());
    let _ = renderer.render_vr(&volume, wl, cm, 0.06);
    renderer.poll_blocking();

    // Changing only the padding mask must not expose a previously cached frame.
    volume.padding = ritk_io::StoredPaddingMask::new(volume.data.len());
    volume.padding.try_mark(0).expect("mark stored padding");
    let masked = render_mip_axial_rgba(&volume, wl, cm);
    assert_ne!(unmasked.pixels(), masked.pixels());
    assert!(matches!(
        renderer.render_mip_ref(&volume, wl, cm),
        GpuRenderResultRef::Unsupported
    ));
    assert!(renderer.vol_buffer.is_none());
    assert!(renderer.mip_cache.is_none() && renderer.vr_cache.is_none());
    assert!(renderer.mip_pending.is_none() && renderer.vr_pending.is_none());
    assert!(matches!(
        renderer.render_vr_ref(&volume, wl, cm, 0.06),
        GpuRenderResultRef::Unsupported
    ));
    assert!(matches!(
        renderer.render_mip(&volume, wl, cm),
        GpuRenderResult::Unsupported
    ));
    assert!(matches!(
        renderer.render_vr(&volume, wl, cm, 0.06),
        GpuRenderResult::Unsupported
    ));
}
