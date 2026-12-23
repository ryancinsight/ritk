//! A completed image and its resident color table have different lifetimes.

use super::{
    render_mip_sync, GpuVolumeRenderer, LoadedVolume, NamedColorMap, RgbaImage, WindowLevel,
};

/// The 8 × 16 × 16 ramp has axial maxima 1792..=2047. The new window
/// saturates every ray, so the two palette endpoints are exact byte oracles.
/// Changing the window forces a distinct dispatch even before the map changes.
pub(super) fn verify_mip_updates(
    renderer: &mut GpuVolumeRenderer,
    volume: &LoadedVolume,
    original: &RgbaImage,
) {
    let _trace = crate::tests::trace();
    let window = tracing::info_span!("arrange").in_scope(|| WindowLevel::new(512.0, 1024.0));
    for (map, expected, uploads) in [
        (NamedColorMap::Grayscale, [255, 255, 255, 255], 1),
        (NamedColorMap::Inverted, [0, 0, 0, 255], 2),
        (NamedColorMap::Grayscale, [255, 255, 255, 255], 3),
    ] {
        let next = tracing::info_span!("act", ?map)
            .in_scope(|| render_mip_sync(renderer, volume, window, map))
            .expect("projection completed");
        let _check = tracing::info_span!("assert", ?map, uploads).entered();
        assert_eq!(next.size(), [16, 16]);
        assert_eq!(next.pixels(), expected.repeat(16 * 16));
        assert_ne!(next.pixels(), original.pixels());
        let cache = renderer.mip_cache.as_ref().expect("resident MIP buffers");
        assert_eq!(cache.palette_uploads, uploads);
    }
}
