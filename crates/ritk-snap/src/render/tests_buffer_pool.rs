use super::RenderBufferPool;
use crate::render::mip_vr::{render_mip_axial, render_mip_axial_with_scratch, render_vr_axial};
use crate::render::NamedColorMap;
use crate::render::{SliceRenderer, WindowLevel};
use crate::LoadedVolume;
use std::sync::Arc;

/// Construct a minimal [`LoadedVolume`] for differential tests.
///
/// Pixel value at voxel `(d, r, c)` is `(d × R × C + r × C + c) as f32`.
fn make_volume(depth: usize, rows: usize, cols: usize) -> LoadedVolume {
    let n = depth * rows * cols;
    let data: Vec<f32> = (0..n).map(|i| i as f32).collect();
    LoadedVolume {
        data: Arc::new(data),
        shape: [depth, rows, cols],
        channels: 1,
        spacing: [1.0, 1.0, 1.0],
        origin: [0.0, 0.0, 0.0],
        direction: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        metadata: None,
        acquired_planes: crate::AcquiredPlanes::Unqualified,
        source: None,
        modality: None,
        patient_name: None,
        patient_id: None,
        study_date: None,
        series_description: None,
        series_time: None,
        patient_weight_kg: None,
        injected_dose_bq: None,
        radionuclide_half_life_s: None,
        radiopharmaceutical_start_time: None,
        decay_correction: None,
        padding: ritk_io::StoredPaddingMask::new(0),
    }
}

/// Resizing `pixel_f32` to the same length twice must not shrink capacity.
///
/// Analytical: initial capacity = 0 → after resize(100), capacity ≥ 100 →
/// second resize(100) must preserve capacity (monotone non-decreasing).
#[test]
fn capacity_is_monotone_for_same_size() {
    let mut pool = RenderBufferPool::default();
    pool.pixel_f32.resize(100, 0.0_f32);
    assert_eq!(pool.pixel_f32.len(), 100, "len must equal requested size");
    let cap_after_first = pool.pixel_f32.capacity();
    assert!(
        cap_after_first >= 100,
        "capacity must be ≥ 100 after resize"
    );
    pool.pixel_f32.resize(100, 0.0_f32);
    assert_eq!(
        pool.pixel_f32.capacity(),
        cap_after_first,
        "capacity must not shrink on same-size resize"
    );
}

/// Growing from 200 then requesting 50 must preserve capacity at ≥ 200.
///
/// Analytical: Vec::resize(n) with n < current capacity does not
/// deallocate — capacity is monotone non-decreasing in observed peak.
#[test]
fn capacity_grows_monotonically() {
    let mut pool = RenderBufferPool::default();
    pool.resize_pixel_bytes(50);
    pool.resize_pixel_bytes(200);
    let cap_at_200 = pool.rgba_u8.capacity();
    assert!(
        cap_at_200 >= 200,
        "capacity must be ≥ 200 after resize(200)"
    );
    pool.resize_pixel_bytes(50);
    assert!(
        pool.rgba_u8.capacity() >= cap_at_200,
        "capacity must not shrink when resize requests a smaller length"
    );
    assert_eq!(
        pool.rgba_u8.len(),
        50,
        "len must equal the new requested size even if capacity is larger"
    );
}

/// New elements added by direct `Vec::resize` on `pixel_f32` must be initialized to `0.0`.
#[test]
fn new_elements_are_zero_initialized() {
    let mut pool = RenderBufferPool::default();
    pool.pixel_f32.resize(4, 0.0_f32);
    assert!(
        pool.pixel_f32.iter().all(|&v| v == 0.0_f32),
        "all newly allocated f32 elements must be 0.0"
    );
}

/// New elements added by `resize_pixel_bytes` must be initialized to `0`.
#[test]
fn pixel_bytes_new_elements_are_zero_initialized() {
    let mut pool = RenderBufferPool::default();
    pool.resize_pixel_bytes(4);
    assert!(
        pool.rgba_u8.iter().all(|&v| v == 0u8),
        "all newly allocated u8 elements must be 0"
    );
}

/// `render_with_scratch` must produce pixel-identical output to `render`.
///
/// Differential equivalence contract: the scratch-based path and the
/// allocating path must agree on every pixel for the same input.
///
/// Volume: [D=4, R=5, C=6]. Axis 0 (axial), slice d=2.
/// WL(centre=12.0, width=24.0): L=0, U=24. Grayscale colormap.
#[test]
fn test_render_with_scratch_axial_pixel_identical() {
    let vol = make_volume(4, 5, 6);
    let wl = WindowLevel::new(12.0, 24.0);
    let expected = SliceRenderer::render(&vol, 0, 2, wl, NamedColorMap::Grayscale);
    let mut pool = RenderBufferPool::default();
    let actual =
        SliceRenderer::render_with_scratch(&mut pool, &vol, 0, 2, wl, NamedColorMap::Grayscale);
    assert_eq!(
        actual.size, expected.size,
        "scratch render must produce identical dimensions"
    );
    assert_eq!(
        actual.pixels, expected.pixels,
        "scratch render must produce pixel-identical output for axis=0"
    );
}

/// `render_with_scratch` must produce pixel-identical output for coronal (axis=1).
///
/// Volume: [D=4, R=5, C=6]. Axis 1 (coronal), slice r=2.
#[test]
fn test_render_with_scratch_coronal_pixel_identical() {
    let vol = make_volume(4, 5, 6);
    let wl = WindowLevel::new(12.0, 24.0);
    let expected = SliceRenderer::render(&vol, 1, 2, wl, NamedColorMap::Grayscale);
    let mut pool = RenderBufferPool::default();
    let actual =
        SliceRenderer::render_with_scratch(&mut pool, &vol, 1, 2, wl, NamedColorMap::Grayscale);
    assert_eq!(actual.size, expected.size, "coronal dimensions must match");
    assert_eq!(
        actual.pixels, expected.pixels,
        "scratch render must produce pixel-identical output for axis=1"
    );
}

/// `render_with_scratch` must produce pixel-identical output for sagittal (axis=2).
///
/// Volume: [D=4, R=5, C=6]. Axis 2 (sagittal), slice c=1.
#[test]
fn test_render_with_scratch_sagittal_pixel_identical() {
    let vol = make_volume(4, 5, 6);
    let wl = WindowLevel::new(12.0, 24.0);
    let expected = SliceRenderer::render(&vol, 2, 1, wl, NamedColorMap::Grayscale);
    let mut pool = RenderBufferPool::default();
    let actual =
        SliceRenderer::render_with_scratch(&mut pool, &vol, 2, 1, wl, NamedColorMap::Grayscale);
    assert_eq!(actual.size, expected.size, "sagittal dimensions must match");
    assert_eq!(
        actual.pixels, expected.pixels,
        "scratch render must produce pixel-identical output for axis=2"
    );
}

/// Pool reuse across two consecutive calls must preserve pixel identity.
///
/// Verifies that the pool correctly resets state between calls so that
/// a second render produces the same result as a first render.
#[test]
fn test_render_with_scratch_pool_reuse_produces_consistent_results() {
    let vol = make_volume(4, 5, 6);
    let wl = WindowLevel::new(12.0, 24.0);
    let mut pool = RenderBufferPool::default();
    let first =
        SliceRenderer::render_with_scratch(&mut pool, &vol, 0, 2, wl, NamedColorMap::Grayscale);
    let second =
        SliceRenderer::render_with_scratch(&mut pool, &vol, 0, 2, wl, NamedColorMap::Grayscale);
    assert_eq!(
        first.pixels, second.pixels,
        "two renders with the same pool and inputs must be identical"
    );
}

/// `render_mip_axial_with_scratch` must produce pixel-identical output to
/// `render_mip_axial`.
///
/// Volume: [D=4, R=5, C=6]. WL(centre=12.0, width=24.0). Grayscale.
#[test]
fn test_render_mip_with_scratch_pixel_identical() {
    let vol = make_volume(4, 5, 6);
    let wl = WindowLevel::new(12.0, 24.0);
    let expected = render_mip_axial(&vol, wl, NamedColorMap::Grayscale);
    let mut scratch = mnemosyne::AlignedVec::default();
    let actual = render_mip_axial_with_scratch(&mut scratch, &vol, wl, NamedColorMap::Grayscale);
    assert_eq!(
        actual.size, expected.size,
        "MIP scratch render must produce identical dimensions"
    );
    assert_eq!(
        actual.pixels, expected.pixels,
        "MIP scratch render must produce pixel-identical output"
    );
}

/// Windowing gives non-finite voxels a deterministic display contract: NaN
/// and negative infinity map to the lower endpoint, while positive infinity
/// maps to the upper endpoint.
#[test]
fn volume_renderers_map_non_finite_voxels_to_window_endpoints() {
    let mut volume = make_volume(1, 1, 3);
    volume.data = Arc::new(vec![f32::NAN, f32::NEG_INFINITY, f32::INFINITY]);
    let wl = WindowLevel::new(0.0, 2.0);

    let mip = render_mip_axial(&volume, wl, NamedColorMap::Grayscale);
    let vr = render_vr_axial(&volume, wl, NamedColorMap::Grayscale, 1.0);

    let expected_mip = [
        egui::Color32::BLACK,
        egui::Color32::BLACK,
        egui::Color32::WHITE,
    ];
    let expected_vr = [
        egui::Color32::TRANSPARENT,
        egui::Color32::TRANSPARENT,
        egui::Color32::WHITE,
    ];
    assert_eq!(mip.pixels, expected_mip);
    assert_eq!(vr.pixels, expected_vr);
}

/// Scalar projection paths reject RGB input instead of silently selecting the
/// first channel for MIP or volume rendering.
#[test]
fn volume_renderers_reject_rgb_input() {
    let mut volume = make_volume(1, 1, 1);
    volume.channels = 3;
    volume.data = Arc::new(vec![255.0, 0.0, 0.0]);
    let wl = WindowLevel::new(0.0, 1.0);

    let mip = render_mip_axial(&volume, wl, NamedColorMap::Grayscale);
    let vr = render_vr_axial(&volume, wl, NamedColorMap::Grayscale, 1.0);
    let rejected = egui::Color32::from_rgb(255, 0, 255);
    assert_eq!(mip.pixels, [rejected]);
    assert_eq!(vr.pixels, [rejected]);
}

/// `resize_color32` must preserve monotone capacity invariant.
///
/// Analytical: after resize(200), capacity ≥ 200 → subsequent resize(50)
/// must not shrink capacity.
#[test]
fn test_resize_color32_capacity_monotone() {
    let mut pool = RenderBufferPool::default();
    pool.resize_color32(200);
    let cap_at_200 = pool.color32.capacity();
    assert!(
        cap_at_200 >= 200,
        "capacity must be ≥ 200 after resize(200)"
    );
    pool.resize_color32(50);
    assert!(
        pool.color32.capacity() >= cap_at_200,
        "capacity must not shrink when resize requests a smaller length"
    );
    assert_eq!(
        pool.color32.len(),
        50,
        "len must equal the new requested size"
    );
}

/// New elements added by `resize_color32` must be initialized to BLACK.
#[test]
fn test_resize_color32_new_elements_black() {
    let mut pool = RenderBufferPool::default();
    pool.resize_color32(4);
    assert!(
        pool.color32.iter().all(|&v| v == egui::Color32::BLACK),
        "all newly allocated Color32 elements must be BLACK"
    );
}

/// The CPU volume render composites premultiplied colour, so the eframe
/// image must keep the composited RGB instead of multiplying by alpha again
/// (#1247).
///
/// Analytical: 10 samples at display byte 128 (n = 128/255), alpha 0.06,
/// front-to-back: C = Σ (1 − A) n·(0.06 n), A = Σ (1 − A)·0.06 n, giving
/// C ≈ 0.130 → 33 and A ≈ 0.260 → 66. The pre-fix upload displayed
/// 33·66/255 ≈ 9.
#[test]
fn vr_eframe_image_keeps_premultiplied_colour() {
    let mut volume = make_volume(10, 1, 1);
    volume.data = Arc::new(vec![127.5; 10]);
    let wl = WindowLevel::new(127.5, 256.0);
    let vr = render_vr_axial(&volume, wl, NamedColorMap::Grayscale, 0.06);

    let n = 128.0_f32 / 255.0;
    let (mut c, mut a) = (0.0_f32, 0.0_f32);
    for _ in 0..10 {
        let sample_alpha = 0.06 * n;
        c += (1.0 - a) * n * sample_alpha;
        a += (1.0 - a) * sample_alpha;
    }
    let expected_c = (c * 255.0).round();
    let expected_a = (a * 255.0).round();
    let [r, g, b, alpha] = vr.pixels[0].to_array();
    assert!(
        (f32::from(alpha) - expected_a).abs() <= 1.0,
        "alpha {alpha}"
    );
    for channel in [r, g, b] {
        assert!(
            (f32::from(channel) - expected_c).abs() <= 1.0,
            "displayed {channel}, composited {expected_c}"
        );
    }
}
