//! Differential equivalence tests: GPU MIP vs CPU reference path. //!
//! # Invariants under test
//!
//! ```text
//! ∀ pixel p: |gpu_mip(p) − cpu_mip(p)| ≤ 2 (u8 channel value)
//! ```
//!
//! The ±2 tolerance accounts for:
//! - LUT index truncation (`floor(norm * 255)`) vs Iris's nearest-node sampling.
//! - `pack4x8unorm` rounding vs CPU integer truncation (`as u8`).
//!
//! # Sprint 272 additions
//!
//! - `gpu_mip_wl_clamps_below_floor_all_black`, `gpu_mip_wl_clamps_above_ceiling_all_white`,
//!   `gpu_mip_repeated_render_identical`.
//!
//! # Headless GPU guard
//!
//! All tests call `GpuVolumeRenderer::try_create()`. If this returns `None`
//! (no GPU available — typical on headless CI), the test logs a skip and
//! returns successfully. Tests never fail due to missing GPU hardware.

use std::sync::Arc;

use crate::render::mip_vr::render_mip_axial_rgba;
use crate::render::RgbaImage;
use crate::render::{NamedColorMap, WindowLevel};
use crate::LoadedVolume;

use super::{GpuRenderResult, GpuVolumeRenderer};

#[cfg(test)]
impl GpuVolumeRenderer {
    /// Block the calling thread until in-flight GPU work completes for tests.
    pub(super) fn poll_blocking(&mut self) {
        self.ctx
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("GPU test submission must complete");
    }
}

// ── Test helpers ─────────────────────────────────────────────────────────────

/// Submit MIP work, block until the GPU completes, then collect and return
/// the result. Two flush rounds guarantee the returned image was rendered
/// from the given `volume`, regardless of any in-flight work from a previous
/// render call with a different volume or params.
///
/// # Protocol
///
/// Round 1: `render_mip` (flushes any previously pending work) → `poll_blocking`.
/// Round 2: `render_mip` (submits work for the current volume) → `poll_blocking`.
/// Round 3: `render_mip` (collects and returns the current volume's result).
///
/// # Invariant
///
/// The returned `Option` is `Some(img)` where `img` was rendered from `volume`
/// iff a GPU is available. Returns `None` only on headless CI (no GPU).
fn render_mip_sync(
    renderer: &mut GpuVolumeRenderer,
    volume: &LoadedVolume,
    wl: WindowLevel,
    colormap: NamedColorMap,
) -> Option<RgbaImage> {
    // Round 1: flush any in-flight work from a previous render call.
    let _ = renderer.render_mip(volume, wl, colormap);
    renderer.poll_blocking();

    // Round 2: submit work for the current volume and wait for completion.
    let _ = renderer.render_mip(volume, wl, colormap);
    renderer.poll_blocking();

    // Round 3: collect the current volume's result.
    match renderer.render_mip(volume, wl, colormap) {
        GpuRenderResult::Ready(image) => Some(image),
        GpuRenderResult::Pending | GpuRenderResult::Unsupported | GpuRenderResult::Failed => None,
    }
}

/// Build a small synthetic `LoadedVolume` with uniform intensity `value`.
fn make_uniform_volume(depth: usize, rows: usize, cols: usize, value: f32) -> LoadedVolume {
    LoadedVolume {
        data: Arc::new(vec![value; depth * rows * cols]),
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

/// Build a small synthetic `LoadedVolume` with a deterministic voxel pattern.
///
/// Voxel value at (d, r, c) = `d * rows * cols + r * cols + c` as `f32`.
fn make_test_volume(depth: usize, rows: usize, cols: usize) -> LoadedVolume {
    let mut data = Vec::with_capacity(depth * rows * cols);
    for d in 0..depth {
        for r in 0..rows {
            for c in 0..cols {
                data.push((d * rows * cols + r * cols + c) as f32);
            }
        }
    }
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

/// GPU MIP vs CPU MIP: Grayscale colormap, synthetic ramp volume.
///
/// # Invariant
///
/// For all pixels: |gpu_r − cpu_r| ≤ 2 ∧ |gpu_g − cpu_g| ≤ 2 ∧ |gpu_b − cpu_b| ≤ 2.
/// Bound: LUT truncation (≤1) + pack4x8unorm rounding (≤1) = ≤2 total.
#[test]
fn gpu_mip_matches_cpu_mip_grayscale() {
    let renderer = GpuVolumeRenderer::try_create();
    let Some(mut renderer) = renderer else {
        assert!(
            !matches!(
                std::env::var("WGPU_BACKEND").as_deref(),
                Ok("metal" | "vulkan")
            ),
            "the explicitly requested GPU test adapter must be available"
        );
        tracing::info!("No GPU available — skipping GPU MIP differential test");
        return;
    };

    let volume = make_test_volume(8, 16, 16);
    let wl = WindowLevel::new(1024.0, 2048.0);
    let colormap = NamedColorMap::Grayscale;

    let cpu_img = render_mip_axial_rgba(&volume, wl, colormap);
    let gpu_img = render_mip_sync(&mut renderer, &volume, wl, colormap)
        .expect("GPU MIP must succeed when GPU is available");

    assert_eq!(cpu_img.size(), gpu_img.size(), "MIP image sizes must match");
    assert_eq!(
        cpu_img.pixels().len() / 4,
        gpu_img.pixels().len() / 4,
        "Pixel buffer lengths must match"
    );

    let mut max_diff: i32 = 0;
    for (i, (c, g)) in cpu_img
        .pixels()
        .chunks_exact(4)
        .zip(gpu_img.pixels().chunks_exact(4))
        .enumerate()
    {
        let diff = (c[0] as i32 - g[0] as i32)
            .abs()
            .max((c[1] as i32 - g[1] as i32).abs())
            .max((c[2] as i32 - g[2] as i32).abs());
        if diff > max_diff {
            max_diff = diff;
        }
        assert!(
            diff <= 2,
            "Pixel {i}: CPU={c:?} GPU={g:?} max_channel_diff={diff} exceeds ±2 tolerance"
        );
    }
    tracing::info!(max_diff, "GPU vs CPU MIP max |channel diff|");
    palette::verify_mip_updates(&mut renderer, &volume, &gpu_img);
}

/// GPU MIP cache: rendering different volumes produces different output.
///
/// Also verifies that zero-intensity volume with WL(0, 200) → all black pixels
/// (norm = 0, Grayscale LUT index 0 = black, alpha = 255).
#[test]
fn gpu_mip_cache_invalidated_on_volume_change() {
    let Some(mut renderer) = GpuVolumeRenderer::try_create() else {
        return;
    };

    let vol_a = make_test_volume(4, 8, 8);
    let vol_b = {
        let zeros = vec![0.0f32; 4 * 8 * 8];
        LoadedVolume {
            data: Arc::new(zeros),
            shape: [4, 8, 8],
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
    };

    // DICOM LINEAR maps the zero sample below this window to black; alpha is
    // always 255 for MIP.
    let wl = WindowLevel::new(100.0, 200.0);
    let cm = NamedColorMap::Grayscale;

    let img_a = render_mip_sync(&mut renderer, &vol_a, wl, cm).expect("render vol_a");
    let img_b = render_mip_sync(&mut renderer, &vol_b, wl, cm).expect("render vol_b");

    for p in img_b.pixels().chunks_exact(4) {
        assert_eq!(
            p,
            [0, 0, 0, 255].as_slice(),
            "vol_b must render to black (norm=0 → Grayscale LUT[0]=black)"
        );
    }

    let all_same = img_a
        .pixels()
        .chunks_exact(4)
        .zip(img_b.pixels().chunks_exact(4))
        .all(|(a, b)| a == b);
    assert!(!all_same, "vol_a and vol_b MIP outputs must differ");
}

/// GPU MIP: uniform volume with intensity below WL floor → all black pixels.
///
/// # Derivation
///
/// DICOM LINEAR places -100 below the window and therefore selects LUT[0].
/// Alpha always 255 for MIP (pack4x8unorm(*, *, *, 1.0)).
#[test]
fn gpu_mip_wl_clamps_below_floor_all_black() {
    let Some(mut renderer) = GpuVolumeRenderer::try_create() else {
        return;
    };

    let vol = make_uniform_volume(4, 8, 8, -100.0);
    let wl = WindowLevel::new(128.0, 256.0);
    let img = render_mip_sync(&mut renderer, &vol, wl, NamedColorMap::Grayscale)
        .expect("GPU MIP must succeed when GPU is available");

    assert_eq!(
        img.size(),
        [8, 8],
        "Output size must be [cols, rows] = [8, 8]"
    );
    for p in img.pixels().chunks_exact(4) {
        assert_eq!(p[0], 0, "R must be 0 for below-floor volume");
        assert_eq!(p[1], 0, "G must be 0 for below-floor volume");
        assert_eq!(p[2], 0, "B must be 0 for below-floor volume");
        assert_eq!(p[3], 255, "A must be 255 (MIP: fully opaque)");
    }
}

/// GPU MIP: uniform volume with intensity above WL ceiling → all white pixels.
///
/// # Derivation
///
/// DICOM LINEAR places 5000 above the window and therefore selects LUT[255].
/// Grayscale LUT[255] = [255/255, 255/255, 255/255] → pack4x8unorm gives white.
#[test]
fn gpu_mip_wl_clamps_above_ceiling_all_white() {
    let Some(mut renderer) = GpuVolumeRenderer::try_create() else {
        return;
    };

    let vol = make_uniform_volume(4, 8, 8, 5000.0);
    let wl = WindowLevel::new(128.0, 256.0);
    let img = render_mip_sync(&mut renderer, &vol, wl, NamedColorMap::Grayscale)
        .expect("GPU MIP must succeed when GPU is available");

    assert_eq!(
        img.size(),
        [8, 8],
        "Output size must be [cols, rows] = [8, 8]"
    );
    for p in img.pixels().chunks_exact(4) {
        // Grayscale LUT[255]: pack4x8unorm(1.0, 1.0, 1.0, 1.0) = round(255) = 255 each.
        assert_eq!(p[0], 255, "R must be 255 for above-ceiling Grayscale MIP");
        assert_eq!(p[1], 255, "G must be 255 for above-ceiling Grayscale MIP");
        assert_eq!(p[2], 255, "B must be 255 for above-ceiling Grayscale MIP");
        assert_eq!(p[3], 255, "A must be 255 (MIP: fully opaque)");
    }
}

/// GPU MIP: two consecutive renders of the same volume with the same params
/// produce pixel-identical output, verifying that frame buffer reuse (caching)
/// does not corrupt results.
///
/// # Protocol
///
/// Both frames are rendered via `render_mip_sync` (submit → poll_blocking →
/// collect) to get deterministic, value-verified results.
#[test]
fn gpu_mip_repeated_render_identical() {
    let Some(mut renderer) = GpuVolumeRenderer::try_create() else {
        return;
    };

    let vol = make_test_volume(8, 16, 16);
    let wl = WindowLevel::new(1024.0, 2048.0);
    let cm = NamedColorMap::Grayscale;

    let img1 = render_mip_sync(&mut renderer, &vol, wl, cm).expect("first MIP render");
    let img2 =
        render_mip_sync(&mut renderer, &vol, wl, cm).expect("second MIP render (cache reuse)");

    assert_eq!(
        img1.size(),
        img2.size(),
        "Sizes must match on repeated render"
    );
    let cache = renderer.mip_cache.as_ref().expect("MIP storage");
    assert_eq!(cache.palette_uploads, 1);
    for (i, (a, b)) in img1
        .pixels()
        .chunks_exact(4)
        .zip(img2.pixels().chunks_exact(4))
        .enumerate()
    {
        assert_eq!(
            a, b,
            "Pixel {i}: repeated MIP render must be pixel-identical"
        );
    }
}

/// GPU MIP: single-slice volume (depth=1) produces valid output without panic.
#[test]
fn gpu_mip_empty_volume_no_panic() {
    let Some(mut renderer) = GpuVolumeRenderer::try_create() else {
        return;
    };

    let vol = make_test_volume(1, 4, 4);
    let wl = WindowLevel::new(0.0, 1.0);

    let img = render_mip_sync(&mut renderer, &vol, wl, NamedColorMap::Grayscale)
        .expect("single-slice volume must produce a valid MIP");
    assert_eq!(
        img.size(),
        [4, 4],
        "Output size must be [cols, rows] = [4, 4]"
    );
}

#[test]
fn gpu_tiny_linear_exact_centres_mip_and_vr_before_saturation() {
    use ritk_io::{DicomObjectNode, DicomTag};

    check_narrow_window(Some(DicomObjectNode::text(
        DicomTag::new(0x0028, 0x1056),
        "CS",
        "LINEAR_EXACT",
    )));
}

#[test]
fn gpu_fractional_display_centres_mip_and_vr_without_file_function() {
    check_narrow_window(None);
}

fn check_narrow_window(function: Option<ritk_io::DicomObjectNode>) {
    let _trace = crate::tests::trace();
    let arrange = tracing::info_span!("arrange").entered();
    let Some(mut renderer) = GpuVolumeRenderer::try_create() else {
        assert!(
            !matches!(
                std::env::var("WGPU_BACKEND").as_deref(),
                Ok("metal" | "vulkan")
            ),
            "the explicitly requested GPU test adapter must be available"
        );
        return;
    };
    let mut volume = make_uniform_volume(1, 1, 3, 0.0);
    let center = 1.0_f32;
    volume.data = Arc::new(vec![center.next_down(), center, center.next_up()]);
    let mut metadata = ritk_io::DicomReadMetadata::default();
    if let Some(node) = function {
        metadata.preservation.object.insert(node);
    }
    volume.metadata = Some(Box::new(metadata));

    let window = WindowLevel::new(f64::from(center), 1.0e-10);
    let colormap = NamedColorMap::Grayscale;
    drop(arrange);
    let act = tracing::info_span!("act").entered();
    let mip = render_mip_sync(&mut renderer, &volume, window, colormap)
        .expect("GPU returns the exact-width MIP");
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    let channels: Vec<_> = mip.pixels().chunks_exact(4).map(|pixel| pixel[0]).collect();
    assert_eq!(channels.len(), 3);
    assert_eq!(channels[0], 0);
    assert!(channels[1].abs_diff(128) <= 1, "{channels:?}");
    assert_eq!(channels[2], 255);

    for _ in 0..2 {
        let _ = renderer.render_vr(&volume, window, colormap, 1.0);
        renderer.poll_blocking();
    }
    let GpuRenderResult::Ready(vr) = renderer.render_vr(&volume, window, colormap, 1.0) else {
        panic!("GPU must return the exact-width volume rendering");
    };
    let alpha: Vec<_> = vr.pixels().chunks_exact(4).map(|pixel| pixel[3]).collect();
    assert_eq!(alpha.len(), 3);
    assert_eq!(alpha[0], 0);
    assert!(alpha[1].abs_diff(128) <= 1, "{alpha:?}");
    assert_eq!(alpha[2], 255);
}

/// The same volume object may change its voxel storage through Arc::make_mut.
/// A pending GPU request must not return the pre-mutation frame as current.
#[test]
fn gpu_mip_storage_mutation_invalidates_pending_frame() {
    let Some(mut renderer) = GpuVolumeRenderer::try_create() else {
        assert!(
            !matches!(
                std::env::var("WGPU_BACKEND").as_deref(),
                Ok("metal" | "vulkan")
            ),
            "the explicitly requested GPU test adapter must be available"
        );
        return;
    };
    let mut volume = make_uniform_volume(4, 8, 8, 0.0);
    let wl = WindowLevel::new(50.0, 100.0);
    let colormap = NamedColorMap::Grayscale;
    let before = render_mip_sync(&mut renderer, &volume, wl, colormap)
        .expect("initial GPU frame must complete");

    Arc::make_mut(&mut volume.data).fill(100.0);
    assert!(matches!(
        renderer.render_mip(&volume, wl, colormap),
        GpuRenderResult::Pending
    ));
    let after = render_mip_sync(&mut renderer, &volume, wl, colormap)
        .expect("mutated GPU frame must complete");
    let expected = render_mip_axial_rgba(&volume, wl, colormap);
    assert_ne!(before.pixels(), after.pixels());
    assert_eq!(expected.size(), after.size());
    assert!(expected
        .pixels()
        .iter()
        .zip(after.pixels())
        .all(|(&cpu, &gpu)| cpu.abs_diff(gpu) <= 2));
}

#[path = "tests_gpu_volume/padding.rs"]
mod padding;

#[path = "tests_gpu_volume/lifecycle.rs"]
mod lifecycle;

#[path = "tests_gpu_volume/palette.rs"]
mod palette;
