use super::*;

/// Construct a minimal [`LoadedVolume`] for shape and value tests.
///
/// Pixel value at voxel `(d, r, c)` is `(d×R×C + r×C + c) as f32`, giving
/// each voxel a unique, analytically derivable value.
fn make_volume(depth: usize, rows: usize, cols: usize) -> LoadedVolume {
    let n = depth * rows * cols;
    let data: Vec<f32> = (0..n).map(|i| i as f32).collect();
    LoadedVolume {
        data: std::sync::Arc::new(data),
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

/// Construct a two-frame RGB volume whose channel identity is unique at every
/// voxel. Samples are interleaved in `[depth, row, column, channel]` order.
fn make_rgb_volume() -> LoadedVolume {
    let colors = [
        [255.0, 0.0, 0.0],
        [0.0, 255.0, 0.0],
        [0.0, 0.0, 255.0],
        [255.0, 255.0, 255.0],
        [0.0, 255.0, 255.0],
        [255.0, 0.0, 255.0],
        [255.0, 255.0, 0.0],
        [64.0, 64.0, 64.0],
    ];
    let data = colors.into_iter().flatten().collect();
    LoadedVolume {
        data: std::sync::Arc::new(data),
        shape: [2, 2, 2],
        channels: 3,
        spacing: [1.0, 1.0, 1.0],
        origin: [0.0, 0.0, 0.0],
        direction: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        metadata: Some(Box::new(ritk_io::DicomReadMetadata {
            bits_stored: Some(8),
            ..ritk_io::DicomReadMetadata::default()
        })),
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

// ── WindowLevel ───────────────────────────────────────────────────────────

/// v ≤ L must map to 0 (lower saturation).
///
/// Analytical: WL(centre=500, width=1000) → L = 0.
/// v = −100 < 0 → output = 0.  v = 0 = L → output = 0.
#[test]
fn test_window_level_clamp_lower() {
    let wl = WindowLevel::new(500.0, 1000.0);
    // L = 500 − 500 = 0.
    assert_eq!(
        wl.apply(-100.0),
        0u8,
        "v = −100 (below lower bound L=0) must clamp to 0"
    );
    assert_eq!(
        wl.apply(0.0),
        0u8,
        "v = 0 (exactly at lower bound L=0) must clamp to 0"
    );
}

/// v ≥ U must map to 255 (upper saturation).
///
/// Analytical: WL(centre=500, width=1000) → U = 1000.
/// v = 1100 > 1000 → output = 255.  v = 1000 = U → output = 255.
#[test]
fn test_window_level_clamp_upper() {
    let wl = WindowLevel::new(500.0, 1000.0);
    // U = 500 + 500 = 1000.
    assert_eq!(
        wl.apply(1100.0),
        255u8,
        "v = 1100 (above upper bound U=1000) must clamp to 255"
    );
    assert_eq!(
        wl.apply(1000.0),
        255u8,
        "v = 1000 (exactly at upper bound U=1000) must clamp to 255"
    );
}

/// v = centre must map to ≈ 128 (within ±1 LSB of 127.5).
///
/// Analytical: output = round((centre − L) / (U − L) × 255)
///   = round(width/2 / width × 255) = round(0.5 × 255) = round(127.5) = 128.
///
/// Rust's `f64::round` uses round-half-away-from-zero, so 127.5 → 128.
#[test]
fn test_window_level_midpoint() {
    let wl = WindowLevel::new(500.0, 1000.0);
    let out = wl.apply(500.0);
    // Accept 127 or 128: the midpoint falls on a rounding boundary.
    assert!(
        out == 127 || out == 128,
        "v = centre = 500 must map to 127 or 128 (round(127.5)), got {out}"
    );
}

/// Verify the full 9-voxel axial slice d=0 of a [2,3,3] volume against the
/// DICOM default `LINEAR` formula.
///
/// Pixel values 0..=8 with WL(centre=4, width=8): the half-sample lower and
/// upper thresholds are 0 and 7.
#[test]
fn test_window_level_apply_slice_analytic() {
    let wl = WindowLevel::new(4.0, 8.0);
    // L = 0, U = 7.
    let pixels: Vec<f32> = (0..9u32).map(|i| i as f32).collect();
    let out = wl.apply_slice(&pixels);
    // DICOM PS3.3 C.11.2.1.2 values, including the exclusive upper threshold.
    let expected: Vec<u8> = vec![
        0u8,   // i=0, v=L → 0
        36u8,  // i=1
        73u8,  // i=2
        109u8, // i=3
        146u8, // i=4
        182u8, // i=5
        219u8, // i=6
        255u8, // i=7, v=U → 255 (the upper threshold is exclusive)
        255u8, // i=8, above U → 255
    ];
    assert_eq!(
        out, expected,
        "apply_slice output must match DICOM PS 3.3 C.11.2.1.2"
    );
}

// ── SliceRenderer shape tests ─────────────────────────────────────────────

/// Axial slice (axis=0) at depth index `d` must produce an [`RgbaImage`] of
/// size `[cols, rows]` (width = C, height = R).
///
/// Analytical: volume [D=4, R=5, C=6], d=2 → width=6, height=5.
#[test]
fn test_slice_render_axial_shape() {
    let vol = make_volume(4, 5, 6);
    let wl = WindowLevel::new(12.0, 24.0);
    let img = SliceRenderer::render_rgba(&vol, 0, 2, wl, NamedColorMap::Grayscale);
    // RgbaImage size convention: [width, height] = [cols, rows].
    assert_eq!(
        img.size(),
        [6, 5],
        "axial slice of [D=4,R=5,C=6] at d=2 must have size [cols=6, rows=5]"
    );
    assert_eq!(
        img.pixels().len() / 4,
        5 * 6,
        "axial pixel count must equal rows × cols = 30"
    );
}

/// Coronal slice (axis=1) at row index `r` must produce an [`RgbaImage`] of
/// size `[cols, depth]` (width = C, height = D).
///
/// Analytical: volume [D=4, R=5, C=6], r=2 → width=6, height=4.
#[test]
fn test_slice_render_coronal_shape() {
    let vol = make_volume(4, 5, 6);
    let wl = WindowLevel::new(12.0, 24.0);
    let img = SliceRenderer::render_rgba(&vol, 1, 2, wl, NamedColorMap::Grayscale);
    // RgbaImage size convention: [width, height] = [cols, depth].
    assert_eq!(
        img.size(),
        [6, 4],
        "coronal slice of [D=4,R=5,C=6] at r=2 must have size [cols=6, depth=4]"
    );
    assert_eq!(
        img.pixels().len() / 4,
        4 * 6,
        "coronal pixel count must equal depth × cols = 24"
    );
}

/// Sagittal slice (axis=2) at column index `c` must produce an [`RgbaImage`]
/// of size `[rows, depth]` (width = R, height = D).
///
/// Analytical: volume [D=4, R=5, C=6], c=1 → width=5, height=4.
#[test]
fn test_slice_render_sagittal_shape() {
    let vol = make_volume(4, 5, 6);
    let wl = WindowLevel::new(12.0, 24.0);
    let img = SliceRenderer::render_rgba(&vol, 2, 1, wl, NamedColorMap::Grayscale);
    // RgbaImage size convention: [width, height] = [rows, depth].
    assert_eq!(
        img.size(),
        [5, 4],
        "sagittal slice of [D=4,R=5,C=6] at c=1 must have size [rows=5, depth=4]"
    );
    assert_eq!(
        img.pixels().len() / 4,
        4 * 5,
        "sagittal pixel count must equal depth × rows = 20"
    );
}

/// Verify axial pixel values against the analytically derived WL formula.
///
/// Volume [D=2, R=3, C=3]: pixel at (d,r,c) = d×9 + r×3 + c.
/// Axial slice d=0: pixels 0..=8 in row-major order.
/// WL(centre=4, width=8) → L=0, U=8.
/// With Grayscale colormap the R channel equals the WL output exactly.
#[test]
fn test_slice_render_axial_pixel_values() {
    let vol = make_volume(2, 3, 3);
    let wl = WindowLevel::new(4.0, 8.0);
    let img = SliceRenderer::render_rgba(&vol, 0, 0, wl, NamedColorMap::Grayscale);
    // Extract the red channel (= green = blue for Grayscale).
    let actual: Vec<u8> = img.pixels().chunks_exact(4).map(|p| p[0]).collect();
    // DICOM default LINEAR values (see test_window_level_apply_slice_analytic).
    let expected: Vec<u8> = vec![0, 36, 73, 109, 146, 182, 219, 255, 255];
    assert_eq!(
        actual, expected,
        "axial slice d=0 pixel values must match WL formula output"
    );
}

/// RGB axial, coronal, and sagittal slices preserve channel identity and do
/// not apply scalar window/level or colormap transforms.
#[test]
fn test_slice_render_rgb_preserves_channels_in_all_axes() {
    let volume = make_rgb_volume();
    let wl = WindowLevel::new(-10_000.0, 1.0);
    let expected = [
        (
            0,
            0,
            vec![
                [255, 0, 0, 255],
                [0, 255, 0, 255],
                [0, 0, 255, 255],
                [255, 255, 255, 255],
            ],
        ),
        (
            1,
            0,
            vec![
                [255, 0, 0, 255],
                [0, 255, 0, 255],
                [0, 255, 255, 255],
                [255, 0, 255, 255],
            ],
        ),
        (
            2,
            0,
            vec![
                [255, 0, 0, 255],
                [0, 0, 255, 255],
                [0, 255, 255, 255],
                [255, 255, 0, 255],
            ],
        ),
    ];

    for (axis, index, expected_pixels) in expected {
        let image = SliceRenderer::render_rgba(&volume, axis, index, wl, NamedColorMap::Hot);
        let actual: Vec<[u8; 4]> = image
            .pixels()
            .chunks_exact(4)
            .map(|p| [p[0], p[1], p[2], p[3]])
            .collect();
        assert_eq!(actual, expected_pixels, "RGB channel order for axis {axis}");
    }
}

/// The preallocated RGB path is pixel-identical to the allocating path for
/// every orthogonal view.
#[test]
fn test_slice_render_rgb_scratch_matches_allocating_path() {
    let volume = make_rgb_volume();
    let wl = WindowLevel::new(123.0, 0.5);
    let mut scratch = FrameRenderScratch::default();
    for (axis, index) in [(0, 1), (1, 1), (2, 1)] {
        let allocating =
            SliceRenderer::render_rgba(&volume, axis, index, wl, NamedColorMap::Viridis);
        let size = SliceRenderer::render_rgba_into(
            &mut scratch,
            &volume,
            axis,
            index,
            wl,
            NamedColorMap::Viridis,
            false,
        );
        assert_eq!(size, allocating.size(), "RGB scratch size for axis {axis}");
        assert_eq!(
            scratch.rgba,
            allocating.pixels(),
            "RGB scratch output for axis {axis}"
        );
    }
}

/// #1311: BitsStored is Type 1, so an RGB volume that declares none (or no
/// DICOM metadata at all) is rejected with the magenta placeholder on every
/// render path instead of having its range guessed from the samples.
#[test]
fn test_slice_render_rgb_without_bits_stored_is_rejected() {
    let declared = make_rgb_volume();
    let mut undeclared = make_rgb_volume();
    undeclared.metadata = Some(Box::new(ritk_io::DicomReadMetadata::default()));
    let mut bare = make_rgb_volume();
    bare.metadata = None;
    let wl = WindowLevel::new(0.0, 1.0);
    let magenta = [255, 0, 255, 255];
    let mut scratch = FrameRenderScratch::default();

    for volume in [&undeclared, &bare] {
        let image = SliceRenderer::render_rgba(volume, 0, 0, wl, NamedColorMap::Grayscale);
        assert_eq!(image.size(), [1, 1]);
        assert_eq!(image.pixels()[0..4], magenta);
        let size = SliceRenderer::render_rgba_into(
            &mut scratch,
            volume,
            0,
            0,
            wl,
            NamedColorMap::Grayscale,
            false,
        );
        assert_eq!(size, [1, 1]);
        assert_eq!(scratch.rgba, magenta);
    }

    let image = SliceRenderer::render_rgba(&declared, 0, 0, wl, NamedColorMap::Grayscale);
    assert_eq!(image.size(), [2, 2]);
    assert_eq!(image.pixels()[0..4], [255, 0, 0, 255]);
}

// ── Per-plane VOI LUT Function (#1282) ──────────────────────────────────

/// A two-plane acquired volume whose planes declare different VOI LUT
/// Functions: plane 0 LINEAR, plane 1 SIGMOID. Both planes carry the same
/// samples, 6 and 14, so any output difference is the function alone.
fn mixed_function_volume() -> LoadedVolume {
    let mut volume = make_volume(2, 1, 2);
    volume.data = std::sync::Arc::new(vec![6.0, 14.0, 6.0, 14.0]);
    volume.acquired_planes = crate::AcquiredPlanes::SourceInstances;
    let declared = |value: &str| {
        let mut slice = ritk_io::DicomSliceMetadata::default();
        slice
            .preservation
            .object
            .insert(ritk_io::DicomObjectNode::text(
                ritk_io::DicomTag::new(0x0028, 0x1056),
                "CS",
                value,
            ));
        slice
    };
    volume.metadata = Some(Box::new(ritk_io::DicomReadMetadata {
        dimensions: [2, 1, 2],
        slices: vec![declared("LINEAR"), declared("SIGMOID")],
        ..ritk_io::DicomReadMetadata::default()
    }));
    volume
}

#[test]
fn test_voi_function_for_plane_resolves_each_acquired_plane() {
    use crate::render::grayscale::voi_function_for_plane;
    use crate::render::VoiLutFunction;

    let volume = mixed_function_volume();
    assert_eq!(
        voi_function_for_plane(&volume, 0, 0),
        Some(VoiLutFunction::Linear)
    );
    assert_eq!(
        voi_function_for_plane(&volume, 0, 1),
        Some(VoiLutFunction::Sigmoid)
    );
    // A reformat has no qualified source plane, so no per-plane function.
    assert_eq!(voi_function_for_plane(&volume, 1, 0), None);
}

#[test]
fn test_voi_function_for_plane_falls_back_to_the_series_declaration() {
    use crate::render::grayscale::voi_function_for_plane;
    use crate::render::VoiLutFunction;

    let mut volume = mixed_function_volume();
    let metadata = volume.metadata.as_deref_mut().expect("metadata");
    for slice in &mut metadata.slices {
        slice.preservation.object = ritk_io::DicomObjectModel::default();
    }
    metadata
        .preservation
        .object
        .insert(ritk_io::DicomObjectNode::text(
            ritk_io::DicomTag::new(0x0028, 0x1056),
            "CS",
            "SIGMOID",
        ));
    assert_eq!(
        voi_function_for_plane(&volume, 0, 1),
        Some(VoiLutFunction::Sigmoid)
    );

    // With no declaration anywhere there is nothing to resolve.
    let metadata = volume.metadata.as_deref_mut().expect("metadata");
    metadata.preservation.object = ritk_io::DicomObjectModel::default();
    assert_eq!(voi_function_for_plane(&volume, 0, 1), None);
}

/// Each plane of a mixed-function series renders through its own declared
/// function instead of the load failing on the disagreement (#1282).
#[test]
fn test_mixed_voi_functions_render_each_plane_with_its_own_function() {
    use crate::render::grayscale::SliceVoi;

    let volume = mixed_function_volume();
    let wl = WindowLevel::new(10.0, 4.0);
    let mut scratch = FrameRenderScratch::default();

    // Plane 0 declares LINEAR: 6 is below the window, 14 above it.
    let size = SliceRenderer::render_voi_rgba_into(
        &mut scratch,
        &volume,
        (0, 0),
        SliceVoi::Window(wl),
        NamedColorMap::Grayscale,
        false,
    );
    assert_eq!(size, [2, 1]);
    let gray: Vec<u8> = scratch.rgba.chunks_exact(4).map(|p| p[0]).collect();
    assert_eq!(gray, [0, 255]);

    // Plane 1 declares SIGMOID: the same samples land inside the logistic
    // transition instead of saturating.
    let size = SliceRenderer::render_voi_rgba_into(
        &mut scratch,
        &volume,
        (0, 1),
        SliceVoi::Window(wl),
        NamedColorMap::Grayscale,
        false,
    );
    assert_eq!(size, [2, 1]);
    let gray: Vec<u8> = scratch.rgba.chunks_exact(4).map(|p| p[0]).collect();
    assert_eq!(gray, [5, 250]);
}
