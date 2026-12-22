use super::*;

/// Build a 3×2 (width=3, height=2) test image where each pixel encodes
/// its position uniquely: pixel(row, col) = [row, col, 0, 255] RGBA.
fn make_test_image() -> ([usize; 2], Vec<u8>) {
    let w = 3usize;
    let h = 2usize;
    let mut pixels = Vec::with_capacity(w * h * 4);
    for row in 0..h {
        for col in 0..w {
            pixels.extend_from_slice(&[row as u8, col as u8, 0, 255]);
        }
    }
    ([w, h], pixels)
}

fn px(img: &([usize; 2], Vec<u8>), row: usize, col: usize) -> [u8; 4] {
    let i = (row * img.0[0] + col) * 4;
    img.1[i..i + 4].try_into().expect("pixel quad")
}

/// Apply `transform` through the caller-owned-storage path, materialising
/// the identity case the way the presentation frame path does (the
/// into-form leaves its output untouched for identity transforms and the
/// caller keeps displaying the source frame).
fn apply(img: &([usize; 2], Vec<u8>), transform: ViewTransform) -> ([usize; 2], Vec<u8>) {
    if transform.is_identity() {
        return (img.0, img.1.clone());
    }
    let mut output = Vec::new();
    let size = apply_to_rgba_into(img.0, &img.1, transform, &mut output)
        .expect("valid RGBA transform input");
    (size, output)
}

fn flip_h_image(img: &([usize; 2], Vec<u8>)) -> ([usize; 2], Vec<u8>) {
    apply(
        img,
        ViewTransform {
            flip_h: true,
            ..ViewTransform::default()
        },
    )
}

fn flip_v_image(img: &([usize; 2], Vec<u8>)) -> ([usize; 2], Vec<u8>) {
    apply(
        img,
        ViewTransform {
            flip_v: true,
            ..ViewTransform::default()
        },
    )
}

fn rotate_90_cw_image(img: &([usize; 2], Vec<u8>)) -> ([usize; 2], Vec<u8>) {
    apply(
        img,
        ViewTransform {
            rotation: RotationSteps::Ninety,
            ..ViewTransform::default()
        },
    )
}

// ── Identity ──────────────────────────────────────────────────────────────

#[test]
fn test_identity_no_change() {
    let img = make_test_image();
    let result = apply(&img, ViewTransform::default());
    assert_eq!(result.0, img.0, "identity must preserve dimensions");
    assert_eq!(result.1, img.1, "identity must preserve pixel values");
}

// ── Flip horizontal ───────────────────────────────────────────────────────

#[test]
fn test_flip_h_pixel_mapping() {
    // Original: pixel(0,0)=[0,0,0,255], pixel(0,1)=[0,1,0,255]
    // After flip_h on width=3: col 0→2, col 1→1, col 2→0
    let img = make_test_image(); // 3×2
    let flipped = flip_h_image(&img);
    assert_eq!(flipped.0, [3, 2], "flip_h must preserve dimensions");
    // Pixel originally at (row=0, col=0) must now be at (row=0, col=2)
    assert_eq!(
        px(&flipped, 0, 2),
        px(&img, 0, 0),
        "flip_h: col 0 maps to col W-1"
    );
    // Pixel originally at (row=0, col=2) must now be at (row=0, col=0)
    assert_eq!(
        px(&flipped, 0, 0),
        px(&img, 0, 2),
        "flip_h: col W-1 maps to col 0"
    );
    // Center column (col=1) is invariant for odd-width images.
    assert_eq!(
        px(&flipped, 0, 1),
        px(&img, 0, 1),
        "flip_h: center col is invariant"
    );
}

#[test]
fn test_flip_h_involution() {
    // Two flip_h applications compose to identity.
    let img = make_test_image();
    let twice = flip_h_image(&flip_h_image(&img));
    assert_eq!(twice.1, img.1, "flip_h ∘ flip_h = identity");
}

// ── Flip vertical ─────────────────────────────────────────────────────────

#[test]
fn test_flip_v_pixel_mapping() {
    let img = make_test_image(); // 3×2 (height=2)
    let flipped = flip_v_image(&img);
    assert_eq!(flipped.0, [3, 2], "flip_v must preserve dimensions");
    // Row 0 ↔ row 1 (height = 2 → H-1-0 = 1).
    assert_eq!(
        px(&flipped, 0, 0),
        px(&img, 1, 0),
        "flip_v: row 0 maps from row H-1"
    );
    assert_eq!(
        px(&flipped, 1, 0),
        px(&img, 0, 0),
        "flip_v: row H-1 maps from row 0"
    );
}

#[test]
fn test_flip_v_involution() {
    let img = make_test_image();
    let twice = flip_v_image(&flip_v_image(&img));
    assert_eq!(twice.1, img.1, "flip_v ∘ flip_v = identity");
}

// ── Rotation ──────────────────────────────────────────────────────────────

#[test]
fn test_rotate_90_cw_dimensions() {
    // 3×2 (W=3, H=2) rotated 90° CW → 2×3 (W=H_orig, H=W_orig).
    let img = make_test_image();
    let r = rotate_90_cw_image(&img);
    assert_eq!(r.0, [2, 3], "90° CW rotation: size must swap W↔H");
}

#[test]
fn test_rotate_90_cw_analytical_mapping() {
    // For 3×2 (W=3, H=2): pixel at (row=0, col=0) maps to output (orow=0, ocol=H-1-row=1).
    // For pixel at (row=1, col=2): output (orow=2, ocol=H-1-1=0).
    let img = make_test_image();
    let r = rotate_90_cw_image(&img);
    // Original (0,0) → output (0, 1)
    assert_eq!(px(&r, 0, 1), px(&img, 0, 0), "rotate_90_cw: (0,0)→(0,H-1)");
    // Original (0,2) → output (2, 1)
    assert_eq!(
        px(&r, 2, 1),
        px(&img, 0, 2),
        "rotate_90_cw: (0,W-1)→(W-1,H-1)"
    );
    // Original (1,0) → output (0, 0)
    assert_eq!(px(&r, 0, 0), px(&img, 1, 0), "rotate_90_cw: (H-1,0)→(0,0)");
}

#[test]
fn test_four_rotations_is_identity() {
    // Four 90° CW rotations must produce the original dimensions and pixel values.
    let img = make_test_image();
    let mut r = img.clone();
    for _ in 0..4 {
        r = rotate_90_cw_image(&r);
    }
    assert_eq!(r.0, img.0, "4×90° rotation: dimensions must be restored");
    assert_eq!(r.1, img.1, "4×90° rotation: pixels must be restored");
}

// ── ViewTransform helpers ─────────────────────────────────────────────────

#[test]
fn test_is_identity_default() {
    assert!(ViewTransform::default().is_identity());
}

#[test]
fn test_toggle_flip_h_toggle_twice_is_identity() {
    let t = ViewTransform::default().toggle_flip_h().toggle_flip_h();
    assert!(t.is_identity());
}

#[test]
fn test_rotate_cw_four_times_is_identity() {
    let t = ViewTransform::default()
        .rotate_cw()
        .rotate_cw()
        .rotate_cw()
        .rotate_cw();
    assert!(t.is_identity());
}

#[test]
fn test_continuous_point_mapping_round_trips_all_transforms() {
    let source_size = [7, 4];
    let points = [[0.0, 0.0], [7.0, 0.0], [0.0, 4.0], [7.0, 4.0], [2.25, 1.75]];

    for transform in all_transforms() {
        let output = transform.output_size(source_size);
        let expected = if matches!(
            transform.rotation,
            RotationSteps::Ninety | RotationSteps::TwoSeventy
        ) {
            [4, 7]
        } else {
            source_size
        };
        assert_eq!(output, expected, "output dimensions for {transform:?}");
        for point in points {
            let mapped = transform.source_to_output_coordinates(point, source_size);
            let recovered = transform.output_to_source_coordinates(mapped, source_size);
            assert!((recovered[0] - point[0]).abs() < 1e-5);
            assert!((recovered[1] - point[1]).abs() < 1e-5);
            assert!(mapped[0] >= -1e-5 && mapped[0] <= output[0] as f64 + 1e-5);
            assert!(mapped[1] >= -1e-5 && mapped[1] <= output[1] as f64 + 1e-5);
        }
    }
}

#[test]
fn test_continuous_point_mapping_matches_pixel_centres() {
    let source_size = [3, 2];
    let source = [0.5, 0.5];
    let transform = ViewTransform {
        flip_h: true,
        flip_v: false,
        rotation: RotationSteps::Ninety,
    };
    let output = transform.source_to_output_coordinates(source, source_size);
    assert_eq!(output, [1.5, 2.5]);
    let recovered = transform.output_to_source_coordinates(output, source_size);
    assert_eq!(recovered, source);
}

/// Generate all 16 ViewTransform combinations.
fn all_transforms() -> Vec<ViewTransform> {
    let mut out = Vec::with_capacity(16);
    for &flip_h in &[false, true] {
        for &flip_v in &[false, true] {
            for rotation in [
                RotationSteps::Zero,
                RotationSteps::Ninety,
                RotationSteps::OneEighty,
                RotationSteps::TwoSeventy,
            ] {
                out.push(ViewTransform {
                    flip_h,
                    flip_v,
                    rotation,
                });
            }
        }
    }
    out
}

// ── Caller-owned storage contract ─────────────────────────────────────────

#[test]
fn test_apply_to_rgba_into_reuses_storage_and_matches_fresh_transform() {
    let img = make_test_image();
    let transform = ViewTransform {
        flip_h: true,
        flip_v: false,
        rotation: RotationSteps::Ninety,
    };
    let mut output = Vec::new();

    let mut expected_output = Vec::new();
    let expected_size = apply_to_rgba_into(img.0, &img.1, transform, &mut expected_output)
        .expect("valid RGBA transform input");
    let actual_size = apply_to_rgba_into(img.0, &img.1, transform, &mut output)
        .expect("valid reusable RGBA transform input");
    let warm_capacity = output.capacity();
    assert_eq!(
        actual_size, expected_size,
        "reusable transform size mismatch"
    );
    assert_eq!(
        output, expected_output,
        "reusable transform pixels mismatch"
    );

    let repeat_size = apply_to_rgba_into(img.0, &img.1, transform, &mut output)
        .expect("repeat reusable RGBA transform input");
    assert_eq!(repeat_size, actual_size, "repeat transform size mismatch");
    assert_eq!(output, expected_output, "repeat transform pixels mismatch");
    assert_eq!(
        output.capacity(),
        warm_capacity,
        "repeated transform must retain its warmed output capacity"
    );
}

#[test]
fn test_apply_to_rgba_into_identity_leaves_output_untouched() {
    // The identity contract: the into-form returns the source dimensions
    // without writing, so the caller keeps presenting the source frame.
    let img = make_test_image();
    let mut output = Vec::new();
    let size = apply_to_rgba_into(img.0, &img.1, ViewTransform::default(), &mut output)
        .expect("valid RGBA transform input");
    assert_eq!(size, img.0, "identity must preserve dimensions");
    assert!(
        output.is_empty(),
        "identity must leave the caller-owned output untouched"
    );
}

#[test]
fn test_apply_to_rgba_into_square_image_all_combinations() {
    // Test with a square image where W==H to catch dimension-swap edge cases.
    let w = 3usize;
    let h = 3usize;
    let mut pixels = Vec::with_capacity(w * h * 4);
    for row in 0..h {
        for col in 0..w {
            pixels.extend_from_slice(&[row as u8, col as u8, 1, 255]);
        }
    }
    let img = ([w, h], pixels);

    for t in all_transforms() {
        let (size, bytes) = apply(&img, t);
        assert_eq!(
            size,
            t.output_size(img.0),
            "square: size mismatch for {:?}",
            t
        );
        assert_eq!(
            bytes.len(),
            size[0] * size[1] * 4,
            "square: byte count mismatch for {:?}",
            t
        );
        // A fresh run of the same transform is byte-identical.
        let again = apply(&img, t);
        assert_eq!(again, (size, bytes), "square: rerun mismatch for {:?}", t);
    }
}
