//! #1471: one typed foreground predicate across every binary morphology core.
//!
//! Reference predicate: ITK `BinaryErodeImageFilter`, `BinaryDilateImageFilter`
//! and `BinaryFillholeImageFilter` count a pixel as foreground iff it equals
//! `ForegroundValue` (`Foreground::Exactly`); `Foreground::Above(t)` is the
//! `v > t` mask convention. Both write binary `{0, output_value()}` output,
//! which differs from ITK by design: ITK passes non-foreground input values
//! through (`itkBinaryFillholeImageFilter.hxx` masks the input with
//! `LabelMapMaskImageFilter`, `SetNegated(true)`).

use super::binary_closing::closing_safe_border;
use super::binary_dilate::dilate_binary_3d_with_radii;
use super::binary_erode::erode_binary_3d_with_radii;
use super::binary_fillhole::fill_holes_3d;
use super::types::{Foreground, ForegroundValue};

const N: usize = 11;
const DIMS: [usize; 3] = [N; 3];

/// Hollow sphere shell `2 < r ≤ 4` around the centre, enclosing a cavity.
fn shell(value: f32) -> Vec<f32> {
    let c = (N / 2) as f32;
    (0..N * N * N)
        .map(|i| {
            let (z, y, x) = ((i / (N * N)) as f32, ((i / N) % N) as f32, (i % N) as f32);
            let r = ((z - c).powi(2) + (y - c).powi(2) + (x - c).powi(2)).sqrt();
            if r > 2.0 && r <= 4.0 {
                value
            } else {
                0.0
            }
        })
        .collect()
}

fn count(values: &[f32]) -> usize {
    values.iter().filter(|&&v| v != 0.0).count()
}

#[test]
fn above_half_treats_any_mask_value_like_one() {
    let reference = shell(1.0);
    let ref_fill = fill_holes_3d(&reference, DIMS, ForegroundValue::ONE);
    let ref_erode = erode_binary_3d_with_radii(&reference, DIMS, [1; 3], 1.0, true);
    let ref_dilate = dilate_binary_3d_with_radii(&reference, DIMS, [1; 3], 1.0);
    assert!(count(&ref_fill) > count(&reference), "cavity is filled");
    for value in [2.0, 255.0, 0.75] {
        let mask = shell(value);
        let fill = fill_holes_3d(&mask, DIMS, Foreground::BINARY_MASK);
        assert_eq!(fill, ref_fill, "fill-holes, mask value {value}");
        let erode = erode_binary_3d_with_radii(&mask, DIMS, [1; 3], Foreground::BINARY_MASK, true);
        assert_eq!(erode, ref_erode, "erosion, mask value {value}");
        let dilate = dilate_binary_3d_with_radii(&mask, DIMS, [1; 3], Foreground::BINARY_MASK);
        assert_eq!(dilate, ref_dilate, "dilation, mask value {value}");
    }
}

#[test]
fn exactly_uses_the_itk_predicate_with_binary_output() {
    // Under ForegroundValue = 1 a 255 shell holds no foreground, so nothing is
    // enclosed. ITK BinaryFillhole would return the shell unchanged (exterior
    // voxels keep their input value); ritk writes binary output, so every
    // voxel is 0 (#1471).
    let fill = fill_holes_3d(&shell(255.0), DIMS, ForegroundValue::ONE);
    assert_eq!(count(&fill), 0);
    let fill = fill_holes_3d(&shell(255.0), DIMS, 255.0);
    assert!(fill.iter().all(|&v| v == 0.0 || v == 255.0));
    assert_eq!(count(&fill), count(&fill_holes_3d(&shell(1.0), DIMS, 1.0)));
}

#[test]
fn threshold_tie_is_background_for_every_operation() {
    // A 0.5 voxel is background under `v > 0.5` for erosion and fill alike.
    let mask = shell(0.5);
    let fill = fill_holes_3d(&mask, DIMS, Foreground::BINARY_MASK);
    let erode = erode_binary_3d_with_radii(&mask, DIMS, [1; 3], Foreground::BINARY_MASK, true);
    assert_eq!(count(&fill), 0);
    assert_eq!(count(&erode), 0);
}

#[test]
fn fill_holes_output_is_binary() {
    let fill = fill_holes_3d(&shell(255.0), DIMS, Foreground::BINARY_MASK);
    assert!(fill.iter().all(|&v| v == 0.0 || v == 1.0));
}

#[test]
fn promoted_two_d_slice_fills_in_plane_hole() {
    // A z = 1 volume is a 2-D image: only the in-plane border seeds the
    // exterior, as SimpleITK's 2-D BinaryFillhole does.
    let mut ring = vec![1.0_f32; 25];
    ring[12] = 0.0;
    ring[0] = 0.0;
    let fill = fill_holes_3d(&ring, [1, 5, 5], 1.0);
    assert_eq!(fill[12], 1.0, "enclosed centre is a hole");
    assert_eq!(fill[0], 0.0, "corner touches the border");
}

#[test]
fn closing_second_stage_reads_the_first_stage_output() {
    // `Above(1.0)` foreground (value 2) dilates to 1.0, which the erosion
    // stage must still recognise as foreground: closing is extensive.
    let mask = shell(2.0);
    let closed = closing_safe_border(&mask, DIMS, 1, Foreground::Above(1.0));
    for (i, &v) in mask.iter().enumerate() {
        if v > 1.0 {
            assert_eq!(closed[i], 1.0, "voxel {i} lost by closing");
        }
    }
}
