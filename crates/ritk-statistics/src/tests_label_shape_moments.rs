//! Principal moments, elongation and flatness of degenerate objects (a
//! single slice, a plane, a line, a voxel) follow ITK
//! `ShapeLabelMapFilter::ThreadedProcessLabelObject` in exact arithmetic:
//! moments clamped to `≥ 0` (ITK v6.0rc01 and later; ITK 5.4 does not
//! clamp, so its results on these objects depend on rounding), and
//! elongation and flatness 0 when their denominator moment is zero (ITK 5.4
//! and later). Before the integer moments and `symmetric_eigen_3x3`, the
//! zero moments here read ±4e-15 to ±1.2e-8 of noise, so a single slice's
//! flatness came out ≈ 1e7 instead of 0 (#1611).

use aequitas::systems::si::units::SquareMillimeter;
use ritk_spatial::Spacing;

use crate::{
    compute_label_shape_statistics_extended_from_slices, label_shape_statistics_extended_of_runs,
    LabelShapeStatisticsExtended,
};

/// Shape statistics of the voxels `voxels` painted as label 1.
fn shape(
    dims: [usize; 3],
    spacing: [f64; 3],
    voxels: &[[usize; 3]],
) -> LabelShapeStatisticsExtended {
    let mut labels = vec![0.0_f32; dims.iter().product()];
    for &[z, y, x] in voxels {
        labels[(z * dims[1] + y) * dims[2] + x] = 1.0;
    }
    let mut stats =
        compute_label_shape_statistics_extended_from_slices(&labels, dims, &Spacing::new(spacing));
    assert_eq!(stats.len(), 1);
    stats.remove(0)
}

fn moments(s: &LabelShapeStatisticsExtended) -> [f64; 3] {
    s.principal_moments.map(|m| m.in_unit::<SquareMillimeter>())
}

fn assert_relative(actual: f64, expected: f64, context: &str) {
    assert!(
        (actual - expected).abs() <= 8.0 * f64::EPSILON * expected.abs(),
        "{context}: {actual} vs {expected}"
    );
}

/// Population variance of `0..n`: (n² − 1)/12.
fn index_variance(n: usize) -> f64 {
    let n = n as f64;
    (n * n - 1.0) / 12.0
}

/// An irregular blob in one slice away from the origin: λ₀ is exactly 0
/// and flatness 0 (was ≈ 1e7 noise), elongation the in-plane ratio.
#[test]
fn single_slice_blob_has_zero_flatness() {
    let voxels: Vec<[usize; 3]> = (0..30)
        .flat_map(|y: usize| (0..40).map(move |x: usize| [3, y, x]))
        .filter(|&[_, y, x]| (y * 7 + x * 3) % 11 < 8 && (y + x) > 4)
        .collect();
    let s = shape([5, 30, 40], [3.0, 0.5, 0.25], &voxels);
    let [l0, l1, l2] = moments(&s);
    assert_eq!(l0, 0.0);
    assert!(l1 > 0.0 && l2 >= l1);
    assert_eq!(s.flatness, 0.0);
    assert_relative(s.elongation, (l2 / l1).sqrt(), "elongation");
}

/// An oblique plane `y = x`: its tensor is singular only after rounding, and
/// the relative zero test still reads λ₀ = 0.
#[test]
fn oblique_plane_has_zero_flatness() {
    let voxels: Vec<[usize; 3]> = (0..9)
        .flat_map(|z: usize| (0..17).map(move |t: usize| [z, t, t]))
        .collect();
    let s = shape([9, 17, 17], [0.7, 1.3, 0.9], &voxels);
    let [l0, l1, _] = moments(&s);
    assert_eq!(l0, 0.0);
    assert!(l1 > 0.0);
    assert_eq!(s.flatness, 0.0);
    assert!(s.elongation >= 1.0);
}

/// A body-diagonal line: λ₀ = λ₁ = 0, both ratios 0, and λ₂ the variance
/// along the line, (n² − 1)/12 · (sz² + sy² + sx²).
#[test]
fn diagonal_line_has_zero_elongation_and_flatness() {
    let n = 20;
    let spacing = [0.7, 1.3, 0.9];
    let voxels: Vec<[usize; 3]> = (0..n).map(|t| [t, t, t]).collect();
    let s = shape([n, n, n], spacing, &voxels);
    let [l0, l1, l2] = moments(&s);
    assert_eq!([l0, l1], [0.0, 0.0]);
    let expected = index_variance(n) * spacing.iter().map(|s| s * s).sum::<f64>();
    assert_relative(l2, expected, "λ₂ of the line");
    assert_eq!((s.elongation, s.flatness), (0.0, 0.0));
}

/// A row of voxels along x and a single voxel.
#[test]
fn row_and_voxel_have_zero_ratios() {
    let row: Vec<[usize; 3]> = (0..12).map(|x| [1, 2, x]).collect();
    let s = shape([3, 4, 12], [2.0, 1.0, 0.5], &row);
    assert_eq!(moments(&s)[..2], [0.0, 0.0]);
    assert_relative(moments(&s)[2], index_variance(12) * 0.25, "λ₂ of the row");
    assert_eq!((s.elongation, s.flatness), (0.0, 0.0));

    let s = shape([3, 4, 5], [2.0, 1.0, 0.5], &[[2, 3, 4]]);
    assert_eq!(moments(&s), [0.0; 3]);
    assert_eq!((s.elongation, s.flatness), (0.0, 0.0));
}

/// A box's tensor is diagonal with entries (n² − 1)/12 · s²: the moments are
/// exact to a few ulps, and the ratios are the ITK ones.
#[test]
fn box_moments_are_exact() {
    let (counts, spacing) = ([3, 5, 9], [1.1, 0.7, 0.3]);
    let voxels: Vec<[usize; 3]> = (0..counts[0])
        .flat_map(|z| {
            (0..counts[1]).flat_map(move |y| (0..counts[2]).map(move |x| [z + 1, y + 2, x]))
        })
        .collect();
    let s = shape([5, 8, 9], spacing, &voxels);
    let mut expected: [f64; 3] =
        std::array::from_fn(|a| index_variance(counts[a]) * spacing[a] * spacing[a]);
    expected.sort_by(f64::total_cmp);
    for (actual, expected) in moments(&s).into_iter().zip(expected) {
        assert_relative(actual, expected, "box moment");
    }
    assert_relative(s.flatness, (expected[1] / expected[0]).sqrt(), "flatness");
    assert_relative(
        s.elongation,
        (expected[2] / expected[1]).sqrt(),
        "elongation",
    );
}

/// Shape of the run `run` on a one-row grid of `width` voxels.
fn sparse_row(width: usize, run: std::ops::Range<usize>) -> LabelShapeStatisticsExtended {
    label_shape_statistics_extended_of_runs(1, [run], [1, 1, width], &Spacing::new([1.0; 3]))
        .ok()
        .flatten()
        .unwrap_or_else(|| unreachable!("the run has voxels"))
}

/// Two voxels at the end of a 2⁵⁰-wide row: the moment sums are relative to
/// the object, so they stay exact (the absolute `Σx²` closed form overflowed
/// u128 and panicked in debug builds), and the centroid is still absolute.
#[test]
fn sparse_run_far_along_the_grid_has_exact_moments() {
    let width = 1_usize << 50;
    let s = sparse_row(width, width - 2..width);
    assert_eq!(s.count, 2);
    assert_eq!(s.centroid.to_array(), [0.0, 0.0, width as f64 - 1.5]);
    assert_eq!(moments(&s), [0.0, 0.0, 0.25]);
    assert_eq!((s.elongation, s.flatness), (0.0, 0.0));
}

/// A 2⁶² voxel run: `Σx²` exceeds u128, so the sums fall back to `f64` and
/// the moment is the row variance to rounding.
#[test]
fn run_too_long_for_u128_sums_falls_back_to_floats() {
    let length = 1_usize << 62;
    let s = sparse_row(length, 0..length);
    assert_eq!(s.count, length);
    assert_eq!(
        s.centroid.to_array(),
        [0.0, 0.0, (length as f64 - 1.0) / 2.0]
    );
    let [l0, l1, l2] = moments(&s);
    assert_eq!([l0, l1], [0.0, 0.0]);
    assert_relative(l2, index_variance(length), "λ₂ of the run");
}
