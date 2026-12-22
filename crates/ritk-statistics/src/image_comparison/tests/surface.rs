use super::super::surface::{
    compute_strides, coords_to_flat, directed_hausdorff, euclidean_distance, flat_to_coords,
    min_distance_to_set,
};
use super::*;
use crate::image_comparison::{
    hausdorff_distance, hausdorff_distance_native, mean_surface_distance,
    mean_surface_distance_native,
};
use coeus_core::SequentialBackend;
use ritk_image::test_support::make_image_with_spacing;
use ritk_image::Image as NativeImage;
use ritk_image::Image;

#[test]
fn test_hausdorff_identical_masks_is_zero() {
    let mask: Image<f32, TestBackend, 2> = make_image(vec![1.0f32; 9], [3, 3]);
    let hd = in_mm(hausdorff_distance(&mask, &mask));
    assert!(
        hd.abs() < F64_TOL,
        "identical masks -> HD = 0.0, got {}",
        hd
    );
}

#[test]
fn native_hausdorff_known_value_matches_surface_kernel() {
    let prediction = NativeImage::from_flat_on(
        vec![1.0, 1.0, 0.0, 0.0, 0.0],
        [1, 1, 5],
        ritk_spatial::Point::new([0.0; 3]),
        ritk_spatial::Spacing::new([1.0; 3]),
        ritk_spatial::Direction::identity(),
        &SequentialBackend,
    )
    .expect("invariant: valid native prediction");
    let ground_truth = NativeImage::from_flat_on(
        vec![0.0, 0.0, 0.0, 1.0, 1.0],
        [1, 1, 5],
        ritk_spatial::Point::new([0.0; 3]),
        ritk_spatial::Spacing::new([1.0; 3]),
        ritk_spatial::Direction::identity(),
        &SequentialBackend,
    )
    .expect("invariant: valid native ground truth");
    let value = in_mm(hausdorff_distance_native(&prediction, &ground_truth));
    assert_eq!(value, 3.0);
}

#[test]
fn test_hausdorff_1d_known_value() {
    let pred: Image<f32, TestBackend, 1> = make_image(vec![1.0, 1.0, 0.0, 0.0, 0.0], [5]);
    let gt: Image<f32, TestBackend, 1> = make_image(vec![0.0, 0.0, 0.0, 1.0, 1.0], [5]);
    let hd = in_mm(hausdorff_distance(&pred, &gt));
    assert!((hd - 3.0).abs() < 1e-4, "1D HD expected 3.0, got {}", hd);
}

#[test]
fn test_hausdorff_scales_with_spacing() {
    let pred_img: Image<f32, TestBackend, 1> =
        make_image_with_spacing(vec![1.0f32, 1.0, 0.0, 0.0, 0.0], [5], [2.0]);
    let gt_img: Image<f32, TestBackend, 1> =
        make_image_with_spacing(vec![0.0f32, 0.0, 0.0, 1.0, 1.0], [5], [2.0]);
    let hd = in_mm(hausdorff_distance(&pred_img, &gt_img));
    assert!(
        (hd - 6.0).abs() < 1e-4,
        "spacing=2.0 -> HD = 6.0, got {}",
        hd
    );
}

#[test]
fn test_hausdorff_symmetry() {
    let pred: Image<f32, TestBackend, 1> = make_image(vec![1.0, 1.0, 0.0, 0.0, 0.0], [5]);
    let gt: Image<f32, TestBackend, 1> = make_image(vec![0.0, 0.0, 0.0, 1.0, 1.0], [5]);
    let hd_pg = in_mm(hausdorff_distance(&pred, &gt));
    let hd_gp = in_mm(hausdorff_distance(&gt, &pred));
    assert!(
        (hd_pg - hd_gp).abs() < F64_TOL,
        "HD not symmetric: {} vs {}",
        hd_pg,
        hd_gp
    );
}

#[test]
fn test_hausdorff_both_empty_is_zero() {
    let pred: Image<f32, TestBackend, 3> = make_image(vec![0.0; 27], [3, 3, 3]);
    let gt: Image<f32, TestBackend, 3> = make_image(vec![0.0; 27], [3, 3, 3]);
    let hd = in_mm(hausdorff_distance(&pred, &gt));
    assert!(hd.abs() < F64_TOL, "both empty -> HD = 0.0, got {}", hd);
}

#[test]
fn test_msd_identical_masks_is_zero() {
    let mask: Image<f32, TestBackend, 2> = make_image(vec![1.0f32; 9], [3, 3]);
    let msd = in_mm(mean_surface_distance(&mask, &mask));
    assert!(
        msd.abs() < F64_TOL,
        "identical masks -> MSD = 0.0, got {}",
        msd
    );
}

#[test]
fn native_msd_known_value_matches_surface_kernel() {
    let prediction = NativeImage::from_flat_on(
        vec![1.0, 1.0, 0.0, 0.0, 0.0],
        [1, 1, 5],
        ritk_spatial::Point::new([0.0; 3]),
        ritk_spatial::Spacing::new([1.0; 3]),
        ritk_spatial::Direction::identity(),
        &SequentialBackend,
    )
    .expect("invariant: valid native prediction");
    let ground_truth = NativeImage::from_flat_on(
        vec![0.0, 0.0, 0.0, 1.0, 1.0],
        [1, 1, 5],
        ritk_spatial::Point::new([0.0; 3]),
        ritk_spatial::Spacing::new([1.0; 3]),
        ritk_spatial::Direction::identity(),
        &SequentialBackend,
    )
    .expect("invariant: valid native ground truth");
    let value = in_mm(mean_surface_distance_native(&prediction, &ground_truth));
    assert_eq!(value, 2.5);
}

#[test]
fn test_msd_1d_known_value() {
    let pred: Image<f32, TestBackend, 1> = make_image(vec![1.0, 1.0, 0.0, 0.0, 0.0], [5]);
    let gt: Image<f32, TestBackend, 1> = make_image(vec![0.0, 0.0, 0.0, 1.0, 1.0], [5]);
    let msd = in_mm(mean_surface_distance(&pred, &gt));
    assert!((msd - 2.5).abs() < 1e-4, "1D MSD expected 2.5, got {}", msd);
}

#[test]
fn test_msd_leq_hausdorff() {
    let pred: Image<f32, TestBackend, 1> = make_image(vec![1.0, 1.0, 0.0, 0.0, 0.0], [5]);
    let gt: Image<f32, TestBackend, 1> = make_image(vec![0.0, 0.0, 0.0, 1.0, 1.0], [5]);
    let hd = in_mm(hausdorff_distance(&pred, &gt));
    let msd = in_mm(mean_surface_distance(&pred, &gt));
    assert!(msd <= hd + F64_TOL, "MSD ({}) must be <= HD ({})", msd, hd);
}

#[test]
fn test_msd_both_empty_is_zero() {
    let pred: Image<f32, TestBackend, 3> = make_image(vec![0.0; 27], [3, 3, 3]);
    let gt: Image<f32, TestBackend, 3> = make_image(vec![0.0; 27], [3, 3, 3]);
    let msd = in_mm(mean_surface_distance(&pred, &gt));
    assert!(msd.abs() < F64_TOL, "both empty -> MSD = 0.0, got {}", msd);
}

#[test]
fn test_msd_symmetry() {
    let pred: Image<f32, TestBackend, 1> =
        make_image(vec![1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], [8]);
    let gt: Image<f32, TestBackend, 1> =
        make_image(vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0], [8]);
    let msd_pg = in_mm(mean_surface_distance(&pred, &gt));
    let msd_gp = in_mm(mean_surface_distance(&gt, &pred));
    assert!(
        (msd_pg - msd_gp).abs() < F64_TOL,
        "MSD is not symmetric: {} vs {}",
        msd_pg,
        msd_gp
    );
}

#[test]
fn test_strides_volumetric() {
    let shape = [2usize, 3, 4];
    let strides = compute_strides(&shape);
    assert_eq!(strides, vec![12, 4, 1]);
}

#[test]
fn test_flat_to_coords_round_trip() {
    let shape = [3usize, 4, 5];
    let strides = compute_strides(&shape);
    let coords = flat_to_coords(37, &strides);
    assert_eq!(coords, vec![1, 3, 2]);
    let back = coords_to_flat(&coords, &strides);
    assert_eq!(back, 37);
}

#[test]
fn test_euclidean_distance_known() {
    let a = vec![0.0f64, 0.0];
    let b = vec![3.0f64, 4.0];
    let d = euclidean_distance(&a, &b);
    assert!((d - 5.0).abs() < 1e-10, "expected 5.0, got {}", d);
}

#[test]
fn test_min_distance_to_empty_set_is_infinity() {
    let p = [1.0f64, 2.0];
    let empty: Vec<[f64; 2]> = vec![];
    let d = min_distance_to_set(&p, &empty);
    assert!(d.is_infinite() && d > 0.0, "empty set -> +inf");
}

#[test]
fn test_directed_hausdorff_empty_from_is_zero() {
    let from: Vec<[f64; 2]> = vec![];
    let to: Vec<[f64; 2]> = vec![[1.0, 0.0], [2.0, 0.0]];
    assert_eq!(directed_hausdorff(&from, &to), 0.0);
}

/// #1525: the spacing is read from the masks, in tensor order. A 3 mm axis-0
/// spacing must scale an axis-0 separation, not an axis-2 one.
#[test]
fn surface_distances_read_anisotropic_spacing_in_tensor_order() {
    let mut pred = vec![0.0f32; 8];
    let mut gt = vec![0.0f32; 8];
    pred[0] = 1.0; // index (0, 0, 0)
    gt[4] = 1.0; // index (1, 0, 0): one step along axis 0
    let pred: Image<f32, TestBackend, 3> =
        make_image_with_spacing(pred, [2, 2, 2], [3.0, 0.7, 0.7]);
    let gt: Image<f32, TestBackend, 3> = make_image_with_spacing(gt, [2, 2, 2], [3.0, 0.7, 0.7]);
    assert!((in_mm(hausdorff_distance(&pred, &gt)) - 3.0).abs() < F64_TOL);
    assert!((in_mm(mean_surface_distance_native(&pred, &gt)) - 3.0).abs() < F64_TOL);
}

/// #1525: a ground truth on another grid is rejected instead of measured with
/// the prediction's spacing.
#[test]
fn surface_distances_reject_masks_on_different_grids() {
    let pred: Image<f32, TestBackend, 3> =
        make_image_with_spacing(vec![1.0; 8], [2, 2, 2], [3.0, 0.7, 0.7]);
    let gt: Image<f32, TestBackend, 3> =
        make_image_with_spacing(vec![1.0; 8], [2, 2, 2], [0.7, 0.7, 3.0]);
    assert!(hausdorff_distance(&pred, &gt).is_err());
    assert!(mean_surface_distance(&pred, &gt).is_err());
    assert!(hausdorff_distance_native(&pred, &gt).is_err());
    assert!(mean_surface_distance_native(&pred, &gt).is_err());
}
