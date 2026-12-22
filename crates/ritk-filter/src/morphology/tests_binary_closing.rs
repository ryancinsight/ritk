//! Tests for binary_closing
//! Extracted to keep the 500-line structural limit.
use super::*;
use ritk_image::tensor::Tensor;
use ritk_image::test_support as ts;
use ritk_image::Image;
use ritk_spatial::{Direction, Point, Spacing};

type B = coeus_core::SequentialBackend;

fn make_image(vals: Vec<f32>, dims: [usize; 3]) -> Image<f32, B, 3> {
    ts::make_image::<f32, B, 3>(vals, dims)
}

fn flat(img: &Image<f32, B, 3>) -> Vec<f32> {
    img.data().to_vec().expect("test tensor is valid")
}

/// T1: Radius-0 closing is identity.
#[test]
fn radius_zero_is_identity() {
    let vals = vec![1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0];
    let img = make_image(vals.clone(), [2, 2, 2]);
    let out = BinaryMorphologicalClosing::new(0)
        .apply(&img)
        .expect("infallible: validated precondition");
    assert_eq!(flat(&out), vals);
}

/// T2: Extensivity — interior fg voxels survive closing.
///
/// For any f and B: C_B(f)(x) ≥ f(x) for interior voxels.
/// Uses 3×3×9 image with fg at (1,1,{2..6}) — all interior voxels at
/// distance ≥1 from every border face in Z and Y.
///
/// Proof that fg voxels survive:
/// 1. Dilate r=1: fg expands to iz∈{0..2}, iy∈{0..2}, ix∈{1..7}.
/// 2. Erode dilated r=1: iz=1, iy=1, ix∈{2..6} all have full SE in-bounds
///    and fg in dilated → all original fg voxels preserved.
#[test]
fn extensivity_no_foreground_lost() {
    let mut vals = vec![0.0_f32; 81]; // 3×3×9
    for ix in 2..=6usize {
        vals[1 * 27 + 1 * 9 + ix] = 1.0;
    }
    let img = make_image(vals.clone(), [3, 3, 9]);
    let out = BinaryMorphologicalClosing::new(1)
        .apply(&img)
        .expect("infallible: validated precondition");
    let result = flat(&out);
    for (i, &v) in vals.iter().enumerate() {
        if v == 1.0 {
            assert_eq!(
                result[i], 1.0,
                "fg voxel {i} was removed by closing (extensivity violated)"
            );
        }
    }
}

/// T3: Gap filling by closing in a proper 3D volume.
///
/// 3×3×7 image: fg at (1,1,{1,2,4,5}), bg at (1,1,{0,3,6}) and all other voxels.
/// The single-voxel gap at (1,1,3) separates two fg blobs.
///
/// Closing analysis:
/// 1. Dilate r=1: the two blobs expand and bridge the gap at ix=3. The
///    dilated image covers iz∈{0..2}, iy∈{0..2}, ix∈{0..6} (all 63 voxels).
/// 2. Erode all-fg 3×3×7 r=1: iz=1, iy=1, ix∈{1..5} survive.
///    Voxel (1,1,3) flat index = 1*21+1*7+3 = 31 → present in output.
#[test]
fn small_hole_filled_by_closing() {
    let mut vals = vec![0.0_f32; 63]; // 3×3×7
    for ix in [1usize, 2, 4, 5] {
        vals[1 * 21 + 1 * 7 + ix] = 1.0;
    }
    let img = make_image(vals, [3, 3, 7]);
    let out = BinaryMorphologicalClosing::new(1)
        .apply(&img)
        .expect("infallible: validated precondition");
    let result = flat(&out);
    // Gap at (1,1,3) flat index 31 must be filled.
    assert_eq!(result[31], 1.0, "gap at (1,1,3) must be filled by closing");
}

/// T4: All-background input stays all-background after closing.
#[test]
fn all_background_stays_background() {
    let img = make_image(vec![0.0; 8], [2, 2, 2]);
    let out = BinaryMorphologicalClosing::new(1)
        .apply(&img)
        .expect("infallible: validated precondition");
    assert!(flat(&out).iter().all(|&v| v == 0.0));
}

/// T5: All-foreground input stays all-foreground after closing.
///
/// Closing an all-fg image: dilate(fg) = fg, erode(fg) = fg.
#[test]
fn all_foreground_stays_foreground() {
    // Use a 5×5×5 volume; inner voxels survive erosion.
    let img = make_image(vec![1.0; 125], [5, 5, 5]);
    let out = BinaryMorphologicalClosing::new(1)
        .apply(&img)
        .expect("infallible: validated precondition");
    let result = flat(&out);
    // Centre voxel (index 62) must remain fg.
    assert_eq!(result[62], 1.0);
}

/// T6: Idempotence — applying closing twice gives the same result as once.
#[test]
fn idempotence() {
    let vals: Vec<f32> = vec![0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0];
    let img = make_image(vals, [1, 1, 9]);
    let once = BinaryMorphologicalClosing::new(1)
        .apply(&img)
        .expect("infallible: validated precondition");
    let twice = BinaryMorphologicalClosing::new(1)
        .apply(&once)
        .expect("infallible: validated precondition");
    assert_eq!(flat(&once), flat(&twice));
}

/// T7: Spatial metadata preserved.
#[test]
fn spatial_metadata_preserved() {
    let origin = Point::new([1.0, 0.0, 0.0]);
    let spacing = Spacing::new([2.0, 2.0, 2.0]);
    let direction = Direction::identity();
    let t = Tensor::<f32, B>::from_slice([3, 3, 3], &[1.0_f32; 27]).expect("test tensor is valid");
    let img = Image::new(t, origin, spacing, direction)
        .expect("invariant: fixture tensor has the declared rank");
    let out = BinaryMorphologicalClosing::new(1)
        .apply(&img)
        .expect("infallible: validated precondition");
    assert_eq!(*out.origin(), origin);
    assert_eq!(*out.spacing(), spacing);
    assert_eq!(*out.direction(), direction);
}

/// Regression for #1232: closing must be extensive for objects that touch
/// the image border. ITK's default `SafeBorder = true` pads by `r` before
/// closing; a box touching five faces is closed onto itself. Without the safe
/// border (and with background-boundary erosion) the border layers were lost.
#[test]
fn closing_is_extensive_for_border_touching_objects() {
    let dims = [6usize, 6, 6];
    let vals: Vec<f32> = (0..216)
        .map(|i| if i % 6 < 3 { 1.0 } else { 0.0 })
        .collect();
    let img = make_image(vals.clone(), dims);
    for radius in 1..=2 {
        let out = BinaryMorphologicalClosing::new(radius)
            .apply(&img)
            .expect("closing succeeds");
        assert_eq!(flat(&out), vals, "radius {radius}");
        let native = crate::morphology::native::binary_closing(
            &img,
            radius,
            ForegroundValue::ONE,
            &B::default(),
        )
        .expect("native closing succeeds");
        assert_eq!(
            native.data_slice().expect("contiguous").to_vec(),
            vals,
            "native, radius {radius}"
        );
    }
    // A one-voxel gap between two border-touching slabs is still filled.
    let mut gap = vals.clone();
    for i in 0..216 {
        if i % 6 == 4 || i % 6 == 5 {
            gap[i] = 1.0;
        }
        if i % 6 == 3 {
            gap[i] = 0.0;
        }
    }
    let out = BinaryMorphologicalClosing::new(1)
        .apply(&make_image(gap, dims))
        .expect("closing succeeds");
    assert!(flat(&out).iter().all(|&v| v == 1.0));
}

/// #1179: radius > 0 closes on a padded `(n + 2r)`-per-axis buffer, but the
/// cropped output is on the source grid, so it keeps a beam-space source's
/// coordinate map on both the legacy and native paths.
#[test]
fn closing_with_radius_keeps_a_beam_space_coordinate_map() {
    let src = ts::phased_array_image();
    let count: usize = src.shape().iter().product();
    let mut vals = vec![0.0_f32; count];
    vals[count / 2] = 1.0;
    let backend = B::default();
    let img = Image::from_flat_like_on(vals, &src, &backend).expect("same-grid image");
    for radius in [1, 2] {
        let out = BinaryMorphologicalClosing::new(radius)
            .apply(&img)
            .expect("closing succeeds");
        let native = BinaryMorphologicalClosing::new(radius)
            .apply_native(&img, &backend)
            .expect("native closing succeeds");
        for closed in [&out, &native] {
            assert_eq!(closed.shape(), src.shape(), "radius {radius}");
            assert_eq!(
                closed.coordinate_map(),
                src.coordinate_map(),
                "radius {radius}"
            );
        }
    }
}
