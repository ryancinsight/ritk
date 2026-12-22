//! Differential coverage: each native binary-morphology wrapper must be
//! value-identical to the Coeus filter it mirrors — both call the identical
//! substrate-agnostic core (shared harness in `native_support`).

use super::{binary_closing, binary_dilate, binary_erode, binary_fill_holes, binary_opening};
use crate::morphology::{
    BinaryDilateFilter, BinaryErodeFilter, BinaryFillholeFilter, BinaryMorphologicalClosing,
    BinaryMorphologicalOpening, Foreground,
};
use crate::native_support::assert_coeus_matches_coeus;

mod erode {
    use super::*;

    fn check(vals: Vec<f32>, dims: [usize; 3], radius: usize) {
        assert_coeus_matches_coeus(
            vals,
            dims,
            |img| {
                BinaryErodeFilter::new(radius)
                    .apply(img)
                    .expect("coeus erode")
            },
            |img, backend| binary_erode(img, radius, Foreground::default(), backend),
        );
    }

    #[test]
    fn matches_coeus_radius_zero_identity() {
        check(vec![0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0], [2, 2, 2], 0);
    }

    #[test]
    fn matches_coeus_all_foreground_radius_one() {
        check(vec![1.0f32; 27], [3, 3, 3], 1);
    }

    #[test]
    fn matches_coeus_scattered_foreground_radius_one() {
        let dims = [6usize, 5, 4];
        let n = dims[0] * dims[1] * dims[2];
        let vals: Vec<f32> = (0..n).map(|i| if i % 3 == 0 { 1.0 } else { 0.0 }).collect();
        check(vals, dims, 1);
    }

    #[test]
    fn matches_coeus_all_background() {
        check(vec![0.0f32; 8], [2, 2, 2], 1);
    }
}

mod dilate {
    use super::*;

    fn check(vals: Vec<f32>, dims: [usize; 3], radius: usize) {
        assert_coeus_matches_coeus(
            vals,
            dims,
            |img| {
                BinaryDilateFilter::new(radius)
                    .apply(img)
                    .expect("coeus dilate")
            },
            |img, backend| binary_dilate(img, radius, Foreground::default(), backend),
        );
    }

    #[test]
    fn matches_coeus_radius_zero_identity() {
        check(vec![0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0], [2, 2, 2], 0);
    }

    #[test]
    fn matches_coeus_single_seed_radius_one() {
        let dims = [3usize, 3, 3];
        let mut vals = vec![0.0f32; 27];
        vals[13] = 1.0; // centre
        check(vals, dims, 1);
    }

    #[test]
    fn matches_coeus_scattered_foreground_radius_one() {
        let dims = [6usize, 5, 4];
        let n = dims[0] * dims[1] * dims[2];
        let vals: Vec<f32> = (0..n).map(|i| if i % 5 == 0 { 1.0 } else { 0.0 }).collect();
        check(vals, dims, 1);
    }

    #[test]
    fn matches_coeus_all_background() {
        check(vec![0.0f32; 8], [2, 2, 2], 1);
    }
}

mod closing {
    use super::*;

    fn check(vals: Vec<f32>, dims: [usize; 3], radius: usize) {
        assert_coeus_matches_coeus(
            vals,
            dims,
            |img| {
                BinaryMorphologicalClosing::new(radius)
                    .apply(img)
                    .expect("coeus closing")
            },
            |img, backend| binary_closing(img, radius, Foreground::default(), backend),
        );
    }

    #[test]
    fn matches_coeus_fills_small_gap_radius_one() {
        // Two foreground blocks separated by a one-voxel gap along x; closing at
        // r=1 bridges it. 1x1x5 line: fg at x=0,1 and x=3,4, gap at x=2.
        check(vec![1.0, 1.0, 0.0, 1.0, 1.0], [1, 1, 5], 1);
    }

    #[test]
    fn matches_coeus_all_foreground_radius_one() {
        check(vec![1.0f32; 27], [3, 3, 3], 1);
    }

    #[test]
    fn matches_coeus_scattered_foreground_radius_one() {
        let dims = [6usize, 5, 4];
        let n = dims[0] * dims[1] * dims[2];
        let vals: Vec<f32> = (0..n).map(|i| if i % 4 == 0 { 1.0 } else { 0.0 }).collect();
        check(vals, dims, 1);
    }

    #[test]
    fn matches_coeus_all_background() {
        check(vec![0.0f32; 8], [2, 2, 2], 1);
    }
}

mod opening {
    use super::*;

    fn check(vals: Vec<f32>, dims: [usize; 3], radius: usize) {
        assert_coeus_matches_coeus(
            vals,
            dims,
            |img| {
                BinaryMorphologicalOpening::new(radius)
                    .apply(img)
                    .expect("coeus opening")
            },
            |img, backend| binary_opening(img, radius, Foreground::default(), backend),
        );
    }

    #[test]
    fn matches_coeus_removes_thin_protrusion_radius_one() {
        // A 3x3x3 solid block plus one isolated foreground voxel that opening at
        // r=1 removes. Use a 3x3x3 all-fg cube (opening keeps the interior that
        // survives erosion then dilation).
        check(vec![1.0f32; 27], [3, 3, 3], 1);
    }

    #[test]
    fn matches_coeus_isolated_voxel_removed_radius_one() {
        let dims = [3usize, 3, 3];
        let mut vals = vec![0.0f32; 27];
        vals[13] = 1.0; // lone centre voxel — erosion kills it, opening yields all-bg
        check(vals, dims, 1);
    }

    #[test]
    fn matches_coeus_scattered_foreground_radius_one() {
        let dims = [6usize, 5, 4];
        let n = dims[0] * dims[1] * dims[2];
        let vals: Vec<f32> = (0..n).map(|i| if i % 3 == 0 { 1.0 } else { 0.0 }).collect();
        check(vals, dims, 1);
    }

    #[test]
    fn matches_coeus_all_background() {
        check(vec![0.0f32; 8], [2, 2, 2], 1);
    }
}

mod fill_holes {
    use super::*;

    #[test]
    fn matches_coeus_for_enclosed_center_hole() {
        let mut values = vec![1.0; 27];
        values[13] = 0.0;
        assert_coeus_matches_coeus(
            values,
            [3, 3, 3],
            |image| {
                BinaryFillholeFilter::new()
                    .apply(image)
                    .expect("coeus fill holes")
            },
            |image, backend| binary_fill_holes(image, Foreground::default(), backend),
        );
    }

    #[test]
    fn matches_coeus_for_border_connected_background() {
        let mut values = vec![1.0; 27];
        values[0] = 0.0;
        values[1] = 0.0;
        values[13] = 0.0;
        assert_coeus_matches_coeus(
            values,
            [3, 3, 3],
            |image| {
                BinaryFillholeFilter::new()
                    .apply(image)
                    .expect("coeus fill holes")
            },
            |image, backend| binary_fill_holes(image, Foreground::default(), backend),
        );
    }
}

/// #1179: `map_flat_image` outputs stay on a beam-space source's grid.
#[test]
fn native_wrappers_keep_a_beam_space_coordinate_map() {
    let src = ritk_image::test_support::phased_array_image();
    let backend = coeus_core::SequentialBackend;
    let fg = crate::morphology::types::ForegroundValue::ONE;
    let eroded = binary_erode(&src, 1, fg, &backend).expect("same-shape output");
    let filled = binary_fill_holes(&src, fg, &backend).expect("same-shape output");
    for out in [&eroded, &filled] {
        assert_eq!(out.coordinate_map(), src.coordinate_map());
    }
}
