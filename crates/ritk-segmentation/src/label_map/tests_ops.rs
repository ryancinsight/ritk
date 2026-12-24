//! Label map operations agree with the label image filters that already
//! compute them.
#![expect(clippy::unwrap_used, reason = "ratchet RITK-UNWRAP-1")]

use crate::label_map::{LabelLine, LabelMap};
use crate::{binary_threshold, relabel_consecutive, RelabelComponentFilter};
use coeus_core::SequentialBackend;
use ritk_image::test_support::rotated_metadata_3d;
use ritk_image::Image;

type B = SequentialBackend;

/// Labels 3, 4, 6, 9 and 11 with sizes 6, 2, 6, 9 and 1 on a 3×4×5 grid;
/// 3 and 6 tie in size.
fn labels() -> Image<f32, B, 3> {
    #[rustfmt::skip]
    let values = vec![
        3.0, 3.0, 3.0, 0.0, 9.0,   3.0, 3.0, 3.0, 0.0, 9.0,
        0.0, 0.0, 0.0, 0.0, 9.0,   4.0, 4.0, 0.0, 0.0, 0.0,
        6.0, 6.0, 0.0, 0.0, 9.0,   6.0, 6.0, 0.0, 0.0, 9.0,
        6.0, 6.0, 0.0, 11.0, 9.0,  0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 9.0,   0.0, 0.0, 0.0, 0.0, 9.0,
        0.0, 0.0, 0.0, 0.0, 9.0,   0.0, 0.0, 0.0, 0.0, 0.0,
    ];
    let (origin, spacing, direction) = rotated_metadata_3d();
    Image::from_flat(values, [3, 4, 5], origin, spacing, direction).unwrap()
}

fn painted(map: &LabelMap<3>) -> Vec<f32> {
    map.to_label_image::<B>()
        .unwrap()
        .data_slice()
        .unwrap()
        .to_vec()
}

#[test]
fn relabel_consecutive_matches_the_image_function() {
    let image = labels();
    let mut map = LabelMap::from_label_image(&image, 0).unwrap();
    map.relabel_consecutive();
    assert_eq!(map.labels().collect::<Vec<_>>(), [1, 2, 3, 4, 5]);
    let expected = relabel_consecutive(&image);
    assert_eq!(painted(&map), expected.data_slice().unwrap());
}

#[test]
fn relabel_by_size_matches_relabel_component_filter() {
    let image = labels();
    for minimum in [0, 2, 7] {
        let mut map = LabelMap::from_label_image(&image, 0).unwrap();
        map.relabel_by_size(minimum);
        let filter = RelabelComponentFilter::with_minimum_object_size(minimum);
        let (expected, statistics) = filter.apply(&image).unwrap();
        assert_eq!(
            map.number_of_objects(),
            statistics.len(),
            "minimum {minimum}"
        );
        assert_eq!(painted(&map), expected.data_slice().unwrap());
    }
}

/// Relabelling skips the background value: with background 2 the new
/// labels are 0, 1, 3, 4, … (`AttributeRelabelLabelMapFilter`).
#[test]
fn relabel_skips_a_nonzero_background() {
    let mut map = LabelMap::from_label_image(&labels(), 0).unwrap();
    let mut shifted = LabelMap::new(
        map.shape(),
        *map.origin(),
        *map.spacing(),
        *map.direction(),
        2,
    );
    for object in map.objects() {
        shifted.insert(object.clone()).unwrap();
    }
    shifted.relabel_by_size(0);
    assert_eq!(shifted.labels().collect::<Vec<_>>(), [0, 1, 3, 4, 5]);
    assert_eq!(shifted.object(0).unwrap().number_of_pixels(), 9);
    map.relabel_consecutive();
    assert_eq!(map.object(1).unwrap().number_of_pixels(), 6);
}

/// Keeping the n largest equals relabelling by size and dropping ranks past n.
#[test]
fn keep_largest_keeps_labels_of_the_largest_objects() {
    let image = labels();
    let (ranked, _) = RelabelComponentFilter::new().apply(&image).unwrap();
    for n in 0..=6 {
        let mut map = LabelMap::from_label_image(&image, 0).unwrap();
        map.keep_largest(n);
        assert_eq!(map.number_of_objects(), n.min(5));
        map.relabel_by_size(0);
        let expected: Vec<f32> = ranked
            .data_slice()
            .unwrap()
            .iter()
            .map(|&rank| if rank as usize > n { 0.0 } else { rank })
            .collect();
        assert_eq!(painted(&map), expected, "n = {n}");
    }
    let mut map = LabelMap::from_label_image(&image, 0).unwrap();
    map.keep_largest(2);
    assert_eq!(map.labels().collect::<Vec<_>>(), [3, 9]);
}

/// `AggregateLabelMap` folds every object into the lowest label; after a
/// consecutive relabel that is `binary_threshold(label ≥ 1)`, the
/// SimpleITK parity case in `test_simpleitk_cmake_data.py`.
#[test]
fn aggregate_merges_into_the_lowest_label() {
    let image = labels();
    let mut map = LabelMap::from_label_image(&image, 0).unwrap();
    map.aggregate();
    assert_eq!(map.labels().collect::<Vec<_>>(), [3]);
    let object = map.object(3).unwrap();
    assert_eq!(object.number_of_pixels(), 24);
    // Optimize merged the touching runs of labels 6 and 11 on row [1, 2].
    assert!(object.lines().contains(&LabelLine::new([1, 2, 3], 2)));
    map.relabel_consecutive();
    let expected = binary_threshold(&image, 0.5, f32::MAX, 1.0, 0.0);
    assert_eq!(painted(&map), expected.data_slice().unwrap());
}
