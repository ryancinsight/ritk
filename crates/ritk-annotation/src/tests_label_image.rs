use super::*;

fn empty_table() -> LabelTable {
    LabelTable::new()
}

#[test]
fn test_label_image_new_all_background() {
    let lm = LabelImage::new([2, 3, 4], empty_table());
    assert!(
        lm.as_slice().iter().all(|&v| v == 0),
        "all voxels must be 0 (background) on construction"
    );
    assert_eq!(lm.num_voxels(), 24);
}

#[test]
fn new_label_image_empty_axis_has_no_labels() {
    let map = LabelImage::new([2, 0, 3], empty_table());

    assert_eq!(map.shape.0, [2, 0, 3]);
    assert_eq!(map.num_voxels(), 0);
    assert!(map.as_slice().is_empty());
    assert!(map.present_labels().is_empty());
}

#[test]
fn new_label_image_clones_share_background_until_painted() {
    let original = LabelImage::new([2, 3, 4], empty_table());
    let mut painted = original.clone();
    assert!(std::ptr::eq(original.as_slice(), painted.as_slice()));

    // First paint detaches only the copy. Further painting then updates its
    // unique allocation without also changing the original background map.
    painted.set_label_at([1, 2, 3], 7);
    let detached = painted.as_slice().as_ptr();
    painted.set_label_at([0, 0, 0], 11);

    assert_eq!(painted.as_slice().as_ptr(), detached);
    assert!(!std::ptr::eq(original.as_slice(), painted.as_slice()));
    assert_eq!(painted.as_slice()[0], 11);
    assert_eq!(painted.as_slice()[23], 7);
    assert_eq!(painted.count_label(0), 22);
    assert_eq!(original.as_slice(), [0; 24]);
}

#[test]
fn test_label_image_set_and_get() {
    let mut lm = LabelImage::new([4, 5, 6], empty_table());
    lm.set_label_at([1, 2, 3], 5);
    assert_eq!(lm.label_at([1, 2, 3]), 5);
    assert_eq!(lm.label_at([0, 0, 0]), 0);
    assert_eq!(lm.label_at([3, 4, 5]), 0);
}

#[test]
fn test_label_image_from_data_valid() {
    let data: Vec<u32> = (0u32..60).collect();
    let lm = LabelImage::from_data([3, 4, 5], data.clone(), empty_table())
        .expect("infallible: validated precondition");
    assert_eq!(lm.as_slice(), data.as_slice());
}

#[test]
fn test_label_image_from_data_wrong_len() {
    let data = vec![0u32; 10];
    let result = LabelImage::from_data([3, 4, 5], data, empty_table());
    let msg = result.expect_err("the call must be rejected");
    assert!(msg.contains("10") && msg.contains("60"), "{}", msg);
}

#[test]
fn test_label_image_mask_for_label() {
    let mut lm = LabelImage::new([2, 2, 2], empty_table());
    lm.set_label_at([0, 0, 1], 2);
    lm.set_label_at([1, 1, 0], 2);
    let mask = lm.mask_for_label(2);
    assert_eq!(mask.len(), 8);
    // flat([0,0,1]) = 0*4 + 0*2 + 1 = 1
    // flat([1,1,0]) = 1*4 + 1*2 + 0 = 6
    assert!(mask[1], "voxel [0,0,1] must be true");
    assert!(mask[6], "voxel [1,1,0] must be true");
    assert_eq!(mask.iter().filter(|&&b| b).count(), 2);
}

#[test]
fn test_label_image_count_label() {
    let mut lm = LabelImage::new([3, 3, 3], empty_table());
    for pos in [[0, 0, 0], [0, 0, 1], [1, 1, 1], [2, 2, 2]] {
        lm.set_label_at(pos, 7);
    }
    assert_eq!(lm.count_label(7), 4);
    assert_eq!(lm.count_label(0), 27 - 4);
}

#[test]
fn test_label_image_present_labels() {
    let mut lm = LabelImage::new([2, 2, 2], empty_table());
    lm.set_label_at([0, 0, 0], 1);
    lm.set_label_at([0, 0, 1], 3);
    lm.set_label_at([1, 0, 0], 7);
    let present = lm.present_labels();
    assert_eq!(present, vec![0u32, 1, 3, 7]);
}

#[test]
fn test_label_image_num_voxels() {
    let lm = LabelImage::new([4, 5, 6], empty_table());
    assert_eq!(lm.num_voxels(), 120);
}

/// The pre-#1611 name stays usable, deprecated, for one minor release.
#[test]
#[allow(deprecated)]
fn deprecated_label_map_alias_names_label_image() {
    let image: crate::LabelMap = LabelImage::new([1, 1, 2], LabelTable::new());
    let via_module: &crate::label_map::LabelImage = &image;
    assert_eq!(via_module.num_voxels(), 2);
}
