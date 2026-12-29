//! The pre-#1611 public paths of the dense label volume still compile, as
//! deprecated aliases, for one minor release (`docs/ritk-v1-roadmap.md`:
//! patches add and deprecate; only the next minor removes).
#![allow(deprecated)]

use ritk_annotation::{LabelImage, LabelTable};

#[test]
fn label_map_module_path_still_names_the_dense_volume() {
    let image: ritk_annotation::label_map::LabelMap = LabelImage::new([1, 2, 2], LabelTable::new());
    let root: &ritk_annotation::LabelMap = &image;
    assert_eq!(root.num_voxels(), 4);
}
