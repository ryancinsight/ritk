//! Value-semantic tests for [`merge_label_maps`] against sitk reference outputs.
//!
//! Expected vectors are the exact `sitk.LabelMapToLabel(sitk.MergeLabelMap(...))`
//! results for two z=1 label images (see module docs); they are not derived from
//! ritk and so constitute a genuine differential oracle.
#![expect(clippy::unwrap_used, reason = "ratchet RITK-UNWRAP-1")]

use super::{merge_label_maps, MergeLabelError, MergeLabelMethod};
use ritk_image::test_support as ts;
use ritk_tensor_ops::extract_vec_infallible;

type B = coeus_core::SequentialBackend;

/// Build a z=1 label image from a 4×5 row-major slice.
fn img(rows: [[f32; 5]; 4]) -> ritk_image::Image<f32, B, 3> {
    let data: Vec<f32> = rows.iter().flatten().copied().collect();
    ts::make_image::<f32, B, 3>(data, [1, 4, 5])
}

fn inputs() -> (ritk_image::Image<f32, B, 3>, ritk_image::Image<f32, B, 3>) {
    let a = img([
        [1.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 3.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 5.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
    ]);
    let b = img([
        [0.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 3.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 7.0],
        [0.0, 0.0, 0.0, 2.0, 0.0],
    ]);
    (a, b)
}

fn run(method: MergeLabelMethod) -> Vec<f32> {
    let (a, b) = inputs();
    let out = merge_label_maps(&[&a, &b], method).expect("merge succeeds");
    extract_vec_infallible(&out).0
}

#[test]
fn keep_matches_sitk() {
    let expect = vec![
        1.0, 8.0, 0.0, 0.0, 0.0, 0.0, 9.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0, 0.0, 7.0, 0.0, 0.0, 0.0,
        2.0, 0.0,
    ];
    assert_eq!(run(MergeLabelMethod::Keep), expect);
}

#[test]
fn aggregate_matches_sitk() {
    let expect = vec![
        1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0, 0.0, 7.0, 0.0, 0.0, 0.0,
        2.0, 0.0,
    ];
    assert_eq!(run(MergeLabelMethod::Aggregate), expect);
}

#[test]
fn pack_matches_sitk() {
    let expect = vec![
        1.0, 4.0, 0.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 7.0, 0.0, 0.0, 0.0,
        5.0, 0.0,
    ];
    assert_eq!(run(MergeLabelMethod::Pack), expect);
}

#[test]
fn strict_errors_on_collision() {
    let (a, b) = inputs();
    // labels 1 and 3 collide between a and b.
    let err = merge_label_maps(&[&a, &b], MergeLabelMethod::Strict).unwrap_err();
    assert_eq!(err, MergeLabelError::StrictConflict { label: 1, input: 1 });
}

#[test]
fn strict_disjoint_keeps_labels() {
    let a = img([
        [1.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 3.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 5.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
    ]);
    let d = img([
        [0.0, 0.0, 0.0, 0.0, 10.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 11.0, 0.0, 0.0],
    ]);
    let out = merge_label_maps(&[&a, &d], MergeLabelMethod::Strict).expect("disjoint ok");
    let v = extract_vec_infallible(&out).0;
    assert_eq!(v[0], 1.0);
    assert_eq!(v[4], 10.0);
    assert_eq!(v[17], 11.0);
}

#[test]
fn no_inputs_errors() {
    let empty: [&ritk_image::Image<f32, B, 3>; 0] = [];
    assert_eq!(
        merge_label_maps(&empty, MergeLabelMethod::Keep).unwrap_err(),
        MergeLabelError::NoInputs
    );
}

/// Build a z=1, 1×6 label image.
fn strip(labels: [f32; 6]) -> ritk_image::Image<f32, B, 3> {
    ts::make_image::<f32, B, 3>(labels.to_vec(), [1, 1, 6])
}

fn keep(images: &[&ritk_image::Image<f32, B, 3>]) -> Vec<f32> {
    let out = merge_label_maps(images, MergeLabelMethod::Keep).expect("merge succeeds");
    extract_vec_infallible(&out).0
}

/// Regression for #1475: each colliding object is relabelled once. ITK `main`
/// `MergeWithKeep` declares the deferred deque inside the per-input loop
/// (`itkMergeLabelMapFilter.hxx`). With the queue shared across inputs, the
/// three-input merge gave `[1, 3, 4, 0, 0, 0]`: label 2 vanished.
#[test]
fn keep_relabels_each_colliding_object_once() {
    let a = strip([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    let b = strip([0.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
    let c = strip([0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
    let d = strip([0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
    assert_eq!(keep(&[&a, &b, &c]), [1.0, 2.0, 3.0, 0.0, 0.0, 0.0]);
    assert_eq!(keep(&[&a, &b, &c, &d]), [1.0, 2.0, 3.0, 4.0, 0.0, 0.0]);
}

/// Regression for #1475: an object deferred by an earlier input must not be
/// re-inserted later, where its stale copy would be painted over a later
/// input's object. Input 2 keeps label 3 on voxel 2, which input 1's object
/// (relabelled 2) also covers; the higher label 3 wins there.
#[test]
fn keep_does_not_repaint_earlier_deferred_objects() {
    let a = strip([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    let b = strip([0.0, 1.0, 1.0, 0.0, 0.0, 0.0]);
    let c = strip([0.0, 0.0, 3.0, 0.0, 0.0, 1.0]);
    assert_eq!(keep(&[&a, &b, &c]), [1.0, 2.0, 3.0, 0.0, 0.0, 4.0]);
}
