//! Tests for [`LabelObject`] and [`LabelLine`] (`itk::LabelObject` semantics).

use super::{LabelLine, LabelObject};

#[test]
fn line_contains_only_its_run() {
    let line = LabelLine::new([2, 1, 3], 4);
    assert!(line.contains([2, 1, 3]));
    assert!(line.contains([2, 1, 6]));
    assert!(!line.contains([2, 1, 7]));
    assert!(!line.contains([2, 1, 2]));
    assert!(!line.contains([2, 0, 4]));
}

#[test]
fn empty_lines_are_dropped() {
    let mut object = LabelObject::<2>::with_lines(4, vec![LabelLine::new([0, 0], 0)]);
    object.add_line(LabelLine::new([1, 1], 0));
    assert!(object.is_empty());
    assert_eq!(object.bounding_box(), None);
}

#[test]
fn counts_and_bounding_box_follow_the_lines() {
    let object = LabelObject::with_lines(
        7,
        vec![LabelLine::new([0, 2, 1], 3), LabelLine::new([3, 0, 4], 2)],
    );
    assert_eq!(object.label(), 7);
    assert_eq!(object.number_of_lines(), 2);
    assert_eq!(object.number_of_pixels(), 5);
    assert_eq!(object.bounding_box(), Some(([0, 0, 1], [3, 2, 5])));
    assert!(object.contains([3, 0, 5]));
    assert!(!object.contains([3, 0, 6]));
}

/// `itk::LabelObject::Optimize` sorts lines and merges touching or
/// overlapping runs on the same row; runs on other rows stay apart.
#[test]
fn optimize_sorts_and_merges_touching_runs() {
    let mut object = LabelObject::with_lines(
        1,
        vec![
            LabelLine::new([1, 4], 2),
            LabelLine::new([0, 5], 1),
            LabelLine::new([1, 0], 4),
            LabelLine::new([1, 2], 1),
            LabelLine::new([0, 0], 2),
        ],
    );
    object.optimize();
    assert_eq!(
        object.lines(),
        &[
            LabelLine::new([0, 0], 2),
            LabelLine::new([0, 5], 1),
            LabelLine::new([1, 0], 6),
        ]
    );
    assert_eq!(object.number_of_pixels(), 9);
}
