//! Tests for [`LabelMap`] storage invariants.

use super::{LabelLine, LabelMap, LabelObject};
use ritk_core::spatial::{CoordinateMap, Direction, Point, Spacing};

fn empty() -> LabelMap<2> {
    LabelMap::new(
        [3, 4],
        Point::new([1.0, -2.0]),
        Spacing::new([0.5, 2.0]),
        Direction::identity(),
        0,
    )
}

#[test]
fn objects_iterate_in_ascending_label_order() {
    let mut map = empty();
    for label in [9, 2, 5] {
        let object = LabelObject::with_lines(label, vec![LabelLine::new([0, 0], 1)]);
        assert_eq!(map.insert(object).ok().flatten(), None);
    }
    assert_eq!(map.labels().collect::<Vec<_>>(), [2, 5, 9]);
    assert_eq!(map.number_of_objects(), 3);
    assert_eq!(map.remove(5).map(|object| object.label()), Some(5));
    assert_eq!(map.labels().collect::<Vec<_>>(), [2, 9]);
}

#[test]
fn insert_replaces_an_object_with_the_same_label() {
    let mut map = empty();
    let first = LabelObject::with_lines(3, vec![LabelLine::new([0, 0], 1)]);
    let second = LabelObject::with_lines(3, vec![LabelLine::new([1, 0], 4)]);
    assert!(map.insert(first.clone()).is_ok());
    assert_eq!(map.insert(second).ok().flatten(), Some(first));
    assert_eq!(map.object(3).map(LabelObject::number_of_pixels), Some(4));
}

#[test]
fn insert_rejects_background_and_out_of_grid_lines() {
    let mut map = empty();
    assert!(map.insert(LabelObject::new(0)).is_err());
    let past_row_end = LabelObject::with_lines(1, vec![LabelLine::new([2, 1], 4)]);
    assert!(map.insert(past_row_end).is_err());
    let past_last_row = LabelObject::with_lines(1, vec![LabelLine::new([3, 0], 1)]);
    assert!(map.insert(past_last_row).is_err());
    let edge = LabelObject::with_lines(1, vec![LabelLine::new([2, 0], 4)]);
    assert!(map.insert(edge).is_ok());
    // A length whose end overflows `usize` is rejected, not a debug panic.
    let overflowing = LabelObject::with_lines(1, vec![LabelLine::new([0, 1], usize::MAX)]);
    assert!(map.insert(overflowing).is_err());
}

#[test]
fn coordinate_map_is_kept() {
    let map = empty().with_coordinate_map(CoordinateMap::Cartesian);
    assert_eq!(
        map.ok().map(|map| map.coordinate_map().clone()),
        Some(CoordinateMap::Cartesian)
    );
}
