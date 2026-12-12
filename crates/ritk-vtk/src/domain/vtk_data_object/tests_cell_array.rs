//! Layout tests for [`CellArray`]: empty arrays, empty cells, mixed sizes and
//! the offsets validation errors.

use super::{CellArray, CellArrayError};

#[test]
fn empty_array_has_one_zero_offset_and_no_cells() {
    let cells = CellArray::new();
    assert_eq!(cells.len(), 0);
    assert!(cells.is_empty());
    assert_eq!(cells.offsets(), &[0]);
    assert!(cells.connectivity().is_empty());
    assert_eq!(cells.iter().next(), None);
    assert_eq!(cells.get(0), None);
    assert_eq!(cells.first(), None);
    assert_eq!(cells.last(), None);
    assert_eq!(cells, CellArray::default());
}

#[test]
fn empty_cell_is_two_equal_offsets() {
    let mut cells = CellArray::new();
    cells.push([0u32, 1, 2]);
    cells.push::<[u32; 0]>([]);
    cells.push([3u32]);
    assert_eq!(cells.len(), 3);
    assert_eq!(cells.offsets(), &[0, 3, 3, 4]);
    assert_eq!(cells.cell(1), &[] as &[u32]);
    assert_eq!(cells.connectivity(), &[0, 1, 2, 3]);
}

#[test]
fn mixed_sizes_index_iterate_and_reverse() {
    let cells = CellArray::from(vec![vec![0u32, 1, 2], vec![2, 3, 4, 5], vec![6, 7]]);
    assert_eq!(cells.len(), 3);
    assert_eq!(cells.offsets(), &[0, 3, 7, 9]);
    assert_eq!(&cells[1], &[2, 3, 4, 5]);
    assert_eq!(cells.cell_sizes().collect::<Vec<_>>(), [3, 4, 2]);
    let forward: Vec<&[u32]> = cells.iter().collect();
    assert_eq!(forward, [&[0u32, 1, 2][..], &[2, 3, 4, 5], &[6, 7]]);
    let backward: Vec<&[u32]> = cells.iter().rev().collect();
    assert_eq!(backward, [&[6u32, 7][..], &[2, 3, 4, 5], &[0, 1, 2]]);
    assert_eq!(cells.iter().len(), 3);
    assert_eq!(cells.iter().nth(2), Some(&[6u32, 7][..]));
    assert_eq!(cells.iter().nth(3), None);
    assert_eq!(cells.last(), Some(&[6u32, 7][..]));
    assert_eq!(cells, vec![vec![0u32, 1, 2], vec![2, 3, 4, 5], vec![6, 7]]);
}

#[test]
fn iterator_meets_in_the_middle() {
    let cells = CellArray::from([[0u32], [1], [2]]);
    let mut it = cells.iter();
    assert_eq!(it.next(), Some(&[0u32][..]));
    assert_eq!(it.next_back(), Some(&[2u32][..]));
    assert_eq!(it.len(), 1);
    assert_eq!(it.next(), Some(&[1u32][..]));
    assert_eq!(it.next(), None);
    assert_eq!(it.next_back(), None);
}

#[test]
fn push_iter_extend_and_clear() {
    let mut cells = CellArray::with_capacity(2, 5);
    cells.push_iter(0u32..3);
    cells.extend([vec![3u32, 4]]);
    assert_eq!(cells, vec![vec![0u32, 1, 2], vec![3, 4]]);
    cells.clear();
    assert!(cells.is_empty());
    assert_eq!(cells.offsets(), &[0]);
}

#[test]
fn from_uniform_splits_fixed_size_cells() {
    let cells = CellArray::from_uniform(3, vec![0, 1, 2, 2, 1, 3]);
    assert_eq!(cells.offsets(), &[0, 3, 6]);
    assert_eq!(cells, vec![[0u32, 1, 2], [2, 1, 3]]);
    assert!(CellArray::from_uniform(3, Vec::new()).is_empty());
}

#[test]
fn from_offsets_connectivity_accepts_valid_buffers_without_copying_layout() {
    let cells = CellArray::from_offsets_connectivity(vec![0, 2, 2, 5], vec![9, 8, 7, 6, 5])
        .expect("valid buffers");
    assert_eq!(cells, vec![vec![9u32, 8], vec![], vec![7, 6, 5]]);
    let (offsets, connectivity) = cells.into_parts();
    assert_eq!(offsets, [0, 2, 2, 5]);
    assert_eq!(connectivity, [9, 8, 7, 6, 5]);
    let none = CellArray::from_offsets_connectivity(vec![0], Vec::new()).expect("no cells");
    assert!(none.is_empty());
}

#[test]
fn from_offsets_connectivity_rejects_empty_offsets() {
    assert_eq!(
        CellArray::from_offsets_connectivity(Vec::new(), Vec::new()),
        Err(CellArrayError::EmptyOffsets)
    );
}

#[test]
fn from_offsets_connectivity_rejects_nonzero_start() {
    assert_eq!(
        CellArray::from_offsets_connectivity(vec![1, 2], vec![0, 1]),
        Err(CellArrayError::NonZeroStart(1))
    );
}

#[test]
fn from_offsets_connectivity_rejects_decreasing_offsets() {
    assert_eq!(
        CellArray::from_offsets_connectivity(vec![0, 3, 2, 4], vec![0, 1, 2, 3]),
        Err(CellArrayError::Decreasing {
            index: 2,
            previous: 3,
            value: 2
        })
    );
}

#[test]
fn from_offsets_connectivity_rejects_final_offset_mismatch() {
    assert_eq!(
        CellArray::from_offsets_connectivity(vec![0, 2], vec![0, 1, 2]),
        Err(CellArrayError::FinalOffsetMismatch {
            last: 2,
            connectivity_len: 3
        })
    );
    assert_eq!(
        CellArray::from_offsets_connectivity(vec![0, 4], vec![0, 1, 2]),
        Err(CellArrayError::FinalOffsetMismatch {
            last: 4,
            connectivity_len: 3
        })
    );
}

#[test]
fn errors_name_the_violation() {
    let msg = CellArrayError::Decreasing {
        index: 2,
        previous: 3,
        value: 2,
    }
    .to_string();
    assert!(msg.contains("position 2"), "{msg}");
}
